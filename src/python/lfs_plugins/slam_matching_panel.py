# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Window for matching clips by hand while SLAM waits between tracking and merging.

Each node is a clip. Pick two, mark the stretch of each that shows the same place (a doorway),
and add a connection. Every connection is tested at once; merging uses the ones that hold.
"""

import math
import os
from functools import lru_cache
from urllib.parse import quote

import lichtfeld as lf

from .panels import panel_class
from .types import Panel

__lfs_panel_classes__ = ["SlamMatchingPanel"]
__lfs_panel_ids__ = ["lfs.slam_matching"]

PANEL_ID = "lfs.slam_matching"
MAX_THUMBNAILS = 150  # per strip; long clips are sampled
GRAPH_SIZE = 300
NODE_SIZE = 44
_USABLE = ("matched", "weak")


def clock(seconds):
    minutes, seconds = divmod(max(0.0, seconds), 60.0)
    return f"{int(minutes)}:{seconds:04.1f}"


@lru_cache(maxsize=4096)  # asked for again on every refresh
def thumbnail_style(path):
    try:
        status = os.stat(path)
    except OSError:
        return ""
    source = (f"preview://kind=image&thumb=256&rev={status.st_size}-{status.st_mtime_ns}"
              f"&path={quote(path, safe='/:._-~')}")
    return f"decorator: image({source} contain center);"


def linked_groups(clip_count, connections, results):
    """Clips joined by usable connections, as sorted lists; unlinked clips are alone."""
    parent = list(range(clip_count))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for connection in connections:
        if results.get(connection["id"], {}).get("status") in _USABLE:
            parent[root(connection["clip_a"])] = root(connection["clip_b"])
    groups = {}
    for clip in range(clip_count):
        groups.setdefault(root(clip), []).append(clip)
    return sorted(groups.values(), key=lambda group: (-len(group), group[0]))


class MatchingModel:
    """The window's state, independent of the user interface."""

    def __init__(self):
        self.session = None
        self.reset()

    def reset(self):
        thumbnail_style.cache_clear()  # a new run reuses file names
        self.clips = []
        self.results = {}
        self.busy = False
        self.waiting = False
        self.connections = []
        self.next_id = 1
        self.sides = [None, None]  # clip index shown in strip A and strip B
        self.ranges = [None, None]  # [first, last] keyframe index; last is None after one click
        self.auto_rest = True
        self.error = ""

    def attach(self, session):
        if session is not self.session:
            self.session = session
            self.reset()

    def poll(self):
        """Read the session. Returns False once it is no longer waiting for connections."""
        state = self.session.manual_matching() if self.session is not None else None
        if state is None:
            self.waiting = False
            return False
        self.waiting = bool(state["waiting"])
        self.busy = bool(state["busy"])
        if not self.clips:
            self.clips = state["clips"]
        # A result only counts for the connection as it is listed now.
        listed = {c["id"]: c for c in self.connections}
        self.results = {r["id"]: r for r in state["results"]
                        if r["id"] in listed and all(r[k] == v for k, v in listed[r["id"]].items())}
        return self.waiting

    def pick_clip(self, clip):
        if not 0 <= clip < len(self.clips):
            return
        if self.sides[0] is None or self.sides[1] is not None:
            self.sides, self.ranges = [clip, None], [None, None]
        elif clip != self.sides[0]:
            self.sides[1], self.ranges[1] = clip, None

    def thumbnails(self, side):
        """Keyframe indices shown in a strip."""
        clip = self.sides[side]
        if clip is None:
            return []
        count = len(self.clips[clip]["keyframes"])
        if count <= MAX_THUMBNAILS:
            return list(range(count))
        return sorted({round(i * (count - 1) / (MAX_THUMBNAILS - 1)) for i in range(MAX_THUMBNAILS)})

    def pick_frame(self, side, index):
        """First click starts a range, the second closes it, a third starts again."""
        chosen = self.ranges[side]
        if chosen is None or chosen[1] is not None:
            self.ranges[side] = [index, None]
        else:
            self.ranges[side] = sorted([chosen[0], index])

    def range_seconds(self, side):
        clip, chosen = self.sides[side], self.ranges[side]
        if clip is None or chosen is None:
            return None
        frames = self.clips[clip]["keyframes"]
        last = chosen[0] if chosen[1] is None else chosen[1]
        return frames[chosen[0]][0], frames[last][0]

    def can_add(self):
        return (self.waiting and not self.busy and
                self.range_seconds(0) is not None and self.range_seconds(1) is not None)

    def add_connection(self):
        if not self.can_add():
            return
        a, b = self.range_seconds(0), self.range_seconds(1)
        connection = {"id": self.next_id, "clip_a": self.sides[0], "a_start": a[0], "a_end": a[1],
                      "clip_b": self.sides[1], "b_start": b[0], "b_end": b[1]}
        self.next_id += 1
        self.connections.append(connection)
        self.ranges = [None, None]
        # The whole list: tested ones are skipped, and nothing is lost if requests coalesce.
        self._request(self.connections)

    def remove_connection(self, connection_id):
        self.connections = [c for c in self.connections if c["id"] != connection_id]
        self.results.pop(connection_id, None)

    def merge(self, use_connections=True):
        if self.waiting:
            self._request(self.connections if use_connections else [], finish=True)

    def _request(self, connections, finish=False):
        try:
            self.session.request_manual_matching(connections, finish=finish, auto_rest=self.auto_rest)
            self.error = ""
        except Exception as error:
            self.error = str(error)


MODEL = MatchingModel()


@panel_class("slam_matching")
class SlamMatchingPanel(Panel):
    def __init__(self):
        self._handle = None
        self._signature = None

    def on_bind_model(self, ctx):
        model = ctx.create_data_model("slam_matching")
        if model is None:
            return
        for name in ("nodes", "edges", "frames_a", "frames_b", "connections"):
            model.bind_record_list(name)
        model.bind_func("title_a", lambda: self._side_title(0))
        model.bind_func("title_b", lambda: self._side_title(1))
        model.bind_func("can_add", lambda: MODEL.can_add())
        model.bind_func("can_merge", lambda: MODEL.waiting and not MODEL.busy and bool(self._usable()))
        model.bind_func("waiting", lambda: MODEL.waiting)
        model.bind_func("status", self._status)
        model.bind_func("has_status", lambda: bool(self._status()))
        model.bind_func("summary", self._summary)
        model.bind_func("auto_rest", lambda: MODEL.auto_rest)
        model.bind_event("pick_node", lambda _h, _e, args: self._act(MODEL.pick_clip, args))
        model.bind_event("pick_a", lambda _h, _e, args: self._act(lambda i: MODEL.pick_frame(0, i), args))
        model.bind_event("pick_b", lambda _h, _e, args: self._act(lambda i: MODEL.pick_frame(1, i), args))
        model.bind_event("remove", lambda _h, _e, args: self._act(MODEL.remove_connection, args))
        model.bind_event("add", lambda _h, _e, _a: self._do(MODEL.add_connection))
        model.bind_event("merge", lambda _h, _e, _a: self._do(MODEL.merge))
        model.bind_event("skip", lambda _h, _e, _a: self._do(lambda: MODEL.merge(False)))
        model.bind_event("toggle_auto_rest", lambda _h, _e, _a: self._do(self._toggle_auto_rest))
        self._handle = model.get_handle()

    def on_mount(self, doc):
        self._signature = None

    def on_unmount(self, doc):
        doc.remove_data_model("slam_matching")
        self._handle = None

    def on_update(self, doc):
        was_waiting = MODEL.waiting
        if not MODEL.poll() and was_waiting:
            lf.ui.set_panel_enabled(PANEL_ID, False)  # merging has started
        return self._refresh()

    def _act(self, action, args):
        if args:
            action(int(float(args[0])))
            self._refresh()

    def _do(self, action):
        action()
        self._refresh()

    def _refresh(self):
        lists = {"nodes": self._nodes(), "edges": self._edges(), "frames_a": self._frames(0),
                 "frames_b": self._frames(1), "connections": self._connections()}
        signature = (lists, self._side_title(0), self._side_title(1), MODEL.can_add(), MODEL.busy,
                     MODEL.waiting, self._status(), self._summary(), MODEL.auto_rest)
        if signature == self._signature:
            return False
        self._signature = signature
        if self._handle:
            for name, records in lists.items():
                self._handle.update_record_list(name, records)
            self._handle.dirty_all()
        return True

    def _toggle_auto_rest(self):
        MODEL.auto_rest = not MODEL.auto_rest

    def _usable(self):
        return [c for c in MODEL.connections if MODEL.results.get(c["id"], {}).get("status") in _USABLE]

    def _positions(self):
        centre, radius = GRAPH_SIZE / 2, GRAPH_SIZE / 2 - NODE_SIZE / 2 - 4
        count = max(1, len(MODEL.clips))
        return [(centre + radius * math.cos(2 * math.pi * i / count - math.pi / 2),
                 centre + radius * math.sin(2 * math.pi * i / count - math.pi / 2)) for i in range(count)]

    def _nodes(self):
        if not MODEL.clips:
            return []
        grouped = {clip for group in linked_groups(len(MODEL.clips), MODEL.connections, MODEL.results)
                   if len(group) > 1 for clip in group}
        records = []
        for i, (x, y) in enumerate(self._positions()):
            classes = "sm-node"
            if i in grouped:
                classes += " sm-node--linked"
            if i == MODEL.sides[0]:
                classes += " sm-node--a"
            if i == MODEL.sides[1]:
                classes += " sm-node--b"
            records.append({"index": str(i), "label": str(i + 1), "cls": classes,
                            "style": f"left: {x - NODE_SIZE / 2:.1f}dp; top: {y - NODE_SIZE / 2:.1f}dp;",
                            "tip": MODEL.clips[i]["label"]})
        return records

    def _edges(self):
        if not MODEL.clips:
            return []
        rank = {"matched": 3, "weak": 2, "pending": 1}
        pairs = {}
        for connection in MODEL.connections:
            status = MODEL.results.get(connection["id"], {}).get("status", "pending")
            key = tuple(sorted((connection["clip_a"], connection["clip_b"])))
            if key not in pairs or rank.get(status, 0) > rank.get(pairs[key], 0):
                pairs[key] = status
        positions = self._positions()
        records = []
        for (a, b), status in sorted(pairs.items()):
            (x1, y1), (x2, y2) = positions[a], positions[b]
            length, angle = math.hypot(x2 - x1, y2 - y1), math.atan2(y2 - y1, x2 - x1)
            kind = status if status in ("matched", "weak", "pending") else "failed"
            records.append({"cls": f"sm-edge sm-edge--{kind}",
                            "style": f"left: {x1:.1f}dp; top: {y1:.1f}dp; width: {length:.1f}dp; "
                                     f"transform: rotate({angle:.4f}rad);"})
        return records

    def _frames(self, side):
        clip = MODEL.sides[side]
        if clip is None:
            return []
        frames = MODEL.clips[clip]["keyframes"]
        chosen = MODEL.ranges[side]
        rotation = MODEL.clips[clip].get("rotation", 0)
        records = []
        for index in MODEL.thumbnails(side):
            time, path = frames[index]
            selected = chosen is not None and chosen[0] <= index <= (chosen[0] if chosen[1] is None else chosen[1])
            style = thumbnail_style(path)
            if rotation:
                style += f" transform: rotate({rotation}deg);"
            records.append({"index": str(index), "time": clock(time), "style": style,
                            "cls": "sm-frame sm-frame--selected" if selected else "sm-frame"})
        return records

    def _side_title(self, side):
        clip = MODEL.sides[side]
        if clip is None:
            return lf.ui.tr("slam_matching.pick_first" if side == 0 else "slam_matching.pick_second")
        title = lf.ui.tr("slam_matching.clip").format(number=clip + 1, name=MODEL.clips[clip]["label"])
        chosen = MODEL.range_seconds(side)
        if chosen:
            title += f"   {clock(chosen[0])} – {clock(chosen[1])}"
        return title

    def _connections(self):
        records = []
        for c in MODEL.connections:
            result = MODEL.results.get(c["id"])
            status = result["status"] if result else "pending"
            detail = lf.ui.tr(f"slam_matching.status_{status}").format(
                inliers=result["inliers"] if result else 0, matches=result["matches"] if result else 0,
                scale=f"{100 * result['scale_uncertainty']:.1f}" if result else "0",
                rotation=f"{result['rotation_uncertainty_deg']:.1f}" if result else "0")
            text = (f"{c['clip_a'] + 1}: {clock(c['a_start'])}–{clock(c['a_end'])}   ↔   "
                    f"{c['clip_b'] + 1}: {clock(c['b_start'])}–{clock(c['b_end'])}")
            records.append({"id": str(c["id"]), "text": text, "detail": detail,
                            "cls": f"sm-result sm-result--{status if status in (*_USABLE, 'pending') else 'failed'}"})
        return records

    def _status(self):
        if MODEL.error:
            return MODEL.error
        if not MODEL.waiting:
            return lf.ui.tr("slam_matching.not_waiting")
        return lf.ui.tr("slam_matching.testing") if MODEL.busy else ""

    def _summary(self):
        if not MODEL.clips:
            return ""
        groups = linked_groups(len(MODEL.clips), MODEL.connections, MODEL.results)
        if len(groups) == 1:
            return lf.ui.tr("slam_matching.all_linked").format(count=len(MODEL.clips))
        linked = "  ".join("{" + ", ".join(str(c + 1) for c in g) + "}" for g in groups if len(g) > 1)
        alone = ", ".join(str(g[0] + 1) for g in groups if len(g) == 1)
        return lf.ui.tr("slam_matching.not_all_linked").format(groups=linked or "–", alone=alone or "–")


def open_for(session):
    """Show the window for a session that is waiting for connections."""
    MODEL.attach(session)
    MODEL.poll()
    lf.ui.set_panel_enabled(PANEL_ID, True)
