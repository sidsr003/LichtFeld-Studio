# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Capture Home: build one map of a house from several videos.

Video by video: the first video is tracked as usual, and each further one continues the camera
path from a moment of an earlier one, chosen by the user or searched for.

All at once: the videos are matched against each other first, the user checks the connections,
and then they are added one after another (see capture_home_plan).
"""

import os
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

import lichtfeld as lf

from . import capture_home_plan as planning
from .panels import panel_class
from .types import Panel

__lfs_panel_classes__ = ["CaptureHomePanel"]
__lfs_panel_ids__ = ["lfs.capture_home"]

MAX_THUMBNAILS = 150  # long videos are sampled
LATE_JOIN_SECONDS = 2.0  # a skipped stretch at least this long is reported
FINAL_REFINE_SECONDS = 120.0
_CLOUD_INTERVAL_S = 1.0
# The frames the Capture tab puts in a dataset by default: sharp, well spread, about 2 per second.
DATASET_FRAMES = {"enabled": True, "sharp_only": True, "min_sharpness_ratio": 0.8, "spatial_select": True,
                  "max_overlap_pct": 70.0, "target_max_frames": 0, "target_export_fps": 2.0}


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


class HouseModel:
    """The tab's state, independent of the user interface."""

    def __init__(self):
        self._executor = None
        self._match_executor = None
        self.session = None
        self.publisher = None
        self.matcher = None
        self.match_future = None
        self.work_directory = None
        self.first_video = ""
        self.dense = True
        self.refine = True  # as for a single video
        self.auto = False
        self.sources = []  # all-at-once: the videos
        self.reset()

    def reset(self):
        """Ends any session and forgets its house."""
        if self.session is not None:
            self.session.stop()
        self._remove_cloud()
        self._forget_matches()
        thumbnail_style.cache_clear()  # a new run reuses file names
        self.session = None
        self.publisher = None
        self.snapshot = {}
        self.revision = None
        self.next_cloud = 0.0
        self.videos = []
        self.parent = None
        self.moment = None  # keyframe index in the parent video
        self.next_video = ""
        self.requested_round = None
        self.export = None
        self.dataset = None
        self.opening = False  # the exported dataset is loading
        self.error = ""
        self.building = False  # the session is adding the videos of a reviewed plan
        self.steps = None
        self.parts = []  # the plan's part behind each house video
        self.placed = None  # videos in the map, once building is done
        self.videos_before = 0

    def _forget_matches(self):
        if self.matcher is not None:
            self.matcher.cancel()
        if self.work_directory is not None:
            if self.match_future is None or self.match_future.done():
                shutil.rmtree(self.work_directory, ignore_errors=True)
            else:
                directory = self.work_directory
                self.match_future.add_done_callback(lambda _: shutil.rmtree(directory, ignore_errors=True))
        self.matcher = None
        self.match_future = None
        self.work_directory = None
        self.found = None  # the matcher's result
        self.joins = {}
        self.root = 0

    # All at once: collecting the videos, matching them and reviewing the result.

    @property
    def stage(self):
        """Before the session: collect, matching or review."""
        if self.match_future is not None:
            return "matching"
        return "review" if self.found is not None else "collect"

    def add_videos(self, paths):
        self.sources += [str(p) for p in paths if str(p) not in self.sources]

    def add_folder(self, folder):
        if not folder:
            return
        paths = lf.slam.discover_video_files(str(folder))
        self.error = "" if paths else lf.ui.tr("capture_home.no_videos_found")
        self.add_videos(paths)

    def remove_video(self, index):
        if self.stage == "collect" and 0 <= index < len(self.sources):
            del self.sources[index]

    def find_matches(self):
        if self.session is not None or self.stage != "collect" or not self.sources:
            return
        self.error = ""
        if len(self.sources) == 1:  # nothing to connect
            self._review({"videos": [{"path": self.sources[0], "duration": 0.0, "times": [], "thumbnails": []}],
                          "matches": []})
            return
        try:
            self.matcher = lf.slam.VideoMatcher()
            self.work_directory = tempfile.mkdtemp(prefix="lfs-capture-home-")
        except Exception as error:
            self.error = str(error)
            return
        if self._match_executor is None:
            self._match_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="capture-home-match")
        self.match_future = self._match_executor.submit(self.matcher.run, list(self.sources), self.work_directory)
        self.match_future.add_done_callback(lambda _: lf.ui.request_redraw())

    def cancel_matching(self):
        self._forget_matches()

    def _finish_matching(self):
        if self.match_future is None or not self.match_future.done():
            return
        future, self.match_future = self.match_future, None
        self.matcher = None
        try:
            self._review(future.result())
        except Exception as error:
            self._forget_matches()
            self.error = str(error)

    def _review(self, found):
        self.found = found
        self.root = planning.default_root(len(self.sources), found["matches"])
        self.joins = planning.plan(len(self.sources), found["matches"], self.root)

    def back_to_videos(self):
        if self.session is None:
            self._forget_matches()

    def name(self, video):
        return Path(self.sources[video]).name

    def frame(self, video, seconds):
        """(index, time, thumbnail) of the compared frame of `video` nearest `seconds`."""
        info = self.found["videos"][video]
        if not info["times"]:
            return 0, seconds, ""
        index = min(range(len(info["times"])), key=lambda i: abs(info["times"][i] - seconds))
        return index, info["times"][index], info["thumbnails"][index]

    def step(self, child, side, delta):
        """Moves one end of a join by `delta` compared frames. `side` is parent or child."""
        join = self.joins[child]
        video = join.parent if side == "parent" else join.child
        times = self.found["videos"][video]["times"]
        if not times:
            return
        index = self.frame(video, getattr(join, f"{side}_time"))[0]
        seconds = times[min(max(index + delta, 0), len(times) - 1)]
        self.joins[child] = replace(join, **{f"{side}_time": seconds}, manual=True, included=True,
                                    inliers=0, support=0)

    def next_suggestion(self, child):
        options = [join for join in planning.suggestions(self.found["matches"], child)
                   if not planning.makes_loop(self.joins, child, join.parent)]
        if not options:
            return
        now = self.joins[child]
        places = [(join.parent, join.parent_time, join.child_time) for join in options]
        current = (now.parent, now.parent_time, now.child_time)
        index = (places.index(current) + 1) % len(options) if current in places else 0
        self.joins[child] = options[index]

    def other_video(self, child):
        """Joins `child` to the next video along, for the user to pick the moments."""
        count = len(self.sources)
        current = self.joins[child].parent
        for offset in range(1, count + 1):
            parent = (current + offset) % count
            if parent != child and not planning.makes_loop(self.joins, child, parent):
                times = self.found["videos"][parent]["times"]
                self.joins[child] = planning.Join(child, parent, times[len(times) // 2] if times else 0.0, 0.0,
                                                  manual=True)
                return

    def toggle_included(self, child):
        join = self.joins[child]
        self.joins[child] = replace(join, included=not join.included,
                                    manual=join.manual or (not join.included and not join.confident))

    def set_root(self, video):
        if self.stage == "review" and 0 <= video < len(self.sources):
            self.joins = planning.reroot(len(self.sources), self.found["matches"], self.joins, self.root, video)
            self.root = video

    def can_build(self):
        return (self.session is None and self.stage == "review"
                and all(planning.leads_to_root(self.joins, child, self.root)
                        for child, join in self.joins.items() if join.included))

    def build(self):
        if not self.can_build():
            return
        self.first_video = self.sources[self.root]
        self.start()
        if self.session is not None:
            self.building = True
            self.parts = [planning.Part(self.root)]

    def _advance(self):
        """Gives the waiting session the next part of the plan."""
        try:
            if self.steps is None:
                if not self.joined(0):
                    self.error = lf.ui.tr("capture_home.first_failed")
                    self.building = False
                    self.placed = set()
                    self.finish()
                    return
                durations = [video["duration"] for video in self.found["videos"]]
                self.steps = planning.build_steps(self.root, self.joins, self.found["matches"], durations)
                part = next(self.steps)
            else:
                connected = len(self.videos) > self.videos_before and self.joined(len(self.videos) - 1)
                part = self.steps.send(len(self.videos) - 1 if connected else None)
        except StopIteration as done:
            self.placed = done.value
            self.finish()
            return
        try:
            self.session.add_house_room(self.sources[part.video], *part.start, begin=part.begin, end=part.end,
                                        reverse=part.reverse)
        except Exception as error:
            # The user can still finish with what is in the map.
            self.error = str(error)
            self.building = False
            return
        self.videos_before = len(self.videos)
        del self.parts[self.videos_before:]  # a video that would not open leaves no house video
        self.parts.append(part)
        self.requested_round = self.snapshot["house"]["round"]

    def missing(self):
        """Names of the videos that did not get into the map."""
        if self.placed is None:
            return []
        return [self.name(video) for video in range(len(self.sources)) if video not in self.placed]

    @property
    def phase(self):
        """One of idle, tracking, waiting, finishing, finished, failed."""
        if self.session is None:
            return "idle"
        phase = self.snapshot.get("phase", "")
        if phase == "finished":
            return "finished"
        if phase in ("stopped", "error"):
            return "failed"
        if phase in ("refining", "colorizing"):
            return "finishing"
        house = self.snapshot.get("house")
        if house and house["waiting"] and (self.requested_round is None or house["round"] > self.requested_round):
            return "waiting"
        return "tracking"

    def start(self):
        if self.session is not None or not self.first_video:
            return
        kwargs = {"house": True, "fps": 30.0, "realtime": False, "save_camera_images": True,
                  "color_transform": "auto",  # HDR and log footage, converted as in Capture
                  "no_dense": not self.dense, "bulk_publish_interval": 1.0,
                  "final_sparse_ba_budget_seconds": FINAL_REFINE_SECONDS if self.refine else 0.0}
        try:
            session = lf.slam.Session()
            session.start(self.first_video, **kwargs)
        except Exception as error:
            self.error = str(error)
            return
        self.error = ""
        self.session = session
        self.publisher = lf.slam.ScenePublisher()
        self.publisher.set_transient(True)

    def poll(self):
        if self.session is None:
            self._finish_matching()
            if self.match_future is not None:
                lf.ui.request_redraw()  # keeps the progress moving
            return
        state = self.session.snapshot(self.revision if self.revision is not None else 2**64 - 1)
        if state is not None:
            self.revision = state["revision"]
            state.pop("preview", None)
            self.snapshot = state
            house = state.get("house")
            if house:
                self.videos = house["videos"]
            if self.phase == "waiting":
                self.requested_round = None
                if self.building and self.placed is None:
                    self._advance()
        self._show_cloud(state is not None)
        self._finish_export()
        self._finish_opening()

    def _show_cloud(self, changed):
        if self.dataset is not None:
            return  # the exported dataset replaces the live preview, which must not be drawn over it
        now = time.monotonic()
        full = now >= self.next_cloud or (changed and self.phase in ("waiting", "finished"))
        if full:
            self.next_cloud = now + _CLOUD_INTERVAL_S
        if not self.publisher.publish(self.session, full):
            return
        settings = lf.get_render_settings()
        if settings is not None:
            settings.point_cloud_mode = True
            settings.show_camera_frustums = True
            settings.camera_frustum_scale = 0.045
            settings.voxel_size = 0.0015

    def _remove_cloud(self):
        scene = lf.get_scene() if self.publisher is not None else None
        if scene is not None and self.publisher.name and scene.get_node(self.publisher.name) is not None:
            scene.remove_node(self.publisher.name)

    def joined(self, index):
        return 0 <= index < len(self.videos) and bool(self.videos[index]["keyframes"])

    def pick_video(self, index):
        """Chooses the video to start from. Picking it again goes back to searching."""
        if self.joined(index):
            self.parent, self.moment = None if index == self.parent else index, None

    def pick_moment(self, index):
        if self.parent is not None and 0 <= index < len(self.videos[self.parent]["keyframes"]):
            self.moment = index

    def thumbnails(self):
        """Keyframe indices offered as starting moments."""
        if self.parent is None:
            return []
        count = len(self.videos[self.parent]["keyframes"])
        if count <= MAX_THUMBNAILS:
            return list(range(count))
        return sorted({round(i * (count - 1) / (MAX_THUMBNAILS - 1)) for i in range(MAX_THUMBNAILS)})

    def moment_seconds(self):
        if self.parent is None or self.moment is None:
            return None
        return self.videos[self.parent]["keyframes"][self.moment][0]

    def can_add(self):
        # Without a video picked, the start is searched for. With one, its moment is still needed.
        return (self.phase == "waiting" and bool(self.next_video) and (self.parent is None or self.moment is not None)
                and any(self.joined(i) for i in range(len(self.videos))))

    def add_room(self):
        if not self.can_add():
            return
        start = () if self.parent is None else (self.parent, self.moment_seconds())
        try:
            self.session.add_house_room(self.next_video, *start)
        except Exception as error:
            self.error = str(error)
            return
        self.requested_round = self.snapshot["house"]["round"]
        self.parent = self.moment = None
        self.next_video = ""
        self.error = ""

    def finish(self):
        if self.phase != "waiting":
            return
        try:
            self.session.finish_house()
        except Exception as error:
            self.error = str(error)
            return
        self.requested_round = self.snapshot["house"]["round"]

    def export_dataset(self, folder):
        """Writes a dataset into a new folder inside `folder`, then opens it."""
        if self.phase != "finished" or self.export is not None or not folder:
            return
        base = f"{Path(self.first_video).stem}_house"
        destination, number = Path(folder) / base, 2
        while destination.exists():
            destination, number = Path(folder) / f"{base}_{number}", number + 1
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="capture-home")
        self.error = ""
        self.dataset = destination
        self.export = self._executor.submit(
            self.session.export_colmap, str(destination), 4000000, DATASET_FRAMES,
            output_transform=self.publisher.dataset_output_transform())
        self.export.add_done_callback(lambda _: lf.ui.request_redraw())

    def _finish_export(self):
        if self.export is None or not self.export.done():
            return
        export, self.export = self.export, None
        try:
            export.result()
            settings = lf.get_render_settings()
            if settings is not None:
                settings.point_cloud_mode = False
            # The training settings the Capture tab applies, set before loading reads them.
            params = lf.optimization_params()
            if params and params.has_params():
                masks = self.dataset / "masks"
                params.mask_mode = (lf.MaskMode.IGNORE if masks.is_dir() and any(masks.iterdir())
                                    else lf.MaskMode.NONE)
                params.gut = False
                params.undistort = False
                params.pose_opt = True
            lf.load_file(str(self.dataset), is_dataset=True, min_track_length=0,
                         discard_changes=True, preserve_view=True)
            self.opening = True
        except Exception as error:
            self.dataset = None
            self.error = str(error)

    def _finish_opening(self):
        """Settings that depend on the loaded cameras, once the dataset is in the scene."""
        if not self.opening or Path(lf.dataset_params().data_path) != self.dataset:
            return
        scene = lf.get_scene()
        if scene is None or not scene.get_active_cameras():
            return
        self.opening = False
        params = lf.optimization_params()
        if params and params.has_params():
            params.undistort = scene.has_active_distorted_cameras() and scene.can_undistort_active_cameras()
            if hasattr(params, "clear_auto_schedule_manual_override_and_reconcile"):
                params.clear_auto_schedule_manual_override_and_reconcile()


MODEL = HouseModel()


@panel_class("capture_home")
class CaptureHomePanel(Panel):
    def __init__(self):
        self._handle = None
        self._signature = None

    def on_bind_model(self, ctx):
        model = ctx.create_data_model("capture_home")
        if model is None:
            return
        model.bind_record_list("videos")
        model.bind_record_list("moments")
        model.bind_record_list("sources")
        model.bind_record_list("cards")
        for flag in ("is_tracking", "is_finishing", "is_finished", "is_failed"):
            model.bind_func(flag, lambda phase=flag[3:]: MODEL.phase == phase)
        model.bind_func("is_idle", lambda: MODEL.phase == "idle")
        model.bind_func("is_waiting", lambda: MODEL.phase == "waiting" and not MODEL.building)
        model.bind_func("choosing_mode", lambda: MODEL.phase == "idle" and MODEL.stage == "collect")
        model.bind_func("manual_mode", lambda: not MODEL.auto)
        model.bind_func("auto_mode", lambda: MODEL.auto)
        model.bind_func("is_manual_setup", lambda: MODEL.phase == "idle" and not MODEL.auto)
        for flag in ("is_collect", "is_matching", "is_review"):
            model.bind_func(flag, lambda stage=flag[3:]: MODEL.auto and MODEL.phase == "idle" and MODEL.stage == stage)
        model.bind_func("can_match", lambda: bool(MODEL.sources))
        model.bind_func("can_build", lambda: MODEL.can_build())
        model.bind_func("matching_text", self._matching_text)
        model.bind_func("root_text", lambda: lf.ui.tr("capture_home.root_label").format(name=MODEL.name(MODEL.root))
                        if MODEL.stage == "review" else "")
        model.bind_func("can_discard", lambda: MODEL.phase != "idle")
        model.bind_func("first_video", lambda: Path(MODEL.first_video).name)
        model.bind_func("can_start", lambda: bool(MODEL.first_video))
        model.bind_func("dense", lambda: MODEL.dense)
        model.bind_func("refine", lambda: MODEL.refine)
        model.bind_func("has_videos", lambda: bool(MODEL.videos))
        model.bind_func("choosing_moment", lambda: MODEL.phase == "waiting" and not MODEL.building
                        and MODEL.parent is not None)
        model.bind_func("moment_text", self._moment_text)
        model.bind_func("next_video", lambda: Path(MODEL.next_video).name)
        model.bind_func("can_add", lambda: MODEL.can_add())
        model.bind_func("status", self._status)
        model.bind_func("error", self._error)
        model.bind_func("has_error", lambda: bool(self._error()))
        model.bind_func("can_export", lambda: MODEL.export is None)

        events = {
            "browse_first": self._browse_first,
            "browse_next": self._browse_next,
            "toggle_dense": lambda: setattr(MODEL, "dense", not MODEL.dense),
            "toggle_refine": lambda: setattr(MODEL, "refine", not MODEL.refine),
            "start": MODEL.start,
            "add_room": MODEL.add_room,
            "finish": MODEL.finish,
            "export": lambda: MODEL.export_dataset(lf.ui.open_folder_dialog()),
            "discard": MODEL.reset,
            "mode_manual": lambda: setattr(MODEL, "auto", False),
            "mode_auto": lambda: setattr(MODEL, "auto", True),
            "add_video": self._browse_source,
            "add_folder": lambda: MODEL.add_folder(lf.ui.open_folder_dialog()),
            "find_matches": MODEL.find_matches,
            "cancel_matching": MODEL.cancel_matching,
            "back": MODEL.back_to_videos,
            "build": MODEL.build,
        }
        for name, action in events.items():
            model.bind_event(name, lambda _h, _e, _a, action=action: self._do(action))
        indexed = {
            "pick_video": MODEL.pick_video,
            "pick_moment": MODEL.pick_moment,
            "remove_video": MODEL.remove_video,
            "set_root": MODEL.set_root,
            "next_suggestion": MODEL.next_suggestion,
            "other_video": MODEL.other_video,
            "toggle_included": MODEL.toggle_included,
            "parent_back": lambda child: MODEL.step(child, "parent", -1),
            "parent_on": lambda child: MODEL.step(child, "parent", 1),
            "child_back": lambda child: MODEL.step(child, "child", -1),
            "child_on": lambda child: MODEL.step(child, "child", 1),
        }
        for name, action in indexed.items():
            model.bind_event(name, lambda _h, _e, args, action=action: self._pick(action, args))
        self._handle = model.get_handle()

    def on_mount(self, doc):
        self._signature = None

    def on_unmount(self, doc):
        doc.remove_data_model("capture_home")
        self._handle = None

    def on_update(self, doc):
        MODEL.poll()
        return self._refresh()

    def _browse_first(self):
        path = lf.ui.open_video_file_dialog()
        if path:
            MODEL.first_video = str(path)

    def _browse_next(self):
        path = lf.ui.open_video_file_dialog()
        if path:
            MODEL.next_video = str(path)

    def _browse_source(self):
        path = lf.ui.open_video_file_dialog()
        if path:
            MODEL.add_videos([path])

    def _do(self, action):
        action()
        self._refresh()

    def _pick(self, action, args):
        if args:
            action(int(float(args[0])))
            self._refresh()

    def _refresh(self):
        videos, moments = self._videos(), self._moments()
        sources, cards = self._sources(), self._cards()
        signature = (videos, moments, sources, cards, MODEL.phase, MODEL.auto, MODEL.stage, self._matching_text(),
                     MODEL.first_video, MODEL.next_video, MODEL.dense, MODEL.refine, MODEL.parent, MODEL.moment,
                     MODEL.export is None, self._status(), self._error())
        if signature == self._signature:
            return False
        self._signature = signature
        if self._handle:
            self._handle.update_record_list("videos", videos)
            self._handle.update_record_list("moments", moments)
            self._handle.update_record_list("sources", sources)
            self._handle.update_record_list("cards", cards)
            self._handle.dirty_all()
        return True

    def _matching_text(self):
        if MODEL.match_future is None:
            return ""
        fraction, message = MODEL.matcher.progress()
        return lf.ui.tr("capture_home.matching").format(percent=int(100 * fraction), step=message)

    def _sources(self):
        return [{"index": str(index), "name": Path(path).name} for index, path in enumerate(MODEL.sources)]

    def _cards(self):
        """One per video but the first: where it joins, and a picture of both sides."""
        if MODEL.session is not None or MODEL.stage != "review":
            return []
        records = []
        for child in sorted(MODEL.joins):
            join = MODEL.joins[child]
            classes = "ch-card"
            if not join.included:
                detail = lf.ui.tr("capture_home.confidence_none" if not join.inliers and not join.manual
                                  else "capture_home.left_out")
                classes += " ch-card--out"
            elif join.manual:
                detail = lf.ui.tr("capture_home.confidence_manual")
            else:
                detail = lf.ui.tr("capture_home.confidence_good" if join.confident
                                  else "capture_home.confidence_weak").format(count=join.inliers)
                if not join.confident:
                    classes += " ch-card--weak"
            _, parent_time, parent_picture = MODEL.frame(join.parent, join.parent_time)
            _, child_time, child_picture = MODEL.frame(join.child, join.child_time)
            records.append({
                "index": str(child), "cls": classes, "detail": detail,
                "title": lf.ui.tr("capture_home.card_title").format(child=MODEL.name(child),
                                                                    parent=MODEL.name(join.parent)),
                "parent_style": thumbnail_style(parent_picture), "parent_time": clock(parent_time),
                "child_style": thumbnail_style(child_picture), "child_time": clock(child_time),
                "toggle": lf.ui.tr("capture_home.leave_out" if join.included else "capture_home.use"),
            })
        return records

    def _videos(self):
        records = []
        for index, video in enumerate(MODEL.videos):
            count = len(video["keyframes"])
            # The video being processed has no views listed yet.
            processing = (not count and index == len(MODEL.videos) - 1
                          and MODEL.phase in ("tracking", "finishing"))
            classes = "ch-video"
            if count:
                detail = lf.ui.tr("capture_home.views").format(count=count)
            elif processing:
                detail = lf.ui.tr("capture_home.processing")
            else:
                detail = lf.ui.tr("capture_home.not_connected")
                classes += " ch-video--failed"
            if index == MODEL.parent:
                classes += " ch-video--selected"
            part = MODEL.parts[index] if index < len(MODEL.parts) else None
            join = self._join_text(video, part) if count or processing else ""
            name = f"{index + 1}. {Path(video['path']).name}"
            # All at once, a video is added in parts: say which this is.
            if index and part:
                key = "capture_home.backwards" if part.reverse else "capture_home.forwards"
                name += " " + lf.ui.tr(key).format(time=clock(part.end if part.reverse else part.begin))
            records.append({"index": str(index), "name": name, "detail": detail, "join": join, "cls": classes})
        return records

    def _join_text(self, video, part=None):
        """Where the video was found to continue the map, and what was skipped to get there."""
        if not video.get("join"):
            return ""
        number, seconds, own_seconds = video["join"]
        text = lf.ui.tr("capture_home.joined").format(number=number + 1, time=clock(seconds))
        # Tracking starts at one end of the part; what lies before the match is lost.
        if part and part.reverse:
            start, end = own_seconds, part.end
        else:
            start, end = part.begin if part else 0.0, own_seconds
        if end - start >= LATE_JOIN_SECONDS:
            text += " " + lf.ui.tr("capture_home.joined_late").format(start=clock(start), end=clock(end))
        return text

    def _moments(self):
        if MODEL.phase != "waiting" or MODEL.parent is None:
            return []
        video = MODEL.videos[MODEL.parent]
        records = []
        for index in MODEL.thumbnails():
            seconds, path = video["keyframes"][index]
            style = thumbnail_style(path)
            if video["rotation"]:
                style += f" transform: rotate({video['rotation']}deg);"
            records.append({"index": str(index), "time": clock(seconds), "style": style,
                            "cls": "ch-moment ch-moment--selected" if index == MODEL.moment else "ch-moment"})
        return records

    def _moment_text(self):
        if MODEL.parent is None:
            return lf.ui.tr("capture_home.automatic") if MODEL.next_video else ""
        seconds = MODEL.moment_seconds()
        return "" if seconds is None else lf.ui.tr("capture_home.starts_at").format(
            number=MODEL.parent + 1, time=clock(seconds))

    def _status(self):
        if MODEL.export is not None:
            return lf.ui.tr("capture_home.exporting")
        if MODEL.phase == "finished" and MODEL.dataset:
            return lf.ui.tr("capture_home.exported").format(path=MODEL.dataset)
        return str(MODEL.snapshot.get("message", "")) if MODEL.phase != "idle" else ""

    def _error(self):
        house = MODEL.snapshot.get("house")
        if MODEL.error:
            return MODEL.error
        if MODEL.phase == "idle" and MODEL.stage == "review" and not MODEL.can_build():
            return lf.ui.tr("capture_home.loop_error")
        if MODEL.phase == "finished" and MODEL.missing():
            return lf.ui.tr("capture_home.not_added").format(names=", ".join(MODEL.missing()))
        if MODEL.phase == "waiting" and not MODEL.building:
            if house["error"]:
                return lf.ui.tr("capture_home.cannot_open").format(error=house["error"])
            if MODEL.videos and not MODEL.videos[-1]["keyframes"]:
                return lf.ui.tr("capture_home.last_not_connected")
        if MODEL.phase == "failed":
            return str(MODEL.snapshot.get("error", ""))
        # A source that is not an ordinary video is tracked without ever waiting for another.
        if MODEL.phase == "finished" and not house:
            return lf.ui.tr("capture_home.unsupported")
        return ""
