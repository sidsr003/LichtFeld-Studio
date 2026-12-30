"""Tests for the window where clips are matched by hand."""

import json
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).parent.parent.parent
STRINGS = json.loads(
    (ROOT / "src" / "visualizer" / "gui" / "resources" / "locales" / "en.json").read_text(encoding="utf-8"))


class _Session:
    """Answers every listed connection the way the tracker reports it."""

    def __init__(self):
        clips = [{"label": f"{i}.mp4", "duration": 60.0, "rotation": 0,
                  "keyframes": [(float(t), f"/missing/{i}_{t}.jpg") for t in range(10)]} for i in range(3)]
        self.state = {"waiting": True, "busy": False, "clips": clips, "results": []}
        self.statuses = {}
        self.requests = []

    def manual_matching(self):
        return self.state

    def request_manual_matching(self, connections, finish=False, auto_rest=True):
        self.requests.append(([dict(c) for c in connections], finish, auto_rest))
        if finish:
            self.state["waiting"] = False
            return
        self.state["results"] = [
            {**c, "status": self.statuses.get(c["id"], "matched"), "matches": 90, "inliers": 70,
             "median_px": 1.0, "scale_uncertainty": 0.01, "rotation_uncertainty_deg": 0.3}
            for c in connections]


@pytest.fixture
def panel(monkeypatch):
    lf = ModuleType("lichtfeld")
    lf.ui = SimpleNamespace(
        PanelSpace=SimpleNamespace(FLOATING="floating"), PanelHeightMode=SimpleNamespace(FILL="fill"),
        PanelOption=SimpleNamespace(DEFAULT_CLOSED="closed"))
    lf.ui.tr = lambda key: STRINGS["slam_matching"][key.split(".", 1)[1]]
    monkeypatch.setitem(sys.modules, "lichtfeld", lf)
    monkeypatch.syspath_prepend(str(ROOT / "src" / "python"))
    for name in list(sys.modules):
        if name == "lfs_plugins" or name.startswith("lfs_plugins."):
            monkeypatch.delitem(sys.modules, name)
    return import_module("lfs_plugins.slam_matching_panel")


def _connect(model, clip_a, frames_a, clip_b, frames_b):
    model.pick_clip(clip_a)
    model.pick_clip(clip_b)
    for side, frames in enumerate((frames_a, frames_b)):
        for frame in frames:
            model.pick_frame(side, frame)
    model.add_connection()
    model.poll()


def test_marked_ranges_become_connections_until_every_clip_is_linked(panel):
    session = _Session()
    model = panel.MODEL
    model.attach(session)
    assert model.poll()

    model.pick_clip(0)
    model.pick_clip(0)  # a clip cannot be matched with itself
    assert model.sides == [0, None]
    model.pick_clip(1)
    model.pick_frame(0, 6)
    assert not model.can_add()
    model.pick_frame(0, 2)  # clicked backwards
    model.pick_frame(1, 4)  # a single frame is a range too
    model.add_connection()
    assert session.requests[-1] == ([{"id": 1, "clip_a": 0, "a_start": 2.0, "a_end": 6.0,
                                     "clip_b": 1, "b_start": 4.0, "b_end": 4.0}], False, True)
    model.poll()
    assert panel.linked_groups(3, model.connections, model.results) == [[0, 1], [2]]

    session.statuses[2] = "no_fit"
    _connect(model, 1, (0, 3), 2, (5, 9))
    assert panel.linked_groups(3, model.connections, model.results) == [[0, 1], [2]]
    model.remove_connection(2)
    _connect(model, 1, (0, 3), 2, (6, 9))
    assert panel.linked_groups(3, model.connections, model.results) == [[0, 1, 2]]

    model.auto_rest = False
    model.merge()
    connections, finish, auto_rest = session.requests[-1]
    assert [c["id"] for c in connections] == [1, 3] and finish and not auto_rest
    assert not model.poll()


def test_a_new_session_starts_empty_and_long_clips_are_sampled(panel):
    model = panel.MODEL
    model.attach(_Session())
    model.poll()
    _connect(model, 0, (1,), 1, (2,))

    session = _Session()
    session.state["clips"][0]["keyframes"] = [(t / 2, f"/missing/{t}.jpg") for t in range(1000)]
    model.attach(session)
    model.poll()
    model.pick_clip(0)
    shown = model.thumbnails(0)
    assert model.connections == [] and len(shown) <= panel.MAX_THUMBNAILS
    assert (shown[0], shown[-1]) == (0, 999)
