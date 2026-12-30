"""Tests for recording viewport snapshots in the Selective Refinement tab."""

import json
import math
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


class _Tensor:
    def __init__(self, values=None):
        self.values = values

    def cpu(self):
        return self

    def tolist(self):
        return self.values

    def to(self, _dtype):
        return self

    def __truediv__(self, _divisor):
        return self


def _view(yaw_degrees=0.0, width=3840, height=2160):
    c, s = math.cos(math.radians(yaw_degrees)), math.sin(math.radians(yaw_degrees))
    return SimpleNamespace(
        rotation=_Tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]),
        translation=_Tensor([1.0, 2.0, 3.0]),
        width=width, height=height, fov_y=60.0, orthographic=False, ortho_scale=1.0,
    )


@pytest.fixture
def viewer(monkeypatch):
    """The recorder module against a stand-in viewer whose camera and scene the test controls."""
    state = SimpleNamespace(view=_view(), has_scene=True, rendered=[], scheduled=[])
    lf = ModuleType("lichtfeld")
    lf.has_scene = lambda: state.has_scene
    lf.get_current_view = lambda: state.view

    def render(rotation, translation, width, height, fov, **_options):
        state.rendered.append((width, height))
        return _Tensor()

    lf.render_view_u8 = render
    lf.io = SimpleNamespace(save_image=lambda path, _image, **_options: Path(path).write_bytes(b"jpg"))
    lf.ui = SimpleNamespace(schedule_on_ui_thread=state.scheduled.append, request_redraw=lambda: None)
    lf.log = SimpleNamespace(warn=lambda _message: None, error=lambda _message: None)

    monkeypatch.setitem(sys.modules, "lichtfeld", lf)
    monkeypatch.syspath_prepend(str(Path(__file__).parent.parent.parent / "src" / "python"))
    for name in list(sys.modules):
        if name == "lfs_plugins" or name.startswith("lfs_plugins."):
            monkeypatch.delitem(sys.modules, name)
    module = import_module("lfs_plugins.selective_refinement_recorder")
    # Tests take snapshots by hand, so keep the timer from firing.
    monkeypatch.setattr(module, "CAPTURE_INTERVAL_S", 3600)
    state.module = module
    yield state
    module.RECORDER.stop()


def _start(viewer, folder):
    recorder = viewer.module.RECORDER
    recorder.output_folder = str(folder)
    recorder.start()
    return recorder


def _tick(recorder):
    recorder._tick(recorder._stop_timer)


def test_snapshots_are_taken_only_when_the_view_changes(viewer, tmp_path):
    recorder = _start(viewer, tmp_path)
    viewer.view = _view(yaw_degrees=0.5)
    _tick(recorder)
    viewer.view = _view(yaw_degrees=10)
    _tick(recorder)
    recorder.stop()

    folder = recorder.last_recording.folder
    manifest = json.loads((folder / "cameras.json").read_text(encoding="utf-8"))
    assert [frame["file"] for frame in manifest["frames"]] == ["frame_0001.jpg", "frame_0002.jpg"]
    assert sorted(path.name for path in folder.iterdir()) == ["cameras.json", "frame_0001.jpg", "frame_0002.jpg"]
    assert manifest["frames"][1]["rotation"] == viewer.view.rotation.values
    assert manifest["frames"][1]["position"] == [1.0, 2.0, 3.0]
    # A 4K viewport is scaled down to keep saving quick.
    assert viewer.rendered == [(1920, 1080), (1920, 1080)]


def test_each_recording_gets_its_own_folder_and_late_ticks_are_ignored(viewer, tmp_path):
    recorder = _start(viewer, tmp_path)
    stale_timer = recorder._stop_timer
    recorder.stop()
    first = recorder.last_recording
    viewer.view = _view(yaw_degrees=30)
    recorder._tick(stale_timer)
    assert len(first.frames) == 1

    _start(viewer, tmp_path)
    assert recorder.recording.folder != first.folder


def test_recording_stops_when_the_scene_is_closed(viewer, tmp_path):
    recorder = _start(viewer, tmp_path)
    viewer.has_scene = False
    _tick(recorder)
    assert not recorder.is_recording
    assert recorder.error == ""
    assert len(recorder.last_recording.frames) == 1


def test_a_failed_render_stops_recording_and_leaves_no_empty_folder(viewer, tmp_path, monkeypatch):
    monkeypatch.setattr(sys.modules["lichtfeld"], "render_view_u8", lambda *_args, **_options: None)
    recorder = _start(viewer, tmp_path)
    assert not recorder.is_recording
    assert "rendered" in recorder.error
    assert list(tmp_path.iterdir()) == []
