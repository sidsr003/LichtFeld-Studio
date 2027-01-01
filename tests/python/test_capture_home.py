"""Tests for the Capture Home tab, where a house is built video by video."""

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
    """Takes videos the way the tracker does: it asks, tracks, and asks again."""

    def __init__(self):
        self.started, self.added, self.exports = None, [], []
        self.videos, self.round, self.revision = [], 0, 0
        self.state = {"phase": "tracking", "revision": 0}

    def start(self, video, **options):
        self.started = (video, options)

    def ask(self, video, views=3, error=""):
        """The tracker finished a video (with `views` keyframes) and waits for the next."""
        if video:
            self.videos.append({"path": video, "rotation": 0,
                                "keyframes": [(float(t), f"/missing/{t}.jpg") for t in range(views)]})
        self.round += 1
        self.publish("tracking", True, error)

    def publish(self, phase, waiting=False, error=""):
        self.revision += 1
        self.state = {"phase": phase, "revision": self.revision, "house": {
            "waiting": waiting, "round": self.round, "videos": list(self.videos), "error": error}}

    def snapshot(self, since):
        return None if since == self.revision else dict(self.state)

    def add_house_room(self, video, from_video=None, from_time=None):
        self.added.append((video, from_video, from_time))

    def finish_house(self):
        self.added.append("finish")

    def stop(self):
        pass

    def export_colmap(self, destination, max_points, selection, output_transform=None):
        assert selection["enabled"]  # not every keyframe, as in Capture
        self.exports.append((destination, output_transform))


@pytest.fixture
def app(monkeypatch):
    state = SimpleNamespace(session=_Session(), loaded=[], drawn=[])
    lf = ModuleType("lichtfeld")
    lf.slam = SimpleNamespace(
        Session=lambda: state.session,
        ScenePublisher=lambda: SimpleNamespace(
            name="", set_transient=lambda _on: None,
            publish=lambda _session, _full: state.drawn.append(True) and False,
            dataset_output_transform=lambda: "level"))
    lf.ui = SimpleNamespace(tr=lambda key: STRINGS["capture_home"][key.split(".", 1)[1]],
                            request_redraw=lambda: None,
                            PanelSpace=SimpleNamespace(MAIN_PANEL_TAB="tab"),
                            PanelHeightMode=SimpleNamespace(FILL="fill"), PanelOption=SimpleNamespace())
    lf.get_scene = lambda: None
    lf.get_render_settings = lambda: None
    state.params = SimpleNamespace(has_params=lambda: True, undistort=None, pose_opt=False)
    lf.optimization_params = lambda: state.params
    lf.MaskMode = SimpleNamespace(IGNORE="ignore", NONE="none")
    lf.dataset_params = lambda: SimpleNamespace(data_path=state.loaded[-1] if state.loaded else "")
    lf.load_file = lambda path, **_options: state.loaded.append(path)
    state.lf = lf
    monkeypatch.setitem(sys.modules, "lichtfeld", lf)
    monkeypatch.syspath_prepend(str(ROOT / "src" / "python"))
    for name in list(sys.modules):
        if name == "lfs_plugins" or name.startswith("lfs_plugins."):
            monkeypatch.delitem(sys.modules, name)
    state.model = import_module("lfs_plugins.capture_home_panel").HouseModel()
    return state


def test_rooms_are_chained_from_chosen_moments_and_exported(app, tmp_path):
    model, session = app.model, app.session
    model.first_video = "/videos/hall.mp4"
    model.start()
    assert session.started[1]["house"]
    model.poll()
    assert model.phase == "tracking"

    session.ask("/videos/hall.mp4", views=5)
    model.poll()
    assert model.phase == "waiting"
    model.next_video = "/videos/bedroom.mp4"
    model.pick_video(0)
    assert not model.can_add()  # a video picked, but no moment of it yet
    model.pick_moment(3)
    model.add_room()
    assert session.added == [("/videos/bedroom.mp4", 0, 3.0)]
    model.poll()
    assert model.phase == "tracking"  # the old request is not an invitation to add again

    session.ask("/videos/bedroom.mp4", views=0)  # its start was not recognised
    model.poll()
    assert model.phase == "waiting" and not model.joined(1)
    model.pick_video(1)
    assert model.parent is None

    model.finish()
    assert session.added[-1] == "finish"
    session.publish("finished")
    model.poll()
    assert model.phase == "finished"
    (tmp_path / "hall_house").mkdir()
    model.export_dataset(str(tmp_path))
    model.export.result()
    model.poll()
    assert session.exports == [(str(tmp_path / "hall_house_2"), "level")]
    assert app.loaded == [str(tmp_path / "hall_house_2")]
    assert app.params.pose_opt and app.params.undistort is False

    # Once the cameras are in the scene, distorted lenses are undistorted for training.
    app.lf.get_scene = lambda: SimpleNamespace(
        get_active_cameras=lambda: ["camera"], has_active_distorted_cameras=lambda: True,
        can_undistort_active_cameras=lambda: True, get_node=lambda _name: None)
    app.drawn.clear()
    model.poll()
    assert app.params.undistort is True
    assert not app.drawn  # the live preview is not drawn over the opened dataset


def test_a_start_can_be_left_to_be_found_and_is_then_shown(app):
    model, session = app.model, app.session
    panel = import_module("lfs_plugins.capture_home_panel")
    panel.MODEL = model
    view = panel.CaptureHomePanel()
    model.first_video = "/videos/hall.mp4"
    model.start()
    session.ask("/videos/hall.mp4", views=5)
    model.poll()
    model.next_video = "/videos/bedroom.mp4"
    model.pick_video(0)
    model.pick_moment(2)
    model.pick_video(0)  # picking it again goes back to searching
    assert model.parent is None and model.can_add()
    model.add_room()
    assert session.added == [("/videos/bedroom.mp4", None, None)]

    session.videos.append({"path": "/videos/bedroom.mp4", "rotation": 0, "keyframes": [], "join": (0, 12.0, 8.0)})
    session.publish("tracking")
    model.poll()
    record = view._videos()[1]
    assert record["detail"] == STRINGS["capture_home"]["processing"] and "failed" not in record["cls"]
    assert record["join"] == ("Continues video 1 at 0:12.0. "
                              "Found at 0:08.0 of this video; what comes before is not used.")


def test_a_video_that_will_not_open_can_be_chosen_again(app):
    model, session = app.model, app.session
    model.first_video = "/videos/hall.mp4"
    model.start()
    session.ask("/videos/hall.mp4")
    model.poll()
    model.pick_video(0)
    model.pick_moment(1)
    model.next_video = "/videos/broken.mp4"
    model.add_room()
    session.ask(None, error="bad file")
    model.poll()
    assert model.phase == "waiting" and len(model.videos) == 1
    model.reset()
    assert model.phase == "idle" and model.videos == []
