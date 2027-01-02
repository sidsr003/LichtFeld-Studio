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

    def add_house_room(self, video, from_video=None, from_time=None, **part):
        self.added.append((video, from_video, from_time))
        self.part = part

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
                              "0:00.0 to 0:08.0 of this video is not used.")


def _planner():
    return import_module("lfs_plugins.capture_home_plan")


# (first video, seconds, second video, seconds, matched points, neighbours that match)
_MATCHES = [(0, 12.0, 1, 10.0, 200, 5),
            (0, 20.0, 2, 0.5, 60, 4),
            (1, 25.0, 2, 8.0, 150, 5),
            (0, 3.0, 3, 4.0, 90, 1)]  # a single frame that looks alike


def test_the_strongest_solid_matches_join_the_videos(app):
    planning = _planner()
    root = planning.default_root(4, _MATCHES)
    assert root == 1
    joins = planning.plan(4, _MATCHES, root)
    assert (joins[0].parent, joins[0].child_time) == (1, 12.0)
    assert (joins[2].parent, joins[2].parent_time, joins[2].child_time) == (1, 25.0, 8.0)
    assert not joins[3].included  # left for the user to place

    # Starting the map elsewhere keeps the connections and turns them round.
    joins = planning.reroot(4, _MATCHES, joins, 1, 2)
    assert (joins[1].parent, joins[1].parent_time, joins[1].child_time) == (2, 8.0, 25.0)
    assert joins[0].parent == 1 and 2 not in joins
    assert planning.leads_to_root(joins, 0, 2)
    assert planning.makes_loop(joins, 1, 0) and not planning.makes_loop(joins, 0, 2)


def test_each_video_is_built_forwards_and_then_backwards_from_its_join(app):
    planning = _planner()
    joins = planning.plan(3, _MATCHES[:3], 0)
    steps = planning.build_steps(0, joins, _MATCHES[:3], [40.0, 30.0, 20.0])
    forward = next(steps)
    assert (forward.video, forward.begin, forward.end, forward.reverse, forward.start) == (1, 10.0, None, False,
                                                                                         (0, 12.0))
    backward = steps.send(1)
    assert (backward.video, backward.begin, backward.end, backward.reverse, backward.start) == (1, 0.0, 10.0, True,
                                                                                              (1, 10.0))
    # Video 2 joins video 1, in the part of it that holds the moment.
    forward = steps.send(2)
    assert (forward.video, forward.begin, forward.start) == (2, 8.0, (1, 25.0))

    # It does not connect there, so its other solid match is tried; too near the start to split off.
    other = steps.send(None)
    assert (other.video, other.begin, other.reverse, other.start) == (2, 0.5, False, (0, 20.0))
    with pytest.raises(StopIteration) as done:
        steps.send(4)
    assert done.value.value == {0, 1, 2}


def test_all_videos_are_matched_reviewed_and_then_built(app, tmp_path):
    model, session = app.model, app.session
    names = ["hall", "bedroom", "study"]
    videos = [{"path": f"/videos/{name}.mp4", "duration": 30.0, "times": [i / 2 for i in range(60)],
               "thumbnails": [f"/missing/{name}{i}.jpg" for i in range(60)]} for name in names]
    app.lf.slam.discover_video_files = lambda _folder: [video["path"] for video in videos]
    app.lf.slam.VideoMatcher = lambda: SimpleNamespace(
        run=lambda paths, _work: {"videos": videos, "matches": [(0, 12.0, 1, 10.0, 200, 5)]},
        cancel=lambda: None, progress=lambda: (0.5, "Reading"))
    panel = import_module("lfs_plugins.capture_home_panel")
    panel.MODEL = model
    view = panel.CaptureHomePanel()

    model.auto = True
    model.add_folder(str(tmp_path))
    model.find_matches()
    model.match_future.result()
    model.poll()
    assert model.stage == "review" and model.root == 0 and model.can_build()
    bedroom, study = view._cards()
    assert bedroom["detail"] == "200 matching points" and study["cls"] == "ch-card ch-card--out"

    model.step(1, "child", 1)  # the user nudges one end by a frame
    assert (model.joins[1].child_time, model.joins[1].manual) == (10.5, True)
    model.other_video(2)
    assert model.joins[2].parent == 1 and model.joins[2].included
    model.toggle_included(2)

    model.build()
    assert session.started[0] == "/videos/hall.mp4" and session.started[1]["house"]
    session.ask("/videos/hall.mp4")
    model.poll()
    assert session.added[-1] == ("/videos/bedroom.mp4", 0, 12.0)
    assert session.part == {"begin": 10.5, "end": None, "reverse": False}
    model.poll()
    assert len(session.added) == 1  # asked once per invitation
    session.ask("/videos/bedroom.mp4")
    model.poll()
    assert session.added[-1] == ("/videos/bedroom.mp4", 1, 10.5)
    assert session.part == {"begin": 0.0, "end": 10.5, "reverse": True}
    session.ask("/videos/bedroom.mp4")
    model.poll()
    assert session.added[-1] == "finish"
    assert view._videos()[2]["name"] == "3. bedroom.mp4 (backwards from 0:10.5)"
    # Starting partway in is no loss here, the backward part covers the rest; a late match is.
    session.videos[1]["join"] = (0, 12.0, 10.6)
    session.videos[2]["join"] = (1, 10.5, 6.0)
    session.publish("tracking")
    model.poll()
    forward, backward = view._videos()[1:]
    assert forward["join"] == "Continues video 1 at 0:12.0."
    assert backward["join"].endswith("0:06.0 to 0:10.5 of this video is not used.")
    session.publish("finished")
    model.poll()
    assert model.missing() == ["study.mp4"]
    model.reset()
    assert model.stage == "collect" and len(model.sources) == 3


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
