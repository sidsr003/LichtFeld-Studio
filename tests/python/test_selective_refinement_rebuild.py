"""Tests for rebuilding regions of the point cloud in the Selective Refinement tab."""

import json
import re
import struct
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).parent.parent.parent
RESOURCES = ROOT / "src" / "visualizer" / "gui"
STRINGS = json.loads((RESOURCES / "resources" / "locales" / "en.json").read_text(encoding="utf-8"))
IDENTITY = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
DTYPE = np.dtype([("x", "f4"), ("y", "f4"), ("z", "f4"), ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
                  ("red", "u1"), ("green", "u1"), ("blue", "u1")])
# Around the middle of the wall: 2 x 2 units, 0.6 deep.
BOX = {"number": 1, "min": [-1.0, -1.0, -0.3], "max": [1.0, 1.0, 0.3], "transform": IDENTITY}


def _cloud(positions, colour, normal=(0, 0, -1)):
    points = np.zeros(len(positions), DTYPE)
    points["x"], points["y"], points["z"] = np.asarray(positions).T
    points["nx"], points["ny"], points["nz"] = normal
    points["red"], points["green"], points["blue"] = colour
    return points


def _wall_with_defects():
    """A noisy wall at z = 0 with a hole in the middle and some floating junk in front of it."""
    rng = np.random.default_rng(1)
    wall = np.column_stack([rng.uniform(-2, 2, (6000, 2)), rng.normal(0, 0.003, 6000)])
    wall = wall[np.linalg.norm(wall[:, :2], axis=1) > 0.4]
    junk = rng.uniform((-0.5, -0.5, -0.25), (0.5, 0.5, -0.1), (200, 3))
    return np.concatenate([_cloud(wall, (200, 100, 50)), _cloud(junk, (0, 255, 0))])


def _xyz(points):
    return np.column_stack([points["x"], points["y"], points["z"]]).astype("f8")


def _in_box(points):
    return np.all(np.abs(_xyz(points)) <= (1.0, 1.0, 0.3), axis=1)


@pytest.fixture
def app(monkeypatch):
    """The panel and its modules against a stand-in application."""
    state = SimpleNamespace(boxes=[], selected=[], dataset="", folder=None, clipboard=None)
    lf = ModuleType("lichtfeld")
    scene = SimpleNamespace(
        get_nodes=lambda _type: list(state.boxes),
        get_node=lambda name: next((node for node in state.nodes if node.name == name), None))
    lf.get_scene = lambda: scene
    lf.has_scene = lambda: True
    lf.get_selected_node_names = lambda: list(state.selected)
    lf.dataset_params = lambda: SimpleNamespace(has_params=lambda: bool(state.dataset), data_path=state.dataset)
    lf.scene = SimpleNamespace(NodeType=SimpleNamespace(CROPBOX="cropbox"))
    lf.ui = SimpleNamespace(
        PanelSpace=SimpleNamespace(MAIN_PANEL_TAB="tab"), PanelHeightMode=SimpleNamespace(FILL="fill"),
        tr=STRINGS.__getitem__, request_redraw=lambda: None, schedule_on_ui_thread=lambda _call: None,
        open_folder_dialog=lambda _title, _start: state.folder,
        set_clipboard_text=lambda text: setattr(state, "clipboard", text))
    lf.log = SimpleNamespace(info=lambda _message: None, warn=lambda _message: None,
                             error=lambda _message: None)

    monkeypatch.setitem(sys.modules, "lichtfeld", lf)
    monkeypatch.syspath_prepend(str(ROOT / "src" / "python"))
    for name in list(sys.modules):
        if name == "lfs_plugins" or name.startswith("lfs_plugins."):
            monkeypatch.delitem(sys.modules, name)
    state.panel = import_module("lfs_plugins.selective_refinement_panel")
    state.rebuild = import_module("lfs_plugins.selective_refinement_rebuild")
    state.cloud = import_module("lfs_plugins.selective_refinement_cloud")
    state.nodes = [SimpleNamespace(id=1, parent_id=0, name="Model")]
    return state


def _box_node(app, number, parent_id=1, box=BOX, **extra):
    values = {"min": tuple(box["min"]), "max": tuple(box["max"]), "inverse": False, **extra}
    node = SimpleNamespace(id=number, parent_id=parent_id, name=f"Crop {number}",
                           local_transform=box["transform"], cropbox=lambda: values)
    app.nodes.append(node)
    app.boxes.append(node)
    return node


def test_a_holed_wall_is_replaced_by_a_filled_flat_surface(app):
    points = _wall_with_defects()
    result, report = app.cloud.rebuild_region(points, BOX)

    assert report["status"] == "rebuilt"
    assert report["removed"] == np.count_nonzero(_in_box(points))
    np.testing.assert_array_equal(result[:-report["added"]], points[~_in_box(points)])
    new = result[-report["added"]:]
    assert np.abs(new["z"]).max() < 0.01
    assert np.abs(np.column_stack([new["x"], new["y"]])).max() <= 1.001
    assert np.count_nonzero(np.linalg.norm(np.column_stack([new["x"], new["y"]]), axis=1) < 0.2) > 10
    # Coloured like the wall, not like the junk that was removed, and facing the same way.
    assert set(zip(new["red"].tolist(), new["green"].tolist(), new["blue"].tolist())) == {(200, 100, 50)}
    assert new["nz"].max() < -0.99


def test_a_rotated_and_moved_box_selects_in_its_own_frame(app):
    c, s = np.cos(0.5), np.sin(0.5)
    transform = np.array([[c, 0, s, 3.0], [0, 1, 0, -1.0], [-s, 0, c, 2.0], [0, 0, 0, 1]])
    points = _wall_with_defects()
    moved = _xyz(points) @ transform[:3, :3].T + transform[:3, 3]
    points["x"], points["y"], points["z"] = moved.T

    result, report = app.cloud.rebuild_region(points, {**BOX, "transform": transform.tolist()})

    assert report["status"] == "rebuilt"
    local = (_xyz(result[-report["added"]:]) - transform[:3, 3]) @ transform[:3, :3]
    assert np.abs(local[:, 2]).max() < 0.01
    assert np.abs(local[:, :2]).max() <= 1.001


@pytest.mark.parametrize("positions, status", [
    (np.random.default_rng(2).uniform(-1, 1, (3000, 3)) * (1, 1, 0.3), "not_flat"),
    (np.full((500, 3), 40.0), "empty"),
])
def test_unsuitable_boxes_leave_the_points_alone(app, positions, status):
    points = _cloud(positions, (1, 2, 3))
    result, report = app.cloud.rebuild_region(points, BOX)
    assert report["status"] == status
    np.testing.assert_array_equal(result, points)


def test_rebuild_writes_a_new_cloud_and_keeps_the_dataset(app, tmp_path):
    sparse = tmp_path / "sparse" / "0"
    sparse.mkdir(parents=True)
    source = sparse / "points3D.ply"
    app.cloud.write_ply(source, _wall_with_defects())
    (sparse / "points3D.bin").write_bytes(b"the PLY is preferred, as in LichtFeld")
    original = source.read_bytes()

    output, reports = app.cloud.rebuild(tmp_path, [BOX])

    assert output.parent == tmp_path / "selective_refinement"
    assert source.read_bytes() == original
    written = app.cloud.read_points(output)
    assert written.dtype.names == DTYPE.names
    assert len(written) == len(_wall_with_defects()) - reports[0]["removed"] + reports[0]["added"]
    assert json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))["source"] == str(source)


def test_colmap_and_ascii_clouds_are_read(app, tmp_path):
    record = struct.pack("<Q3d3BdQ", 7, 1.0, 2.0, 3.0, 10, 20, 30, 0.5, 2) + struct.pack("<4i", 1, 2, 3, 4)
    (tmp_path / "points3D.bin").write_bytes(struct.pack("<Q", 2) + record + record)
    (tmp_path / "points3D.txt").write_text("# comment\n7 1 2 3 10 20 30 0.5 1 2\n", encoding="utf-8")
    (tmp_path / "ascii.ply").write_text(
        "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n1 2 3 10 20 30\n",
        encoding="ascii")

    for name, count in (("points3D.bin", 2), ("points3D.txt", 1), ("ascii.ply", 1)):
        points = app.cloud.read_points(tmp_path / name)
        assert points.tolist() == [(1.0, 2.0, 3.0, 10, 20, 30)] * count


def test_the_crop_box_of_the_selection_is_the_one_added(app):
    rebuilder = app.rebuild.REBUILDER
    rebuilder.add_region()
    assert rebuilder.message[0] == "selective_refinement.no_box"

    _box_node(app, 2)
    _box_node(app, 3, parent_id=9, box={**BOX, "max": [2.0, 1.0, 0.3]})
    rebuilder.add_region()
    assert rebuilder.message[0] == "selective_refinement.many_boxes"

    app.selected = ["Model"]
    rebuilder.add_region()
    rebuilder.add_region()
    assert rebuilder.message[0] == "selective_refinement.duplicate_box"
    app.selected = ["Crop 3"]
    rebuilder.add_region()
    assert [region["max"][0] for region in rebuilder.regions] == [1.0, 2.0]

    app.boxes[:] = [_box_node(app, 4, inverse=True)]
    app.selected = []
    rebuilder.add_region()
    assert rebuilder.message[0] == "selective_refinement.inverted_box"


class _Model:
    """Records what a panel binds, standing in for the RmlUi data model."""

    def __init__(self):
        self.funcs, self.events, self.lists = {}, {}, {}

    def bind_func(self, name, func):
        self.funcs[name] = func

    def bind_event(self, name, func):
        self.events[name] = func

    def bind_record_list(self, name):
        self.lists[name] = []

    def update_record_list(self, name, records):
        self.lists[name] = records

    def dirty_all(self):
        pass

    def get_handle(self):
        return self

    def press(self, name, *args):
        self.events[name](None, None, list(args))


def test_the_tab_takes_a_region_through_to_a_retrain_command(app, tmp_path):
    app.cloud.write_ply(tmp_path / "points3D.ply", _wall_with_defects())
    app.dataset = str(tmp_path)
    _box_node(app, 2)
    model = _Model()
    panel = app.panel.SelectiveRefinementPanel()
    panel.on_bind_model(SimpleNamespace(create_data_model=lambda _name: model))
    assert not model.funcs["can_rebuild"]()

    model.press("add_region")
    panel.on_update(None)
    assert model.lists["regions"] == [{"id": "1", "label": "Region 1: 2.00 × 2.00 × 0.60"}]
    assert model.funcs["dataset"]() == str(tmp_path)

    model.press("rebuild")
    app.rebuild.REBUILDER.wait(30)
    panel.on_update(None)
    assert model.funcs["rebuild_status"]().startswith("New point cloud saved: ")
    assert model.lists["reports"][0]["text"].startswith("Region 1: removed ")

    model.press("copy_command")
    assert f"--init {app.rebuild.REBUILDER.output}" in app.clipboard
    assert f"-d {tmp_path}" in app.clipboard
    assert model.funcs["rebuild_status"]() == "Retrain command copied."

    model.press("remove_region", "1")
    panel.on_update(None)
    assert model.lists["regions"] == []
    assert not model.funcs["can_rebuild"]()


def test_everything_the_layout_refers_to_is_bound(app):
    model = _Model()
    app.panel.SelectiveRefinementPanel().on_bind_model(SimpleNamespace(create_data_model=lambda _name: model))
    layout = (RESOURCES / "rmlui" / "resources" / "selective_refinement.rml").read_text(encoding="utf-8")

    values = re.findall(r'data-(?:if|attrif-disabled|class-status-error)="!?(\w+)"', layout)
    values += re.findall(r"\{\{(\w+)\}\}", layout)
    assert set(values) <= set(model.funcs)
    assert set(re.findall(r'data-event-click="(\w+)', layout)) == set(model.events)
    assert set(re.findall(r'data-for="\w+ : (\w+)"', layout)) == set(model.lists)
    assert set(re.findall(r"@tr:([\w.]+)", layout)) <= set(STRINGS)
