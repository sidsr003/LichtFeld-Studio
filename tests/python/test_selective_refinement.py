"""Tests for refining regions of a dataset from spare video frames."""

import json
import re
import struct
import sys
import zlib
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).parent.parent.parent
RESOURCES = ROOT / "src" / "visualizer" / "gui"
STRINGS = json.loads((RESOURCES / "resources" / "locales" / "en.json").read_text(encoding="utf-8"))
CAMERA = (4, 640, 480, (500.0, 500.0, 320.0, 240.0, -0.05, 0.01, 0.001, -0.001))
# A wall at z = 3, a floor at y = 1.2 (y points down) and a side wall at x = 2.5.
PLANES = ((2, 3.0), (1, 1.2), (0, 2.5))
BOX = {"number": 1, "min": [-0.5, -0.5, -0.4], "max": [0.5, 0.5, 0.4],
       "transform": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 3], [0, 0, 0, 1]]}
GREY = (100, 120, 140)
DTYPE = np.dtype([("x", "f4"), ("y", "f4"), ("z", "f4"), ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
                  ("red", "u1"), ("green", "u1"), ("blue", "u1")])


@pytest.fixture
def app(monkeypatch):
    """The Selective Refinement modules against a stand-in application."""
    state = SimpleNamespace(boxes=[], selected=[], dataset="", folder=None, loaded=[], warnings=[])
    lf = ModuleType("lichtfeld")
    scene = SimpleNamespace(
        get_nodes=lambda _type: list(state.boxes),
        get_node=lambda name: next((node for node in state.nodes if node.name == name), None))
    lf.get_scene = lambda: scene
    lf.get_selected_node_names = lambda: list(state.selected)
    lf.dataset_params = lambda: SimpleNamespace(has_params=lambda: bool(state.dataset), data_path=state.dataset)
    lf.scene = SimpleNamespace(NodeType=SimpleNamespace(CROPBOX="cropbox"))
    lf.load_file = lambda path, **options: state.loaded.append((path, options))
    lf.ui = SimpleNamespace(
        PanelSpace=SimpleNamespace(MAIN_PANEL_TAB="tab"), PanelHeightMode=SimpleNamespace(FILL="fill"),
        tr=STRINGS.__getitem__, request_redraw=lambda: None,
        open_folder_dialog=lambda _title, _start: state.folder)
    lf.log = SimpleNamespace(info=lambda _message: None, warn=state.warnings.append,
                             error=lambda _message: None)

    monkeypatch.setitem(sys.modules, "lichtfeld", lf)
    monkeypatch.syspath_prepend(str(ROOT / "src" / "python"))
    for name in list(sys.modules):
        if name == "lfs_plugins" or name.startswith("lfs_plugins."):
            monkeypatch.delitem(sys.modules, name)
    for attribute, module in (("panel", "panel"), ("rebuild", "rebuild"), ("refine", "refine"),
                              ("colmap", "colmap"), ("spares", "spares")):
        setattr(state, attribute, import_module(f"lfs_plugins.selective_refinement_{module}"))
    state.nodes = [SimpleNamespace(id=1, parent_id=0, name="Model")]
    return state


def _box_node(app, number, parent_id=1, box=BOX, **extra):
    values = {"min": tuple(box["min"]), "max": tuple(box["max"]), "inverse": False, **extra}
    node = SimpleNamespace(id=number, parent_id=parent_id, name=f"Crop {number}",
                           local_transform=box["transform"], cropbox=lambda: values)
    app.nodes.append(node)
    app.boxes.append(node)
    return node


def _look_at(centre, target):
    """World-to-camera rotation and translation; the camera's y axis points down."""
    forward = np.subtract(target, centre).astype("f8")
    forward /= np.linalg.norm(forward)
    right = np.cross((0.0, 1.0, 0.0), forward)
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(forward, right), forward])
    return rotation, -rotation @ centre


def _quaternion(rotation):
    w = np.sqrt(max(0, 1 + np.trace(rotation))) / 2
    if w > 1e-3:
        x, y, z = (rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0],
                   rotation[1, 0] - rotation[0, 1])
        return (w, x / (4 * w), y / (4 * w), z / (4 * w))
    values, vectors = np.linalg.eigh(rotation + rotation.T)
    return (0.0, *vectors[:, -1])


def _wall_points():
    def grid(a, b):
        return np.stack(np.meshgrid(a, b), axis=-1).reshape(-1, 2)

    wall = grid(np.arange(-2.5, 2.5, 0.03), np.arange(-2.0, 1.2, 0.03))
    floor = grid(np.arange(-2.5, 2.5, 0.05), np.arange(0.5, 3.0, 0.05))
    side = grid(np.arange(-2.0, 1.2, 0.05), np.arange(0.5, 3.0, 0.05))
    wall = wall[np.linalg.norm(wall, axis=1) > 0.35]  # The hole.
    junk = np.random.default_rng(1).uniform((-0.3, -0.3, 2.7), (0.3, 0.3, 2.9), (150, 3))
    positions = np.concatenate([
        np.column_stack([wall, np.full(len(wall), 3.0)]),
        np.column_stack([floor[:, 0], np.full(len(floor), 1.2), floor[:, 1]]),
        np.column_stack([np.full(len(side), 2.5), side[:, 0], side[:, 1]]),
        junk])
    points = np.zeros(len(positions), DTYPE)
    points["x"], points["y"], points["z"] = positions.T
    points["nz"] = -1
    points["red"], points["green"], points["blue"] = GREY
    for name, value in zip(("red", "green", "blue"), (255, 0, 0)):
        points[name][-len(junk):] = value
    return points


ORIGINAL = {f"frame_{number:03}.jpg": _look_at(np.array([x, 0.0, 0.0]), (0, 0.2, 3))
            for number, x in enumerate((-1.0, 0.0, 1.0))}
SPARE = {f"frame_{number + 100:03}.jpg": _look_at(np.array([x, y, z]), (0, 0.2, 3))
         for number, (x, y, z) in enumerate(
             (x, y, z) for x in (-1.2, -0.4, 0.4, 1.2) for y in (-0.5, 0.3) for z in (0.3, 1.2))}
AWAY = {"frame_900.jpg": _look_at(np.array([0.0, 0.0, 0.0]), (0, 0, -3))}


def _write_model(app, folder, poses, points, first_id=1):
    sparse = folder / "sparse" / "0"
    sparse.mkdir(parents=True)
    (folder / "images").mkdir()
    images = {}
    for number, (name, (rotation, translation)) in enumerate(poses.items()):
        images[name] = {"id": first_id + number, "camera_id": 1, "q": _quaternion(rotation),
                        "t": tuple(translation)}
        (folder / "images" / name).write_bytes(name.encode())
    app.colmap.write_cameras(sparse, {1: CAMERA})
    app.colmap.write_images(sparse, images)
    app.colmap.write_points(sparse, points)


@pytest.fixture
def dataset(app, tmp_path):
    folder = tmp_path / "room"
    _write_model(app, folder, ORIGINAL, _wall_points())
    # The spare export numbers its images differently and includes the dataset's own frames.
    _write_model(app, folder / "refinement_frames", {**ORIGINAL, **SPARE, **AWAY}, _wall_points()[:10], 50)
    (folder / "refinement_frames" / "masks").mkdir()
    for name in SPARE:
        (folder / "refinement_frames" / "masks" / f"{name}.png").write_bytes(b"mask")
    return folder


def _true_depth(app, images):
    """What the depth model would give: true depth, normalised per image as preprocess writes it."""
    poses = {**ORIGINAL, **SPARE, **AWAY}
    width, height = CAMERA[1], CAMERA[2]
    pixels = np.stack(np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5), axis=-1).reshape(-1, 2)
    rays = np.column_stack([app.refine._undistort(CAMERA, pixels), np.ones(len(pixels))])
    depths = {}
    for name in images:
        rotation, translation = poses[name]
        centre, directions = -rotation.T @ translation, rays @ rotation
        nearest = np.full(len(rays), np.inf)
        for axis, value in PLANES:
            with np.errstate(divide="ignore"):
                distance = (value - centre[axis]) / directions[:, axis]
            nearest = np.where((distance > 0) & (distance < nearest), distance, nearest)
        seen = np.isfinite(nearest) & (nearest < 20)
        low, high = nearest[seen].min(), nearest[seen].max()
        relative = np.where(seen, 0.02 + 0.98 * (np.where(seen, nearest, low) - low) / (high - low), 0)
        depths[name] = relative.reshape(height, width)
    return depths


def _xyz(points):
    return np.column_stack([points["x"], points["y"], points["z"]]).astype("f8")


def _in_box(points):
    return np.all(np.abs(_xyz(points) - (0, 0, 3)) <= (0.5, 0.5, 0.4), axis=1)


def test_only_the_region_changes_and_frames_that_see_it_are_added(app, dataset):
    original = {path: path.read_bytes() for path in dataset.rglob("*") if path.is_file()}

    output, reports = app.refine.refine(dataset, [BOX], lambda images: _true_depth(app, images))

    assert output == dataset.parent / "room_refined"
    assert {path: path.read_bytes() for path in dataset.rglob("*") if path.is_file()} == original
    assert reports[0]["status"] == "rebuilt"
    images = app.colmap.read_images(output / "sparse" / "0")
    added = set(images) - set(ORIGINAL)
    assert added and added <= set(SPARE)  # Never the frames looking away.
    assert reports[0]["frames"] == len(added)
    assert {images[name]["camera_id"] for name in images} == {1}  # Same lens, same camera.
    assert len({image["id"] for image in images.values()}) == len(images)
    for name in added:
        assert (output / "images" / name).read_bytes() == name.encode()
        assert (output / "masks" / f"{name}.png").is_file()

    before, after = _wall_points(), app.colmap.read_points(output / "sparse" / "0")
    np.testing.assert_array_equal(after[~_in_box(after)], before[~_in_box(before)])
    new = after[_in_box(after)]
    assert len(new) == reports[0]["added"]
    assert np.abs(new["z"] - 3).max() < 0.03
    assert np.count_nonzero(np.linalg.norm(_xyz(new)[:, :2], axis=1) < 0.2) > 20  # Hole filled.
    assert new["nz"].max() < -0.9
    assert np.abs(new["red"].astype(int) - GREY[0]).max() < 10  # The red junk is gone.


def test_spare_frames_between_the_datasets_own_on_one_walk_are_added(app, tmp_path):
    # Spare frames come from the same video, so they lie a few degrees from the dataset's frames.
    def walk(step):
        return {f"frame_{round((x + 2) * 1000):06}.jpg": _look_at(np.array([x, 0.0, 0.5]), (x * 0.6, 0.2, 3))
                for x in np.arange(-1.5, 1.5001, step)}

    original, spare = walk(0.2), walk(0.05)
    _write_model(app, tmp_path / "room", original, _wall_points())
    _write_model(app, tmp_path / "room" / "refinement_frames", spare, _wall_points()[:10], 500)

    with pytest.raises(app.refine.NothingRefined):
        app.refine.refine(tmp_path / "room", [{**BOX, "transform": [[1, 0, 0, 0], [0, 1, 0, -40],
                                                                    [0, 0, 1, 0], [0, 0, 0, 1]]}],
                          lambda _images: {})
    _, reports = app.refine.refine(tmp_path / "room", [BOX], lambda images: {
        name: np.zeros((480, 640)) for name in images})

    assert reports[0]["frames"] > 5
    assert reports[0]["seen_dataset"] and reports[0]["seen_spare"]


def test_old_points_are_kept_when_depth_cannot_be_lined_up(app, dataset):
    rng = np.random.default_rng(0)
    output, reports = app.refine.refine(
        dataset, [BOX], lambda images: {name: rng.uniform(0.02, 1, (480, 640)) for name in images})

    assert reports[0]["status"] == "frames_only"
    np.testing.assert_array_equal(app.colmap.read_points(output / "sparse" / "0"), _wall_points())


def test_nothing_is_written_without_usable_spare_frames(app, dataset):
    far = {**BOX, "transform": [[1, 0, 0, 0], [0, 1, 0, -40], [0, 0, 1, 0], [0, 0, 0, 1]]}
    with pytest.raises(app.refine.NothingRefined) as nothing:
        app.refine.refine(dataset, [far], lambda _images: pytest.fail("depth is not needed"))
    assert nothing.value.reports[0]["status"] == "unseen"

    spares = dataset / "refinement_frames" / "sparse" / "0"
    images = app.colmap.read_images(spares)
    images["frame_001.jpg"]["t"] = (9.0, 0.0, 0.0)
    app.colmap.write_images(spares, images)
    with pytest.raises(app.refine.SpareFramesMismatch):
        app.refine.refine(dataset, [BOX], lambda _images: {})
    assert [path.name for path in dataset.parent.iterdir()] == ["room"]


def test_rolling_shutter_entries_follow_the_added_frames(app, dataset):
    def sidecar(names, first_id):
        return {"version": 1, "cameras": [{"camera_id": 1}],
                "views": [{"name": name, "image_id": first_id + number, "camera_id": 1}
                          for number, name in enumerate(names)]}

    (dataset / "sparse/0/rolling-shutter.json").write_text(json.dumps(sidecar(ORIGINAL, 1)))
    (dataset / "refinement_frames/sparse/0/rolling-shutter.json").write_text(
        json.dumps(sidecar({**ORIGINAL, **SPARE, **AWAY}, 50)))

    output, _ = app.refine.refine(dataset, [BOX], lambda images: _true_depth(app, images))

    merged = json.loads((output / "sparse/0/rolling-shutter.json").read_text())
    images = app.colmap.read_images(output / "sparse" / "0")
    assert {view["name"]: view["image_id"] for view in merged["views"]} == {
        name: image["id"] for name, image in images.items()}


@pytest.mark.parametrize("model, params", [
    (0, (500, 320, 240)), (2, (500, 320, 240, -0.08)), (3, (500, 320, 240, -0.08, 0.01)),
    (4, CAMERA[3]), (5, (400, 400, 320, 240, 0.02, -0.005, 0.001, 0)),
    (6, (500, 500, 320, 240, -0.05, 0.01, 0.001, -0.001, 0.002, 0.001, 0, 0)),
])
def test_rays_project_back_to_their_pixels(app, model, params):
    camera = (model, 640, 480, params)
    pixels = np.random.default_rng(0).uniform((0, 0), (640, 480), (200, 2))
    rays = app.refine._undistort(camera, pixels)
    view = app.refine.View("a", None, camera, {"q": (1, 0, 0, 0), "t": (0, 0, 0)})
    projected, _, inside = view.project(np.column_stack([rays, np.ones(len(rays))]) * 2.0)
    assert inside.all()
    np.testing.assert_allclose(projected, pixels, atol=0.01)


@pytest.mark.parametrize("filtering", range(5))
def test_depth_pngs_are_read_with_any_row_filter(app, tmp_path, filtering):
    values = np.random.default_rng(filtering).integers(0, 65536, (5, 7)).astype(">u2")
    raw = values.view("u1").reshape(5, 14).astype(int)
    rows = []
    for y in range(5):
        left = np.concatenate([[0, 0], raw[y, :-2]])
        up = raw[y - 1] if y else np.zeros(14, int)
        corner = np.concatenate([[0, 0], up[:-2]])
        base = left + up - corner
        candidates = np.stack([left, up, corner])
        paeth = candidates[np.argmin(np.abs(base - candidates), axis=0), np.arange(14)]
        guess = [0, left, up, (left + up) // 2, paeth][filtering]
        rows.append(bytes([filtering]) + ((raw[y] - guess) % 256).astype("u1").tobytes())

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    path = tmp_path / "depth.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 7, 5, 16, 0, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(b"".join(rows))) + chunk(b"IEND", b""))

    np.testing.assert_allclose(app.colmap.read_depth_png(path), values.astype(float) / 65535, rtol=1e-6)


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
    assert [region["max"][0] for region in rebuilder.regions] == [0.5, 2.0]

    app.boxes[:] = [_box_node(app, 4, inverse=True)]
    app.selected = []
    rebuilder.add_region()
    assert rebuilder.message[0] == "selective_refinement.inverted_box"


class _Model:
    """Records what a panel binds, standing in for the RmlUi data model."""

    def __init__(self):
        self.funcs, self.events, self.lists, self.setters = {}, {}, {}, {}

    def bind(self, name, getter, setter):
        self.funcs[name], self.setters[name] = getter, setter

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


def _bound_panel(app):
    model = _Model()
    panel = app.panel.SelectiveRefinementPanel()
    panel.on_bind_model(SimpleNamespace(create_data_model=lambda _name: model))
    return panel, model


def test_the_tab_takes_regions_through_two_rounds_of_refinement(app, dataset, monkeypatch):
    monkeypatch.setitem(sys.modules, "lichtfeld_sessions",
                        SimpleNamespace(ensure_numpy=lambda _lf: None))
    monkeypatch.setattr(app.rebuild, "estimate_depth", lambda images: _true_depth(app, images))
    monkeypatch.setattr(app.refine, "MAX_NEW_FRAMES", 3)
    shown = []
    monkeypatch.setitem(sys.modules, "lfs_plugins.image_preview_panel", SimpleNamespace(
        open_image_preview=lambda paths, masks, start: shown.append(paths)))
    app.dataset = str(dataset)
    _box_node(app, 2)
    panel, model = _bound_panel(app)
    rebuilder = app.rebuild.REBUILDER
    assert not model.funcs["can_refine"]()

    model.press("add_region")
    panel.on_update(None)
    assert model.lists["regions"] == [{"id": "1", "label": "Region 1: 1.00 × 1.00 × 0.80"}]
    assert model.funcs["spare_status"]() == "Spare video frames found."
    read_name, write_name = model.funcs["output_name"], model.setters["output_name"]
    assert read_name() == "room_refined"

    def refine():
        model.press("refine")
        rebuilder.wait(60)
        panel.on_update(None)
        return model.funcs["refine_status"]()

    write_name("../elsewhere")
    assert refine() == "Enter a folder name without slashes."
    write_name("room")
    assert refine() == "A folder with that name already exists. Choose another name."

    write_name("  first pass ")
    assert refine().startswith("New dataset saved: ")
    first = dataset.parent / "first pass"
    assert model.lists["reports"][0]["text"].startswith("Region 1: frames added: 3.")
    record = json.loads((first / "refinement.json").read_text())

    model.press("view_frames")
    assert shown[-1][:3] == [str(first / "images" / name) for name in record["added_images"]]
    assert len(shown[-1]) == 3 + len(record["reference_images"]) > 3
    assert all(Path(path).is_file() for path in shown[-1])

    before = {path: path.read_bytes() for path in first.rglob("*") if path.is_file()}
    model.press("use_output")
    assert model.funcs["dataset"]() == str(first)
    assert read_name() == "first pass_refined"
    assert model.funcs["has_frames"]() and not model.funcs["can_use_output"]()

    assert refine().startswith("New dataset saved: ")
    second = dataset.parent / "first pass_refined"
    again = json.loads((second / "refinement.json").read_text())
    assert again["source"] == str(first)
    assert again["added_images"] and not set(again["added_images"]) & set(record["added_images"])
    assert set(record["added_images"]) <= set(app.colmap.read_images(second / "sparse" / "0"))
    # A later round must not change the one it started from.
    assert {path: path.read_bytes() for path in first.rglob("*") if path.is_file()} == before

    model.press("load_output")
    assert app.loaded == [(str(second), {"is_dataset": True})]
    assert rebuilder.dataset == str(second)

    model.press("remove_region", "1")
    panel.on_update(None)
    assert model.lists["regions"] == []


def test_suggested_names_count_up_instead_of_piling_up(app, tmp_path):
    (tmp_path / "room_refined").mkdir()
    suggested = app.rebuild.suggested_name
    assert suggested(tmp_path / "room") == "room_refined_2"
    assert suggested(tmp_path / "room_refined") == "room_refined_2"
    assert suggested("") == ""


def test_everything_the_layout_refers_to_is_bound(app):
    _, model = _bound_panel(app)
    layout = (RESOURCES / "rmlui" / "resources" / "selective_refinement.rml").read_text(encoding="utf-8")

    values = re.findall(r'data-(?:if|attrif-disabled|value)="!?(\w+)"', layout)
    values += re.findall(r"\{\{(\w+)\}\}", layout)
    assert set(values) <= set(model.funcs)
    assert set(re.findall(r'data-event-click="(\w+)', layout)) == set(model.events)
    assert set(re.findall(r'data-for="\w+ : (\w+)"', layout)) == set(model.lists)
    assert set(re.findall(r"@tr:([\w.]+)", layout)) <= set(STRINGS)


def test_spare_frames_appear_complete_or_not_at_all(app, tmp_path):
    calls = []

    def export(path, max_points, selection, **options):
        calls.append((selection, options))
        (Path(path) / "images").mkdir(parents=True)

    app.spares.save_spare_frames(SimpleNamespace(export_colmap=export), tmp_path, undistort=True,
                                 output_transform=[1.0] * 16)
    assert [path.name for path in tmp_path.iterdir()] == ["refinement_frames"]
    selection, options = calls[0]
    assert selection["target_export_fps"] == 8.0 and not selection["spatial_select"]
    assert options == {"binary": True, "undistort": True, "output_transform": [1.0] * 16}

    def failing(path, *_args, **_options):
        export(path, *_args, **_options)
        raise RuntimeError("disk full")

    app.spares.save_spare_frames(SimpleNamespace(export_colmap=failing), tmp_path)
    assert list(tmp_path.iterdir()) == []
    assert "disk full" in app.warnings[-1]
