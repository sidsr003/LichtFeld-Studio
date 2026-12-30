# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Improves a dataset inside chosen boxes using frames of its source video that it left out.

1. Pick the spare frames that see each box from varied directions.
2. Estimate their depth, and line each depth map up with the points already around the box.
3. Write a new dataset: the old images plus those frames, and new points inside the boxes only.

The spare frames come from ``<dataset>/refinement_frames``, a COLMAP model in the same
coordinates as the dataset. Needs only NumPy; depth estimation is passed in.
"""

import json
import shutil
import uuid
from pathlib import Path

import numpy as np

from . import selective_refinement_colmap as colmap

SPARE_FOLDER = "refinement_frames"
MAX_NEW_FRAMES = 30  # per region
MAX_OLD_FRAMES = 12  # per region, used for depth only
MIN_VISIBLE = 0.25
MIN_ANCHORS = 100
MIN_INLIERS = 0.5
NEAR = 0.05
MAX_PIXELS_PER_FRAME = 120_000
_SIDECARS = ("images", "masks", "camera_masks", "depth", "normals", SPARE_FOLDER)
_MODEL_FILES = {f"{name}{suffix}" for name in ("cameras", "images", "points3D")
                for suffix in (".bin", ".txt", ".ply")} | {"rolling-shutter.json", "refinement.json"}


class SpareFramesMissing(Exception):
    """The dataset has no spare video frames."""


class SpareFramesMismatch(Exception):
    """The spare frames are not in the dataset's coordinates."""


class NothingRefined(Exception):
    """No spare frame sees any region. ``reports`` lists the regions."""

    def __init__(self, reports):
        super().__init__("no spare frame sees any region")
        self.reports = reports


# Cameras

def _distort(camera, xy):
    model, _, _, p = camera
    x, y = xy[:, 0], xy[:, 1]
    r2 = x * x + y * y
    if model in (0, 1):
        return xy
    if model in (2, 3):
        k = p[3:]
        radial = 1 + k[0] * r2 + (k[1] * r2 * r2 if model == 3 else 0)
        return xy * radial[:, None]
    if model == 5:
        r = np.sqrt(r2)
        theta = np.arctan(r)
        t2 = theta * theta
        distorted = theta * (1 + p[4] * t2 + p[5] * t2 ** 2 + p[6] * t2 ** 3 + p[7] * t2 ** 4)
        return xy * np.divide(distorted, r, out=np.ones_like(r), where=r > 1e-9)[:, None]
    k1, k2, p1, p2 = p[4:8]
    k3, k4, k5, k6 = p[8:12] if model == 6 else (0, 0, 0, 0)
    radial = (1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3) / (1 + k4 * r2 + k5 * r2 ** 2 + k6 * r2 ** 3)
    return np.stack([x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
                     y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y], axis=1)


def _focal_centre(camera):
    model, _, _, p = camera
    if model in (0, 2, 3):
        return np.array([p[0], p[0]]), np.array(p[1:3])
    return np.array(p[:2]), np.array(p[2:4])


def _undistort(camera, pixels):
    """Normalised ray coordinates (x/z, y/z) of pixel positions."""
    focal, centre = _focal_centre(camera)
    target = (pixels - centre) / focal
    if camera[0] == 5:
        radius = np.linalg.norm(target, axis=1)
        theta = radius.copy()
        for _ in range(10):
            t2 = theta * theta
            p = camera[3]
            theta = radius / (1 + p[4] * t2 + p[5] * t2 ** 2 + p[6] * t2 ** 3 + p[7] * t2 ** 4)
        scale = np.divide(np.tan(np.minimum(theta, 1.5)), radius, out=np.ones_like(radius), where=radius > 1e-9)
        return target * scale[:, None]
    xy = target.copy()
    for _ in range(10):
        xy += target - _distort(camera, xy)
    return xy


class View:
    """One posed image."""

    def __init__(self, name, path, camera, image):
        self.name, self.path, self.camera, self.image = name, path, camera, image
        self.rotation = colmap.quaternion_to_matrix(image["q"])
        self.translation = np.array(image["t"], "f8")
        self.centre = -self.rotation.T @ self.translation
        _, width, height, _ = camera
        corners = np.array([[0, 0], [width, 0], [0, height], [width, height]], "f8")
        # Distortion polynomials fold far outside the image; don't project rays out there.
        self.max_radius = 1.1 * np.linalg.norm(_undistort(camera, corners), axis=1).max()

    def project(self, points):
        """Pixel positions, depths, and which points land inside the image."""
        local = points @ self.rotation.T + self.translation
        depth = local[:, 2]
        front = depth > NEAR
        xy = local[:, :2] / np.where(front, depth, 1)[:, None]
        front &= np.linalg.norm(xy, axis=1) <= self.max_radius
        focal, centre = _focal_centre(self.camera)
        pixels = _distort(self.camera, xy) * focal + centre
        _, width, height, _ = self.camera
        inside = front & np.all((pixels >= 0) & (pixels < (width, height)), axis=1)
        return pixels, depth, inside

    def nearest_per_cell(self, points, cell):
        """Indices and pixels of the closest point in each ``cell``-pixel square: a coarse z-buffer."""
        pixels, depth, inside = self.project(points)
        index = np.flatnonzero(inside)
        index = index[np.argsort(depth[index], kind="stable")]
        square = (pixels[index] // cell).astype("i8")
        _, first = np.unique(square[:, 1] * 1_000_000 + square[:, 0], return_index=True)
        index = index[first]
        return index, pixels[index], depth[index]


# Regions

def _box(region):
    transform = np.array(region["transform"], "f8")
    low, high = np.array(region["min"], "f8"), np.array(region["max"], "f8")
    return transform[:3, :3], transform[:3, 3], (low + high) / 2, np.abs(high - low) / 2


def _inside(positions, region, scale=1.0):
    axes, offset, centre, half = _box(region)
    return np.all(np.abs((positions - offset) @ np.linalg.inv(axes).T - centre) <= half * scale, axis=1)


def _box_samples(region, per_axis=6):
    axes, offset, centre, half = _box(region)
    steps = np.linspace(-1, 1, per_axis)
    grid = np.stack(np.meshgrid(steps, steps, steps), axis=-1).reshape(-1, 3)
    return (centre + grid * half) @ axes.T + offset


def _visibility(view, samples, occluders):
    """Share of the samples the view sees unobstructed, weighted by how large they appear."""
    pixels, depth, inside = view.project(samples)
    if inside.mean() < MIN_VISIBLE:
        return 0.0
    _, width, height, _ = view.camera
    cell = max(width, height) / 40
    _, blocker_pixels, blocker_depth = view.nearest_per_cell(occluders, cell)
    columns, rows = int(width // cell) + 1, int(height // cell) + 1
    nearest = np.full((rows, columns), np.inf)
    square = (blocker_pixels // cell).astype(int)
    nearest[square[:, 1], square[:, 0]] = blocker_depth
    square = (pixels[inside] // cell).astype(int)
    seen = depth[inside] <= nearest[square[:, 1], square[:, 0]] * 1.15 + 0.05
    visible = seen.sum() / len(samples)
    if visible < MIN_VISIBLE:
        return 0.0
    spread = np.ptp(pixels[inside], axis=0)
    size = min(1.0, float(np.prod(spread)) / (0.25 * width * height))
    return float(visible * (0.2 + 0.8 * size))


def _pick_varied(scored, centre, limit, existing=()):
    """Best views first, spread around ``centre`` and not repeating an ``existing`` view."""
    def from_centre(view):
        offset = view.centre - centre
        distance = max(float(np.linalg.norm(offset)), 1e-9)
        return offset / distance, distance

    def differ(first, second, degrees, range_change):
        return (np.dot(first[0], second[0]) < np.cos(np.radians(degrees))
                or abs(np.log(first[1] / second[1])) > range_change)

    chosen, seen_from = [], []
    present = [from_centre(view) for view in existing]
    for _, view in sorted(scored, key=lambda item: (-item[0], item[1].name)):
        spot = from_centre(view)
        # The video's other frames lie on the same path as the dataset's, so against those only a
        # near-duplicate is pointless. Among themselves, new picks are spread more widely.
        if (all(differ(spot, other, 5, 0.2) for other in seen_from)
                and all(differ(spot, other, 0.5, 0.01) for other in present)):
            chosen.append(view)
            seen_from.append(spot)
            if len(chosen) == limit:
                break
    return chosen


# Depth

def fit_depth(relative, metric, seed=0):
    """Robust fit of metric = a * relative + b. Returns (a, b), or None if they don't agree."""
    if len(relative) < MIN_ANCHORS:
        return None
    rng = np.random.default_rng(seed)
    first, second = rng.integers(0, len(relative), (2, 400))
    spread = relative[second] - relative[first]
    usable = np.abs(spread) > 0.02
    slopes = (metric[second] - metric[first])[usable] / spread[usable]
    check = rng.permutation(len(relative))[:1000]
    best, best_error = None, np.inf
    for slope in slopes[slopes > 0]:
        shift = np.median(metric[check] - slope * relative[check])
        error = np.median(np.abs(slope * relative[check] + shift - metric[check]) / metric[check])
        if error < best_error:
            best, best_error = (slope, shift), error
    if best is None:
        return None
    for _ in range(3):
        inliers = np.abs(best[0] * relative + best[1] - metric) < 0.05 * metric
        if inliers.sum() < MIN_ANCHORS:
            return None
        best = tuple(np.polyfit(relative[inliers], metric[inliers], 1))
    inliers = np.abs(best[0] * relative + best[1] - metric) < 0.05 * metric
    if best[0] <= 0 or inliers.mean() < MIN_INLIERS:
        return None

    # Where one surface fills the view, a single constant depth already fits most points. The depth
    # map must do clearly better than that, unless the view really is all at one depth.
    def error(predicted):
        return np.mean(np.minimum(np.abs(predicted - metric) / metric, 0.2))

    fitted = error(best[0] * relative + best[1])
    return best if fitted < 0.01 or fitted < 0.7 * error(np.median(metric)) else None


def _sample(image, pixels, camera):
    _, width, height, _ = camera
    rows = np.clip((pixels[:, 1] * image.shape[0] / height).astype(int), 0, image.shape[0] - 1)
    columns = np.clip((pixels[:, 0] * image.shape[1] / width).astype(int), 0, image.shape[1] - 1)
    return image[rows, columns]


def _colour_grid(view, pixels, colours, cell=16):
    """Image-space colours from projected points, spread into cells without any."""
    _, width, height, _ = view.camera
    shape = (int(height // cell) + 1, int(width // cell) + 1)
    total, count = np.zeros((*shape, 3)), np.zeros(shape)
    square = (pixels // cell).astype(int)
    np.add.at(total, (square[:, 1], square[:, 0]), colours)
    np.add.at(count, (square[:, 1], square[:, 0]), 1)
    filled = count > 0
    grid = np.full((*shape, 3), 128.0)
    grid[filled] = total[filled] / count[filled, None]
    while filled.any() and not filled.all():
        padded = np.pad(grid * filled[..., None], ((1, 1), (1, 1), (0, 0)))
        weight = np.pad(filled.astype(float), 1)
        sums = sum(np.roll(padded, shift, axis) for axis in (0, 1) for shift in (-1, 1))[1:-1, 1:-1]
        weights = sum(np.roll(weight, shift, axis) for axis in (0, 1) for shift in (-1, 1))[1:-1, 1:-1]
        grow = ~filled & (weights > 0)
        grid[grow] = sums[grow] / weights[grow, None]
        filled |= grow
    return grid, cell


def _points_from_view(view, depth, region, anchors, anchor_colours, spacing):
    """World points, normals and colours this view's depth puts inside the region."""
    index, pixels, metric = view.nearest_per_cell(anchors, 4)
    relative = _sample(depth, pixels, view.camera)
    valid = relative > 0
    index, pixels, metric, relative = index[valid], pixels[valid], metric[valid], relative[valid]

    corners, _, _ = view.project(_box_samples(region, 2))
    low, high = corners.min(axis=0), corners.max(axis=0)
    # The scale comes from the whole image, where depth varies enough to determine it.
    fit = fit_depth(relative, metric)
    if fit is None:
        return None
    # The offset comes from around the box, where the depth map should agree most closely.
    reach = high - low
    near = np.all((pixels >= low - reach) & (pixels <= high + reach), axis=1)
    if near.sum() >= MIN_ANCHORS:
        fit = (fit[0], np.median(metric[near] - fit[0] * relative[near]))

    _, width, height, _ = view.camera
    low, high = np.clip(low, 0, (width, height)), np.clip(high, 0, (width, height))
    focal, _ = _focal_centre(view.camera)
    step = max(1.0, spacing * focal[0] / max(np.median(metric), NEAR),
               np.sqrt(np.prod(np.maximum(high - low, 1)) / MAX_PIXELS_PER_FRAME))
    columns, rows = np.arange(low[0] + 0.5, high[0], step), np.arange(low[1] + 0.5, high[1], step)
    if len(columns) < 2 or len(rows) < 2:
        return None
    grid = np.stack(np.meshgrid(columns, rows), axis=-1)
    flat = grid.reshape(-1, 2)
    raw = _sample(depth, flat, view.camera).astype("f8")
    z = np.where(raw > 0, fit[0] * raw + fit[1], 0).reshape(grid.shape[:2])
    local = np.concatenate([_undistort(view.camera, flat), np.ones((len(flat), 1))], axis=1)
    local = (local * z.reshape(-1, 1)).reshape(*grid.shape[:2], 3)

    # Normals from neighbouring pixels; drop jumps in depth, where points would float in mid-air.
    across = np.gradient(local, axis=1)
    down = np.gradient(local, axis=0)
    normals = np.cross(down, across)
    length = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = np.divide(normals, length, out=np.zeros_like(normals), where=length > 0)
    normals[np.sum(normals * local, axis=-1) > 0] *= -1
    ray = local / np.maximum(np.linalg.norm(local, axis=-1, keepdims=True), 1e-9)
    grazing = np.abs(np.sum(ray * normals, axis=-1)) < 0.15

    keep = ((z > NEAR) & ~grazing).reshape(-1)
    world = (local.reshape(-1, 3) - view.translation) @ view.rotation
    keep &= _inside(world, region)
    if not keep.any():
        return None
    colour_grid, cell = _colour_grid(view, pixels, anchor_colours[index])
    square = (flat[keep] // cell).astype(int)
    return world[keep], (normals.reshape(-1, 3) @ view.rotation)[keep], colour_grid[square[:, 1], square[:, 0]]


def _fuse(parts, spacing):
    """Average the per-view points in voxels, dropping ones only a single view of several supports."""
    positions = np.concatenate([part[0] for part in parts])
    normals = np.concatenate([part[1] for part in parts])
    colours = np.concatenate([part[2] for part in parts])
    source = np.concatenate([np.full(len(part[0]), number) for number, part in enumerate(parts)])

    _, voxel = np.unique(np.floor(positions / spacing).astype("i8"), axis=0, return_inverse=True)
    voxel = voxel.reshape(-1)
    count = np.bincount(voxel)
    views = np.bincount(np.unique(np.stack([voxel, source], axis=1), axis=0)[:, 0], minlength=len(count))

    def mean(values):
        return np.stack([np.bincount(voxel, values[:, axis]) for axis in range(3)], axis=1) / count[:, None]

    keep = views >= (2 if len(parts) >= 3 else 1)
    normals = mean(normals)[keep]
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    return mean(positions)[keep], normals, mean(colours)[keep]


def _typical_spacing(positions, seed=0):
    """Median distance from a point to its nearest neighbour, estimated from a sample."""
    rng = np.random.default_rng(seed)
    pool = positions[rng.permutation(len(positions))[:20_000]]
    nearest = []
    for point in pool[:300]:
        distances = np.sum((pool - point) ** 2, axis=1)
        distances = distances[distances > 0]
        if len(distances):
            nearest.append(distances.min())
    # Thinning widens gaps; spacing on a surface scales with the square root.
    thinning = min(1.0, len(pool) / max(len(positions), 1))
    return float(np.sqrt(np.median(nearest) * thinning)) if nearest else 0.0


def _positions(points):
    return np.stack([points["x"], points["y"], points["z"]], axis=1).astype("f8")


def _replace_points(points, region, positions, normals, colours):
    """Swap what is inside the region for the new points, keeping every point property."""
    inside = _inside(_positions(points), region)
    new = np.zeros(len(positions), points.dtype)
    new["x"], new["y"], new["z"] = positions.T
    new["red"], new["green"], new["blue"] = np.clip(np.rint(colours), 0, 255).T
    if {"nx", "ny", "nz"} <= set(points.dtype.names):
        new["nx"], new["ny"], new["nz"] = normals.T
    nearby = points[_inside(_positions(points), region, 1.5)]
    for name in points.dtype.names:
        if name not in ("x", "y", "z", "red", "green", "blue", "nx", "ny", "nz") and len(nearby):
            new[name] = np.median(nearby[name])
    return np.concatenate([points[~inside], new]), int(inside.sum())


# Dataset

def _load_views(folder):
    sparse = colmap.sparse_folder(folder)
    cameras, images = colmap.read_cameras(sparse), colmap.read_images(sparse)
    views = {name: View(name, Path(folder) / "images" / name, cameras[image["camera_id"]], image)
             for name, image in images.items()}
    return sparse, cameras, images, views


def _check_same_coordinates(views, spares):
    for name in views.keys() & spares.keys():
        old, new = views[name], spares[name]
        if (np.linalg.norm(old.centre - new.centre) > 0.02
                or np.abs(old.rotation - new.rotation).max() > 0.02):
            raise SpareFramesMismatch(f"{name} has a different pose among the spare frames")


def _same_camera(first, second):
    return first[:3] == second[:3] and np.allclose(first[3], second[3], rtol=1e-6)


def _merge_rolling_shutter(sparse, spare_sparse, images, added, spare_images):
    """Extend the dataset's rolling-shutter description to the added frames."""
    spare_file = spare_sparse / "rolling-shutter.json"
    original_file = sparse / "rolling-shutter.json"
    if not spare_file.is_file():
        return json.loads(original_file.read_text(encoding="utf-8")) if original_file.is_file() else None
    spare = json.loads(spare_file.read_text(encoding="utf-8"))
    merged = (json.loads(original_file.read_text(encoding="utf-8")) if original_file.is_file()
              else {**spare, "cameras": [], "views": []})
    spare_views = {view["name"]: view for view in spare.get("views", [])}
    spare_cameras = {camera["camera_id"]: camera for camera in spare.get("cameras", [])}
    listed = {camera["camera_id"] for camera in merged.get("cameras", [])}
    for name in added:
        view, camera_id = spare_views.get(name), images[name]["camera_id"]
        if view is None:
            continue
        merged.setdefault("views", []).append({**view, "image_id": images[name]["id"], "camera_id": camera_id})
        entry = spare_cameras.get(spare_images[name]["camera_id"])
        if entry is not None and camera_id not in listed:
            merged.setdefault("cameras", []).append({**entry, "camera_id": camera_id})
            listed.add(camera_id)
    return merged


def _write_dataset(dataset, output, sparse, cameras, images, points, added, spare_sparse, spare_images,
                   record):
    dataset, spare = Path(dataset), Path(dataset) / SPARE_FOLDER
    partial = output.with_name(f"{output.name}.{uuid.uuid4().hex}.partial")
    try:
        for folder in _SIDECARS:
            for source in (dataset / folder).rglob("*"):
                if source.is_file():
                    colmap.link_or_copy(source, partial / source.relative_to(dataset))
        # Files written below must not be links: writing through one would change the input.
        for source in dataset.iterdir():
            if source.is_file() and source.name not in _MODEL_FILES:
                colmap.link_or_copy(source, partial / source.name)

        for name in added:
            colmap.link_or_copy(spare / "images" / name, partial / "images" / name)
            wanted = {name, str(Path(name).with_suffix(""))}
            for mask in (spare / "masks").rglob("*"):
                relative = mask.relative_to(spare / "masks")
                if mask.is_file() and str(relative.with_suffix("")) in wanted:
                    colmap.link_or_copy(mask, partial / "masks" / relative)

        model = partial / sparse.relative_to(dataset)
        model.mkdir(parents=True, exist_ok=True)
        if sparse != dataset:
            for source in sparse.iterdir():
                if source.is_file() and source.name not in _MODEL_FILES:
                    colmap.link_or_copy(source, model / source.name)
        colmap.write_cameras(model, cameras)
        colmap.write_images(model, images)
        colmap.write_points(model, points)
        shutter = _merge_rolling_shutter(sparse, spare_sparse, images, added, spare_images)
        if shutter is not None:
            (model / "rolling-shutter.json").write_text(json.dumps(shutter, indent=2), encoding="utf-8")
        (partial / "refinement.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        partial.rename(output)
    finally:
        shutil.rmtree(partial, ignore_errors=True)


def refine(dataset, regions, estimate_depth, progress=lambda _stage, _count: None, name=None):
    """Write a refined copy of ``dataset`` and return ``(folder, reports)``.

    The copy goes beside the dataset in a new folder called ``name``; an existing folder is never
    overwritten. ``estimate_depth`` takes ``{name: image path}`` and returns ``{name: depth array}``;
    depth may be on any linear scale, with 0 where unknown. The original dataset is not changed.
    """
    dataset = Path(dataset).resolve()
    if not (dataset / SPARE_FOLDER / "images").is_dir():
        raise SpareFramesMissing(str(dataset / SPARE_FOLDER))
    output = dataset.parent / (name or f"{dataset.name}_refined")
    if output.exists():
        raise FileExistsError(f"{output} already exists")
    progress("selecting", 0)
    sparse, cameras, images, views = _load_views(dataset)
    spare_sparse, spare_cameras, spare_images, spares = _load_views(dataset / SPARE_FOLDER)
    _check_same_coordinates(views, spares)
    points = colmap.read_points(sparse)
    positions = _positions(points)
    colours = np.stack([points["red"], points["green"], points["blue"]], axis=1).astype("f8")

    rng = np.random.default_rng(0)
    in_any = np.zeros(len(points), bool)
    for region in regions:
        in_any |= _inside(positions, region)
    # Points outside every region are trusted: they hide things, and depth is lined up with them.
    outside = rng.permutation(np.flatnonzero(~in_any))
    occluders, anchors = positions[outside[:60_000]], outside[:400_000]

    selections, seen = [], []
    for region in regions:
        inside = positions[_inside(positions, region)]
        samples = np.concatenate([_box_samples(region), inside[rng.permutation(len(inside))[:1000]]])
        axes, offset, centre, _ = _box(region)
        centre = centre @ axes.T + offset

        def seeing(pool):
            scored = [(_visibility(view, samples, occluders), view) for view in pool]
            return [item for item in scored if item[0] > 0]

        old = seeing(views.values())
        spare = seeing([view for name, view in spares.items() if name not in views])
        new = _pick_varied(spare, centre, MAX_NEW_FRAMES, [view for _, view in old])
        selections.append((new, _pick_varied(old, centre, MAX_OLD_FRAMES)))
        seen.append((len(old), len(spare)))

    reports = [{"number": region["number"], "status": "no_frames" if old or spare else "unseen",
                "seen_dataset": old, "seen_spare": spare, "frames": len(new), "removed": 0, "added": 0}
               for region, (new, _), (old, spare) in zip(regions, selections, seen)]
    added = sorted({view.name for new, _ in selections for view in new})
    if not added:
        raise NothingRefined(reports)

    needed = {view.name: view.path for new, old in selections if new for view in new + old}
    progress("estimating", len(needed))
    depths = estimate_depth(needed)

    progress("writing", 0)
    for region, report, (new, old) in zip(regions, reports, selections):
        if not new:
            continue
        report["status"] = "frames_only"
        current = _positions(points)
        nearby = current[_inside(current, region, 1.5)]
        axes, _, _, half = _box(region)
        diagonal = 2 * float(np.linalg.norm(axes @ half))
        spacing = max(_typical_spacing(nearby), diagonal / 600)
        parts = [_points_from_view(view, depths[view.name], region, positions[anchors], colours[anchors], spacing)
                 for view in new + old if view.name in depths]
        parts = [part for part in parts if part is not None]
        report["depth_views"] = len(parts)  # Kept in refinement.json, to tell why points were kept.
        if not parts:
            continue
        fused = _fuse(parts, spacing)
        # Keep the old points unless the new ones cover a comparable amount of the region.
        if len(fused[0]) < max(100, 0.25 * _inside(current, region).sum()):
            continue
        points, report["removed"] = _replace_points(points, region, *fused)
        report["added"], report["status"] = len(fused[0]), "rebuilt"

    next_image = max(image["id"] for image in images.values()) + 1
    for name in added:
        image = spare_images[name]
        camera = spare_cameras[image["camera_id"]]
        camera_id = next((key for key, known in cameras.items() if _same_camera(known, camera)), None)
        if camera_id is None:
            camera_id = max(cameras) + 1
            cameras[camera_id] = camera
        images[name] = {**image, "id": next_image, "camera_id": camera_id}
        next_image += 1

    record = {"source": str(dataset), "regions": regions, "reports": reports, "added_images": added,
              "reference_images": sorted(set(needed) - set(added))}
    _write_dataset(dataset, output, sparse, cameras, images, points, added, spare_sparse, spare_images, record)
    return output, reports
