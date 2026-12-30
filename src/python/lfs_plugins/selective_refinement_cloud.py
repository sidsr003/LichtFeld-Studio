# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Rebuilds the parts of a dataset's point cloud that lie inside boxes, as flat surfaces.

For each box, the dominant plane of the points in it is found, every point in the box is removed,
and the part of the plane inside the box is filled with evenly spaced points coloured like their
surroundings. Meant for walls, floors and ceilings: anything else inside a box is removed too.

Needs only NumPy, so it can run off the UI thread and be tested without the application.
"""

import json
import os
import struct
from datetime import datetime
from pathlib import Path

import numpy as np

# In the order LichtFeld's COLMAP loader prefers them.
POINT_FILES = ("points3D.ply", "points3D.bin", "points3D.txt")
SEARCH_FOLDERS = ("sparse/0", "sparse", ".")
OUTPUT_FOLDER = "selective_refinement"

MIN_FIT_POINTS = 50
# A box is only rebuilt if at least this share of its points lie on one plane.
MIN_FLAT_FRACTION = 0.4
MAX_NEW_POINTS = 200_000
RANSAC_ITERATIONS = 500
RANSAC_SAMPLE = 20_000

_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
    "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}
_PLY_NAMES = {"i1": "char", "u1": "uchar", "i2": "short", "u2": "ushort", "i4": "int",
              "u4": "uint", "f4": "float", "f8": "double"}
_BASIC_DTYPE = np.dtype([("x", "f4"), ("y", "f4"), ("z", "f4"),
                         ("red", "u1"), ("green", "u1"), ("blue", "u1")])


class NothingRebuilt(Exception):
    """No box could be rebuilt. ``reports`` says why for each."""

    def __init__(self, reports):
        super().__init__("no region could be rebuilt")
        self.reports = reports


def find_point_file(dataset):
    for name in POINT_FILES:
        for folder in SEARCH_FOLDERS:
            candidate = Path(dataset) / folder / name
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"no points3D.ply, .bin or .txt in {dataset}")


def read_points(path):
    """Read a point cloud into a structured array with at least x, y, z, red, green and blue."""
    path = Path(path)
    if path.suffix == ".bin":
        return _read_colmap_binary(path)
    if path.suffix == ".txt":
        return _read_colmap_text(path)
    return _read_ply(path)


def _read_colmap_binary(path):
    data = path.read_bytes()
    count = struct.unpack_from("<Q", data)[0]
    points = np.zeros(count, _BASIC_DTYPE)
    record = struct.Struct("<Q3d3BdQ")
    offset = 8
    for index in range(count):
        values = record.unpack_from(data, offset)
        points[index] = values[1:7]
        offset += record.size + 8 * values[-1]  # Skip the track.
    return points


def _read_colmap_text(path):
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            fields = line.split()
            if fields and not fields[0].startswith("#"):
                rows.append((*map(float, fields[1:4]), *map(int, fields[4:7])))
    return np.array(rows, _BASIC_DTYPE)


def _read_ply(path):
    with path.open("rb") as stream:
        if stream.readline().strip() != b"ply":
            raise ValueError(f"{path} is not a PLY file")
        layout, count, properties, element = None, 0, [], None
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f"{path} has no end_header")
            words = line.decode("ascii", "replace").split()
            if not words:
                continue
            if words[0] == "end_header":
                break
            if words[0] == "format":
                layout = words[1]
            elif words[0] == "element":
                if element is None and words[1] != "vertex":
                    raise ValueError(f"{path}: the vertex element must come first")
                element = words[1]
                if element == "vertex":
                    count = int(words[2])
            elif words[0] == "property" and element == "vertex":
                if words[1] == "list":
                    raise ValueError(f"{path}: list properties are not supported on vertices")
                properties.append((words[2], _PLY_TYPES[words[1]]))

        if layout == "ascii":
            dtype = np.dtype(properties)
            rows = [tuple(stream.readline().split()) for _ in range(count)]
            points = np.zeros(count, dtype)
            for column, (name, _) in enumerate(properties):
                points[name] = np.array([row[column] for row in rows], dtype="f8")
        else:
            order = "<" if layout == "binary_little_endian" else ">"
            dtype = np.dtype([(name, order + kind) for name, kind in properties])
            data = stream.read(dtype.itemsize * count)
            if len(data) != dtype.itemsize * count:
                raise ValueError(f"{path} is shorter than its header says")
            points = np.frombuffer(data, dtype).astype(np.dtype(properties))

    missing = [name for name in ("x", "y", "z") if name not in points.dtype.names]
    if missing:
        raise ValueError(f"{path} has no {', '.join(missing)}")
    if "red" not in points.dtype.names:
        coloured = np.zeros(len(points), points.dtype.descr + [("red", "u1"), ("green", "u1"), ("blue", "u1")])
        for name in points.dtype.names:
            coloured[name] = points[name]
        coloured["red"] = coloured["green"] = coloured["blue"] = 255
        points = coloured
    return points


def write_ply(path, points):
    """Write a binary PLY, keeping every property, without ever leaving a partial file."""
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(points)}"]
    fields = []
    for name in points.dtype.names:
        kind = points.dtype[name].str[1:]
        header.append(f"property {_PLY_NAMES[kind]} {name}")
        fields.append((name, "<" + kind))
    header.append("end_header\n")
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        stream.write("\n".join(header).encode("ascii"))
        stream.write(points.astype(np.dtype(fields)).tobytes())
    os.replace(temporary, path)


def _positions(points):
    return np.stack([points["x"], points["y"], points["z"]], axis=1).astype("f8")


def _typical_spacing(positions, rng):
    """Median distance from a point to its nearest neighbour, estimated from a sample."""
    pool = positions[rng.permutation(len(positions))[:RANSAC_SAMPLE]]
    queries = pool[:300]
    nearest = []
    for point in queries:
        distances = np.sum((pool - point) ** 2, axis=1)
        distances = distances[distances > 0]
        if len(distances):
            nearest.append(distances.min())
    # The pool is thinned, which widens gaps; spacing on a surface scales with the square root.
    thinning = min(1.0, len(pool) / len(positions))
    return float(np.sqrt(np.median(nearest) * thinning)) if nearest else 0.0


def _fit_plane(positions, threshold, rng):
    """RANSAC followed by a least-squares refit. Returns (point on plane, unit normal, inliers)."""
    sample = positions[rng.permutation(len(positions))[:RANSAC_SAMPLE]]
    corners = sample[rng.integers(0, len(sample), (RANSAC_ITERATIONS, 3))]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    usable = lengths > 0
    if not usable.any():
        return None
    normals = normals[usable] / lengths[usable, None]
    origins = corners[usable, 0]
    best_count, best = -1, 0
    for index, (origin, normal) in enumerate(zip(origins, normals)):
        count = np.count_nonzero(np.abs((sample - origin) @ normal) <= threshold)
        if count > best_count:
            best_count, best = count, index
    origin, normal = origins[best], normals[best]
    for _ in range(2):
        inliers = np.abs((positions - origin) @ normal) <= threshold
        origin = positions[inliers].mean(axis=0)
        spread = positions[inliers] - origin
        normal = np.linalg.eigh(spread.T @ spread)[1][:, 0]  # Direction of least variation.
    return origin, normal, np.abs((positions - origin) @ normal) <= threshold


def _plane_cross_section(corners, origin, normal):
    """The polygon where the plane cuts the box, as points in order, or None if it misses."""
    # Box corners are numbered by the bits (x, y, z), so edges join corners differing in one bit.
    edges = [(a, a | bit) for a in range(8) for bit in (1, 2, 4) if not a & bit]
    heights = (corners - origin) @ normal
    crossings = [corners[a] + (corners[b] - corners[a]) * heights[a] / (heights[a] - heights[b])
                 for a, b in edges if heights[a] * heights[b] <= 0 and heights[a] != heights[b]]
    return np.array(crossings) if len(crossings) >= 3 else None


def _fill_polygon(outline, spacing):
    """Grid points inside a convex polygon given as ordered 2D corners, anticlockwise."""
    low, high = outline.min(axis=0), outline.max(axis=0)
    u = np.arange(low[0] + spacing / 2, high[0], spacing)
    v = np.arange(low[1] + spacing / 2, high[1], spacing)
    grid = np.stack(np.meshgrid(u, v), axis=-1).reshape(-1, 2)
    inside = np.ones(len(grid), bool)
    for start, end in zip(outline, np.roll(outline, -1, axis=0)):
        edge = end - start
        inside &= edge[0] * (grid[:, 1] - start[1]) - edge[1] * (grid[:, 0] - start[0]) >= -1e-12
    return grid[inside]


def _surrounding_colours(known_uv, known_colours, new_uv, cell):
    """Colour each new point with the average of its neighbourhood, spreading colour into holes."""
    low = new_uv.min(axis=0)
    shape = np.floor((new_uv.max(axis=0) - low) / cell).astype(int) + 1
    total = np.zeros((*shape, 3))
    count = np.zeros(shape)
    index = np.floor((known_uv - low) / cell).astype(int)
    near = np.all((index >= -1) & (index <= shape), axis=1)
    index = np.clip(index[near], 0, shape - 1)
    np.add.at(total, (index[:, 0], index[:, 1]), known_colours[near])
    np.add.at(count, (index[:, 0], index[:, 1]), 1)

    filled = count > 0
    colour = np.full((*shape, 3), known_colours.mean(axis=0))
    colour[filled] = total[filled] / count[filled, None]
    while filled.any() and not filled.all():
        padded = np.pad(colour * filled[..., None], ((1, 1), (1, 1), (0, 0)))
        weight = np.pad(filled.astype(float), 1)
        neighbours = sum(np.roll(padded, shift, axis) for axis in (0, 1) for shift in (-1, 1))
        weights = sum(np.roll(weight, shift, axis) for axis in (0, 1) for shift in (-1, 1))
        grow = ~filled & (weights[1:-1, 1:-1] > 0)
        colour[grow] = neighbours[1:-1, 1:-1][grow] / weights[1:-1, 1:-1][grow, None]
        filled |= grow

    cells = np.floor((new_uv - low) / cell).astype(int)
    return colour[cells[:, 0], cells[:, 1]]


def rebuild_region(points, region, seed=0):
    """Replace what is inside one box with a flat surface.

    ``region`` holds the box's ``min`` and ``max`` corners and the 4x4 row-major ``transform``
    taking them into dataset coordinates. Returns the new points and a report; the points are
    returned unchanged unless the report's status is ``rebuilt``.
    """
    report = {"number": region["number"], "status": "empty", "removed": 0, "added": 0, "flat_percent": 0}
    transform = np.array(region["transform"], "f8")
    axes, offset = transform[:3, :3], transform[:3, 3]
    low, high = np.array(region["min"], "f8"), np.array(region["max"], "f8")
    centre, half = (low + high) / 2, np.abs(high - low) / 2

    positions = _positions(points)
    local = np.abs((positions - offset) @ np.linalg.inv(axes).T - centre)
    inside = np.all(local <= half, axis=1)
    fit = inside
    if np.count_nonzero(fit) < MIN_FIT_POINTS:
        # A hole can leave too little inside the box, so also use the immediate surroundings.
        fit = np.all(local <= half * 1.5, axis=1)
    if np.count_nonzero(fit) < MIN_FIT_POINTS:
        return points, report

    signs = np.array([[1 if corner & bit else -1 for bit in (1, 2, 4)] for corner in range(8)])
    corners = (centre + signs * half) @ axes.T + offset
    diagonal = float(max(np.linalg.norm(a - b) for a in corners for b in corners))

    rng = np.random.default_rng(seed)
    candidates = positions[fit]
    spacing = _typical_spacing(candidates, rng)
    threshold = max(0.01 * diagonal, 2 * spacing)
    plane = _fit_plane(candidates, threshold, rng)
    if plane is None:
        return points, report
    origin, normal, inliers = plane
    report["flat_percent"] = round(100 * float(inliers.mean()))
    outline = _plane_cross_section(corners, origin, normal)
    if inliers.mean() < MIN_FLAT_FRACTION or outline is None:
        report["status"] = "not_flat"
        return points, report

    # Two directions spanning the plane, and the cross-section sorted anticlockwise in them.
    across = np.cross(normal, np.eye(3)[np.argmin(np.abs(normal))])
    across /= np.linalg.norm(across)
    up = np.cross(normal, across)
    basis = np.stack([across, up], axis=1)
    outline_uv = (outline - origin) @ basis
    middle = outline_uv.mean(axis=0)
    outline_uv = outline_uv[np.argsort(np.arctan2(*(outline_uv - middle).T[::-1]))]
    x, y = outline_uv.T
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

    spacing = max(spacing or diagonal / 200, float(np.sqrt(area / MAX_NEW_POINTS)))
    new_uv = _fill_polygon(outline_uv, spacing)
    if not len(new_uv):
        report["status"] = "not_flat"
        return points, report

    known = points[fit][inliers]
    colours = np.stack([known["red"], known["green"], known["blue"]], axis=1).astype("f8")
    new_colours = _surrounding_colours((candidates[inliers] - origin) @ basis, colours, new_uv, 4 * spacing)

    new = np.zeros(len(new_uv), points.dtype)
    new_positions = origin + new_uv @ basis.T
    new["x"], new["y"], new["z"] = new_positions.T
    new["red"], new["green"], new["blue"] = np.rint(new_colours).T
    if {"nx", "ny", "nz"} <= set(points.dtype.names):
        old_normals = np.stack([known["nx"], known["ny"], known["nz"]], axis=1).mean(axis=0)
        facing = -1.0 if np.dot(old_normals, normal) < 0 else 1.0
        new["nx"], new["ny"], new["nz"] = facing * normal
    for name in points.dtype.names:
        if name not in ("x", "y", "z", "red", "green", "blue", "nx", "ny", "nz"):
            new[name] = np.median(known[name])

    report.update(status="rebuilt", removed=int(np.count_nonzero(inside)), added=len(new))
    return np.concatenate([points[~inside], new]), report


def rebuild(dataset, regions):
    """Rebuild every region of a dataset's point cloud and save the result as a new PLY.

    The dataset's own files are never changed. Returns ``(output_path, reports)``.
    """
    source = find_point_file(dataset)
    points = read_points(source)
    reports = []
    for region in regions:
        points, report = rebuild_region(points, region)
        reports.append(report)
    if not any(report["status"] == "rebuilt" for report in reports):
        raise NothingRebuilt(reports)

    folder = Path(dataset) / OUTPUT_FOLDER
    folder.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = folder / f"points3D_refined_{stamp}.ply"
    suffix = 1
    while output.exists():
        suffix += 1
        output = folder / f"points3D_refined_{stamp}_{suffix}.ply"
    write_ply(output, points)
    record = {"source": str(source), "regions": regions, "reports": reports}
    output.with_suffix(".json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return output, reports
