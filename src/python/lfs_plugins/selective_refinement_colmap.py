# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Reads and writes the parts of a COLMAP dataset that selective refinement changes."""

import os
import struct
import zlib
from pathlib import Path

import numpy as np

# Parameter count per COLMAP camera model id.
CAMERA_PARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12}
CAMERA_NAMES = {"SIMPLE_PINHOLE": 0, "PINHOLE": 1, "SIMPLE_RADIAL": 2, "RADIAL": 3, "OPENCV": 4,
                "OPENCV_FISHEYE": 5, "FULL_OPENCV": 6}

_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
    "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}
_PLY_NAMES = {"i1": "char", "u1": "uchar", "i2": "short", "u2": "ushort", "i4": "int",
              "u4": "uint", "f4": "float", "f8": "double"}
_BASIC_DTYPE = np.dtype([("x", "f4"), ("y", "f4"), ("z", "f4"),
                         ("red", "u1"), ("green", "u1"), ("blue", "u1")])


def quaternion_to_matrix(q):
    w, x, y, z = np.asarray(q, "f8") / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def sparse_folder(dataset):
    for folder in ("sparse/0", "sparse", "."):
        path = Path(dataset) / folder
        if any((path / f"cameras{suffix}").is_file() for suffix in (".bin", ".txt")):
            return path
    raise FileNotFoundError(f"no COLMAP cameras.bin or cameras.txt in {dataset}")


def read_cameras(folder):
    """{camera id: (model id, width, height, parameters)}"""
    cameras = {}
    binary = Path(folder) / "cameras.bin"
    if binary.is_file():
        data = binary.read_bytes()
        offset = 8
        for _ in range(struct.unpack_from("<Q", data)[0]):
            camera_id, model, width, height = struct.unpack_from("<iiQQ", data, offset)
            offset += 24
            if model not in CAMERA_PARAMS:
                raise ValueError(f"camera model {model} is not supported")
            count = CAMERA_PARAMS[model]
            cameras[camera_id] = (model, width, height, struct.unpack_from(f"<{count}d", data, offset))
            offset += 8 * count
        return cameras
    for line in (Path(folder) / "cameras.txt").read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if fields and not fields[0].startswith("#"):
            if fields[1] not in CAMERA_NAMES:
                raise ValueError(f"camera model {fields[1]} is not supported")
            cameras[int(fields[0])] = (CAMERA_NAMES[fields[1]], int(fields[2]), int(fields[3]),
                                       tuple(map(float, fields[4:])))
    return cameras


def read_images(folder):
    """{name: {id, camera_id, q, t}}, with the world-to-camera pose. 2D points are not kept."""
    images = {}
    binary = Path(folder) / "images.bin"
    if binary.is_file():
        data = binary.read_bytes()
        offset = 8
        for _ in range(struct.unpack_from("<Q", data)[0]):
            image_id, *pose, camera_id = struct.unpack_from("<I7dI", data, offset)
            offset += 64
            end = data.index(b"\0", offset)
            name = data[offset:end].decode("utf-8")
            count = struct.unpack_from("<Q", data, end + 1)[0]
            offset = end + 9 + 24 * count
            images[name] = {"id": image_id, "camera_id": camera_id, "q": tuple(pose[:4]), "t": tuple(pose[4:])}
        return images
    lines = (Path(folder) / "images.txt").read_text(encoding="utf-8").splitlines()
    lines = [line for line in lines if not line.startswith("#")]
    for line in lines[::2]:  # Every second line lists the image's 2D points.
        fields = line.split(maxsplit=9)
        if fields:
            images[fields[9]] = {"id": int(fields[0]), "camera_id": int(fields[8]),
                                 "q": tuple(map(float, fields[1:5])), "t": tuple(map(float, fields[5:8]))}
    return images


def write_cameras(folder, cameras):
    data = [struct.pack("<Q", len(cameras))]
    for camera_id, (model, width, height, params) in sorted(cameras.items()):
        data.append(struct.pack(f"<iiQQ{len(params)}d", camera_id, model, width, height, *params))
    (Path(folder) / "cameras.bin").write_bytes(b"".join(data))


def write_images(folder, images):
    data = [struct.pack("<Q", len(images))]
    for name, image in sorted(images.items(), key=lambda item: item[1]["id"]):
        data.append(struct.pack("<I7dI", image["id"], *image["q"], *image["t"], image["camera_id"]))
        data.append(name.encode("utf-8") + b"\0" + struct.pack("<Q", 0))
    (Path(folder) / "images.bin").write_bytes(b"".join(data))


def read_points(folder):
    """The point cloud LichtFeld would load, as a structured array with x, y, z, red, green, blue."""
    for name, reader in (("points3D.ply", _read_ply), ("points3D.bin", _read_points_binary),
                         ("points3D.txt", _read_points_text)):
        path = Path(folder) / name
        if path.is_file():
            return reader(path)
    raise FileNotFoundError(f"no points3D.ply, .bin or .txt in {folder}")


def _read_points_binary(path):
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


def _read_points_text(path):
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
                element = words[1]
                if element == "vertex":
                    count = int(words[2])
            elif words[0] == "property" and element == "vertex":
                properties.append((words[2], _PLY_TYPES[words[1]]))
        if layout != "binary_little_endian":
            raise ValueError(f"{path}: only binary little-endian PLY point clouds are supported")
        dtype = np.dtype([(name, "<" + kind) for name, kind in properties])
        data = stream.read(dtype.itemsize * count)
        if len(data) != dtype.itemsize * count:
            raise ValueError(f"{path} is shorter than its header says")
        return np.frombuffer(data, dtype).copy()


def write_points(folder, points):
    """Write points3D.ply, which LichtFeld prefers, and points3D.bin for other tools."""
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(points)}"]
    for name in points.dtype.names:
        header.append(f"property {_PLY_NAMES[points.dtype[name].str[1:]]} {name}")
    header.append("end_header\n")
    with (Path(folder) / "points3D.ply").open("wb") as stream:
        stream.write("\n".join(header).encode("ascii"))
        stream.write(points.tobytes())

    records = np.zeros(len(points), [("id", "<u8"), ("xyz", "<f8", 3), ("rgb", "u1", 3),
                                     ("error", "<f8"), ("track", "<u8")])
    records["id"] = np.arange(1, len(points) + 1)
    records["xyz"] = np.stack([points["x"], points["y"], points["z"]], axis=1)
    records["rgb"] = np.stack([points["red"], points["green"], points["blue"]], axis=1)
    with (Path(folder) / "points3D.bin").open("wb") as stream:
        stream.write(struct.pack("<Q", len(points)))
        stream.write(records.tobytes())


def read_depth_png(path):
    """A grayscale 8 or 16 bit PNG as floats from 0 to 1."""
    data = Path(path).read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path} is not a PNG file")
    offset, compressed, header = 8, [], None
    while offset < len(data):
        length, kind = struct.unpack_from(">I4s", data, offset)
        chunk = data[offset + 8:offset + 8 + length]
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", chunk)
        elif kind == b"IDAT":
            compressed.append(chunk)
        offset += 12 + length
    width, height, bits, colour, _, _, interlace = header
    if colour != 0 or bits not in (8, 16) or interlace:
        raise ValueError(f"{path} is not a plain grayscale depth map")
    step = bits // 8
    stride = width * step
    rows = np.frombuffer(zlib.decompress(b"".join(compressed)), "u1").reshape(height, stride + 1)
    pixels = np.zeros((height, stride), "u1")
    above = np.zeros(stride, "u1")
    for y in range(height):
        filtering, row = rows[y, 0], rows[y, 1:]
        if filtering == 0:
            current = row
        elif filtering == 1:  # Sub
            current = np.cumsum(row.reshape(-1, step), axis=0, dtype="u1").ravel()
        elif filtering == 2:  # Up
            current = row + above
        else:  # Average and Paeth depend on the previous pixel, so go one byte at a time.
            current = _unfilter_row(int(filtering), row.tolist(), above.tolist(), step)
        pixels[y] = current
        above = pixels[y]
    values = np.frombuffer(pixels.tobytes(), ">u2" if bits == 16 else "u1").reshape(height, width)
    return values.astype("f4") / (2 ** bits - 1)


def _unfilter_row(filtering, row, above, step):
    for index in range(len(row)):
        left = row[index - step] if index >= step else 0
        up = above[index]
        if filtering == 3:
            guess = (left + up) >> 1
        else:
            corner = above[index - step] if index >= step else 0
            base = left + up - corner
            distances = abs(base - left), abs(base - up), abs(base - corner)
            guess = (left, up, corner)[distances.index(min(distances))]
        row[index] = (row[index] + guess) & 0xFF
    return row


def link_or_copy(source, destination):
    """Hard link where the file system allows it, so a refined dataset costs little disk."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Never write into an existing file: it may be a link to one in the input dataset.
    destination.unlink(missing_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        destination.write_bytes(Path(source).read_bytes())
