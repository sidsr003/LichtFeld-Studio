# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Collects crop boxes as regions and runs the refinement on a worker thread."""

import json
import os
import re
import subprocess
import tempfile
import threading
from pathlib import Path

import lichtfeld as lf


class SelectionError(Exception):
    """No usable crop box. The message is a translation key."""


def read_selected_crop_box():
    """Return the crop box the user means, as box corners and a transform into dataset coordinates.

    That is the selected crop box, the crop box of the selected model, or else the only one there is.
    """
    scene = lf.get_scene()
    boxes = list(scene.get_nodes(lf.scene.NodeType.CROPBOX)) if scene is not None else []
    selected = lf.get_selected_node_names()
    node = scene.get_node(selected[0]) if scene is not None and len(selected) == 1 else None
    if node is not None:
        matching = [box for box in boxes if box.id == node.id or box.parent_id == node.id]
        boxes = matching or boxes
    if len(boxes) != 1:
        raise SelectionError("selective_refinement.no_box" if not boxes else "selective_refinement.many_boxes")

    box_node = boxes[0]
    box = box_node.cropbox()
    if box.get("inverse"):
        raise SelectionError("selective_refinement.inverted_box")
    # The box's own transform is relative to its model, whose data is in dataset coordinates. Moving
    # the model in the viewer therefore doesn't matter.
    return {
        "min": [float(value) for value in box.get("min")],
        "max": [float(value) for value in box.get("max")],
        "transform": [[float(value) for value in row] for row in box_node.local_transform],
    }


def region_size(region):
    """Edge lengths of a region's box in dataset units."""
    rows = region["transform"]
    scales = [sum(rows[row][axis] ** 2 for row in range(3)) ** 0.5 for axis in range(3)]
    return [abs(high - low) * scale for low, high, scale in zip(region["min"], region["max"], scales)]


def training_dataset():
    """The dataset of the loaded project, or an empty string."""
    try:
        params = lf.dataset_params()
        if params is not None and params.has_params() and params.data_path:
            return str(params.data_path)
    except Exception as error:
        lf.log.warn(f"Could not read the current dataset path: {error}")
    return ""


def suggested_name(dataset):
    """A free folder name beside the dataset: room_refined, then room_refined_2 and so on."""
    if not dataset:
        return ""
    folder = Path(dataset).resolve()
    base = re.sub(r"_refined(_\d+)?$", "", folder.name) + "_refined"
    name, number = base, 1
    while (folder.parent / name).exists():
        number += 1
        name = f"{base}_{number}"
    return name


def _application():
    try:
        return os.readlink("/proc/self/exe")
    except OSError:
        return "LichtFeld-Studio"


def estimate_depth(images):
    """Depth for ``{name: path}`` from LichtFeld's own DA3 preprocessing, run as a separate process."""
    from . import selective_refinement_colmap as colmap

    with tempfile.TemporaryDirectory(prefix="lfs-refine-") as folder:
        root = Path(folder)
        for name, path in images.items():
            colmap.link_or_copy(path, root / "images" / name)
        # Uncompressed PNGs are much quicker to read back.
        result = subprocess.run(
            [_application(), "preprocess", str(root), "--mode", "depth", "--png-compression", "0"],
            capture_output=True, text=True, errors="replace")
        if result.returncode != 0:
            tail = "\n".join((result.stdout + result.stderr).strip().splitlines()[-15:])
            raise RuntimeError(f"depth estimation failed:\n{tail}")
        depths = {}
        for name in images:
            path = (root / "depth" / name).with_suffix(".png")
            if path.is_file():
                depths[name] = colmap.read_depth_png(path)
        if not depths:
            raise RuntimeError("depth estimation produced no depth maps")
        return depths


class Rebuilder:
    """State of the region list and of the latest refinement.

    Changed only from the UI thread, except for the result fields, which the worker sets.
    """

    def __init__(self):
        self.regions = []
        self.dataset = ""
        self.output_name = ""
        self.output = None
        self.reports = []
        self.frames = []  # Images used by the latest refinement, the new ones first.
        self.new_frames = 0
        self.message = ("", {})
        self._next_number = 1
        self._worker = None

    @property
    def busy(self):
        return self._worker is not None and self._worker.is_alive()

    @property
    def has_spare_frames(self):
        return bool(self.dataset) and (Path(self.dataset) / "refinement_frames" / "images").is_dir()

    @property
    def can_use_output(self):
        return self.output is not None and str(self.output) != self.dataset and not self.busy

    def add_region(self):
        try:
            region = read_selected_crop_box()
        except SelectionError as error:
            self.message = (str(error), {})
            return
        if any({**existing, "number": 0} == {**region, "number": 0} for existing in self.regions):
            self.message = ("selective_refinement.duplicate_box", {})
            return
        region["number"] = self._next_number
        self._next_number += 1
        self.regions.append(region)
        if not self.dataset:
            self._use_dataset(training_dataset())
        self.message = ("", {})

    def remove_region(self, number):
        if not self.busy:
            self.regions = [region for region in self.regions if region["number"] != number]

    def _use_dataset(self, folder):
        self.dataset = folder
        self.output_name = suggested_name(folder)

    def set_dataset(self, folder):
        self._use_dataset(folder)
        self.output = None
        self.reports = []
        self.frames = []
        self.message = ("", {})

    def set_output_name(self, name):
        self.output_name = str(name)

    def use_output(self):
        """Refine the latest result further. Its report and frames stay on show."""
        if self.can_use_output:
            self._use_dataset(str(self.output))
            self.message = ("selective_refinement.input_changed", {"path": self.dataset})

    def load_output(self):
        if self.output is not None and not self.busy:
            lf.load_file(str(self.output), is_dataset=True)
            self.use_output()

    def view_frames(self):
        if self.frames:
            from .image_preview_panel import open_image_preview

            open_image_preview(list(self.frames), [None] * len(self.frames), 0)

    def start(self):
        if self.busy or not self.regions or not self.has_spare_frames:
            return
        name = self.output_name.strip() or suggested_name(self.dataset)
        if name in (".", "..") or any(character in name for character in "/\\\0"):
            self.message = ("selective_refinement.bad_name", {})
            return
        if (Path(self.dataset).resolve().parent / name).exists():
            self.message = ("selective_refinement.name_taken", {})
            return
        self.output_name = name
        self.output = None
        self.reports = []
        self.frames = []
        self._progress("selecting", 0)
        regions = [dict(region) for region in self.regions]
        self._worker = threading.Thread(target=self._run, args=(self.dataset, regions, name),
                                        name="selective-refinement", daemon=True)
        self._worker.start()

    def _progress(self, stage, count):
        keys = {"selecting": "selective_refinement.selecting", "estimating": "selective_refinement.estimating",
                "writing": "selective_refinement.writing"}
        self.message = (keys[stage], {"count": count})
        # An idle viewer draws no frames, so the panel would not notice.
        lf.ui.request_redraw()

    def _run(self, dataset, regions, name):
        try:
            # May download NumPy on first use, which is why this is not done on the UI thread.
            from lichtfeld_sessions import ensure_numpy

            ensure_numpy(lf)
            from . import selective_refinement_refine as refinement

            try:
                output, reports = refinement.refine(dataset, regions, estimate_depth, self._progress, name)
            except refinement.NothingRefined as failure:
                lf.log.info(f"Selective refinement: nothing to add. {failure.reports}")
                self.reports = failure.reports
                self.message = ("selective_refinement.nothing_refined", {})
            except refinement.SpareFramesMissing:
                self.message = ("selective_refinement.spares_missing", {})
            except refinement.SpareFramesMismatch as error:
                lf.log.error(f"Selective refinement: {error}")
                self.message = ("selective_refinement.spares_mismatch", {})
            else:
                record = json.loads((output / "refinement.json").read_text(encoding="utf-8"))
                used = record["added_images"] + record["reference_images"]
                self.frames = [str(output / "images" / image) for image in used]
                self.new_frames = len(record["added_images"])
                self.reports = reports
                self.output_name = suggested_name(dataset)  # The one just used is taken now.
                self.output = output
                self.message = ("selective_refinement.refined", {"path": output})
        except Exception as error:
            lf.log.error(f"Selective refinement failed: {error}")
            self.message = ("selective_refinement.refine_failed", {"error": error})
        finally:
            lf.ui.request_redraw()

    def wait(self, timeout=None):
        if self._worker is not None:
            self._worker.join(timeout)


REBUILDER = Rebuilder()
