# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Collects crop boxes as regions and runs the point cloud rebuild on a worker thread."""

import shlex
import threading
from datetime import datetime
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


class Rebuilder:
    """State of the region list and of the latest rebuild.

    Changed only from the UI thread, except for the result fields, which the worker sets once.
    """

    def __init__(self):
        self.regions = []
        self.dataset = ""
        self.output = None
        self.reports = []
        self.message = ("", {})
        self._next_number = 1
        self._worker = None

    @property
    def busy(self):
        return self._worker is not None and self._worker.is_alive()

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
        self.dataset = self.dataset or training_dataset()
        self.message = ("", {})

    def remove_region(self, number):
        if not self.busy:
            self.regions = [region for region in self.regions if region["number"] != number]

    def set_dataset(self, folder):
        self.dataset = folder
        self.output = None
        self.reports = []
        self.message = ("", {})

    def start(self):
        if self.busy or not self.regions or not self.dataset:
            return
        self.output = None
        self.reports = []
        self.message = ("selective_refinement.rebuilding", {})
        regions = [dict(region) for region in self.regions]
        self._worker = threading.Thread(target=self._run, args=(self.dataset, regions),
                                        name="selective-refinement-rebuild", daemon=True)
        self._worker.start()

    def _run(self, dataset, regions):
        try:
            # May download NumPy on first use, which is why this is not done on the UI thread.
            from lichtfeld_sessions import ensure_numpy

            ensure_numpy(lf)
            from . import selective_refinement_cloud as cloud

            try:
                output, reports = cloud.rebuild(dataset, regions)
            except cloud.NothingRebuilt as failure:
                self.reports = failure.reports
                self.message = ("selective_refinement.nothing_rebuilt", {})
            else:
                self.reports = reports
                self.output = output
                self.message = ("selective_refinement.rebuilt", {"path": output})
        except Exception as error:
            lf.log.error(f"Selective refinement rebuild failed: {error}")
            self.message = ("selective_refinement.rebuild_failed", {"error": error})
        finally:
            # An idle viewer draws no frames, so the panel would not notice.
            lf.ui.request_redraw()

    def wait(self, timeout=None):
        if self._worker is not None:
            self._worker.join(timeout)

    def retrain_command(self):
        """The command that trains the whole scene again from the rebuilt cloud."""
        if self.output is None:
            return ""
        result = Path(self.output).parent / datetime.now().strftime("retrained_%Y%m%d_%H%M%S")
        return shlex.join(["./build/LichtFeld-Studio", "--headless", "-d", self.dataset, "-o", str(result),
                           "--init", str(self.output), "--export", "ply"])


REBUILDER = Rebuilder()
