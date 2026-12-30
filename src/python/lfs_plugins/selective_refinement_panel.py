# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Main-panel tab for selective refinement: improve parts of a dataset from its video."""

import lichtfeld as lf

# The module, not the object: hot reload replaces REBUILDER.
from . import selective_refinement_rebuild as rebuild_module
from .types import Panel

# Tell the hot-reload watcher what to re-register when this file changes.
__lfs_panel_classes__ = ["SelectiveRefinementPanel"]
__lfs_panel_ids__ = ["lfs.selective_refinement"]


class SelectiveRefinementPanel(Panel):
    id = "lfs.selective_refinement"
    label = "selective_refinement.title"
    space = lf.ui.PanelSpace.MAIN_PANEL_TAB
    order = 22  # Directly after Training (20).
    template = "rmlui/selective_refinement.rml"
    height_mode = lf.ui.PanelHeightMode.FILL
    update_policy = "interval"
    update_interval_ms = 200

    def __init__(self):
        self._handle = None
        self._signature = None

    def on_bind_model(self, ctx):
        model = ctx.create_data_model("selective_refinement")
        if model is None:
            return
        model.bind_record_list("regions")
        model.bind_record_list("reports")
        model.bind_func("busy", lambda: self._rebuilder.busy)
        model.bind_func("dataset", lambda: self._rebuilder.dataset)
        model.bind_func("has_dataset", lambda: bool(self._rebuilder.dataset))
        model.bind_func("spare_status", self._spare_status)
        model.bind_func("can_refine", self._can_refine)
        model.bind_func("refine_status", self._refine_status)
        model.bind_func("has_refine_status", lambda: bool(self._refine_status()))
        model.bind_func("has_output", lambda: self._rebuilder.output is not None)
        model.bind("output_name", lambda: self._rebuilder.output_name,
                   lambda name: self._rebuilder.set_output_name(name))
        model.bind_func("has_frames", lambda: bool(self._rebuilder.frames))
        model.bind_func("frames_note", self._frames_note)
        model.bind_func("can_use_output", lambda: self._rebuilder.can_use_output)
        model.bind_event("add_region", lambda _handle, _event, _args: self._rebuilder.add_region())
        model.bind_event("remove_region", lambda _handle, _event, args: self._remove_region(args))
        model.bind_event("choose_dataset", lambda _handle, _event, _args: self._choose_dataset())
        model.bind_event("refine", lambda _handle, _event, _args: self._rebuilder.start())
        model.bind_event("view_frames", lambda _handle, _event, _args: self._rebuilder.view_frames())
        model.bind_event("load_output", lambda _handle, _event, _args: self._rebuilder.load_output())
        model.bind_event("use_output", lambda _handle, _event, _args: self._rebuilder.use_output())
        self._handle = model.get_handle()

    def on_mount(self, doc):
        self._signature = None

    def on_unmount(self, doc):
        # A refinement carries on while the panel is not shown.
        doc.remove_data_model("selective_refinement")
        self._handle = None

    def on_update(self, doc):
        rebuilder = self._rebuilder
        regions = self._region_records()
        reports = self._report_records()
        signature = (regions, reports, rebuilder.dataset, rebuilder.busy, self._spare_status(),
                     self._can_refine(), self._refine_status(), rebuilder.output, rebuilder.output_name,
                     bool(rebuilder.frames), rebuilder.can_use_output)
        if signature == self._signature:
            return False
        self._signature = signature
        if self._handle:
            self._handle.update_record_list("regions", [dict(record) for record in regions])
            self._handle.update_record_list("reports", [dict(record) for record in reports])
            self._handle.dirty_all()
        return True

    @property
    def _rebuilder(self):
        return rebuild_module.REBUILDER

    def _region_records(self):
        # Tuples of pairs, so that the signature in on_update can be compared.
        records = []
        for region in self._rebuilder.regions:
            x, y, z = (f"{edge:.2f}" for edge in rebuild_module.region_size(region))
            label = lf.ui.tr("selective_refinement.region_label").format(number=region["number"], x=x, y=y, z=z)
            records.append((("id", str(region["number"])), ("label", label)))
        return tuple(records)

    def _report_records(self):
        return tuple(
            (("text", lf.ui.tr(f"selective_refinement.region_{report['status']}").format(**report)),)
            for report in self._rebuilder.reports)

    def _spare_status(self):
        if not self._rebuilder.dataset:
            return lf.ui.tr("selective_refinement.no_dataset")
        if self._rebuilder.has_spare_frames:
            return lf.ui.tr("selective_refinement.spares_found")
        return lf.ui.tr("selective_refinement.spares_missing")

    def _can_refine(self):
        rebuilder = self._rebuilder
        return bool(rebuilder.regions) and rebuilder.has_spare_frames and not rebuilder.busy

    def _refine_status(self):
        key, values = self._rebuilder.message
        return lf.ui.tr(key).format(**values) if key else ""

    def _frames_note(self):
        rebuilder = self._rebuilder
        if not rebuilder.frames:
            return ""
        return lf.ui.tr("selective_refinement.frames_note").format(
            added=rebuilder.new_frames, reference=len(rebuilder.frames) - rebuilder.new_frames)

    def _remove_region(self, args):
        if args:
            self._rebuilder.remove_region(int(float(args[0])))

    def _choose_dataset(self):
        rebuilder = self._rebuilder
        if rebuilder.busy:
            return
        folder = lf.ui.open_folder_dialog(
            lf.ui.tr("selective_refinement.choose_dataset"),
            rebuilder.dataset or rebuild_module.training_dataset())
        if folder:
            rebuilder.set_dataset(folder)
