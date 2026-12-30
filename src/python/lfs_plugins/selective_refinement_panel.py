# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Main-panel tab for selective refinement: rebuild parts of the point cloud, record snapshots."""

import lichtfeld as lf

# The modules, not the objects: hot reload replaces RECORDER and REBUILDER.
from . import selective_refinement_rebuild as rebuild_module
from . import selective_refinement_recorder as recorder_module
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

        # Point cloud rebuild.
        model.bind_record_list("regions")
        model.bind_record_list("reports")
        model.bind_func("has_regions", lambda: bool(self._rebuilder.regions))
        model.bind_func("busy", lambda: self._rebuilder.busy)
        model.bind_func("dataset", lambda: self._rebuilder.dataset)
        model.bind_func("has_dataset", lambda: bool(self._rebuilder.dataset))
        model.bind_func("can_rebuild", self._can_rebuild)
        model.bind_func("rebuild_status", self._rebuild_status)
        model.bind_func("has_rebuild_status", lambda: bool(self._rebuild_status()))
        model.bind_func("has_output", lambda: self._rebuilder.output is not None)
        model.bind_event("add_region", lambda _handle, _event, _args: self._rebuilder.add_region())
        model.bind_event("remove_region", lambda _handle, _event, args: self._remove_region(args))
        model.bind_event("choose_dataset", lambda _handle, _event, _args: self._choose_dataset())
        model.bind_event("rebuild", lambda _handle, _event, _args: self._rebuilder.start())
        model.bind_event("copy_command", lambda _handle, _event, _args: self._copy_command())

        # Snapshot recording.
        model.bind_func("folder", lambda: self._recorder.output_folder)
        model.bind_func("has_folder", lambda: bool(self._recorder.output_folder))
        model.bind_func("recording", lambda: self._recorder.is_recording)
        model.bind_func("can_record", self._can_record)
        model.bind_func("record_label", self._record_label)
        model.bind_func("status", self._record_status)
        model.bind_func("has_status", lambda: bool(self._record_status()))
        model.bind_func("has_error", lambda: bool(self._recorder.error))
        model.bind_event("choose_folder", lambda _handle, _event, _args: self._choose_folder())
        model.bind_event("toggle_record", lambda _handle, _event, _args: self._toggle_record())
        self._handle = model.get_handle()

    def on_mount(self, doc):
        self._signature = None

    def on_unmount(self, doc):
        # A rebuild or recording carries on while the panel is not shown.
        doc.remove_data_model("selective_refinement")
        self._handle = None

    def on_update(self, doc):
        rebuilder, recorder = self._rebuilder, self._recorder
        regions = self._region_records()
        reports = self._report_records()
        signature = (regions, reports, rebuilder.dataset, rebuilder.busy, self._can_rebuild(),
                     self._rebuild_status(), rebuilder.output, recorder.output_folder,
                     recorder.is_recording, self._can_record(), self._record_status())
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

    @property
    def _recorder(self):
        return recorder_module.RECORDER

    # Point cloud rebuild

    def _region_records(self):
        # Tuples of pairs, so that the signature in on_update can be compared.
        records = []
        for region in self._rebuilder.regions:
            x, y, z = (f"{edge:.2f}" for edge in rebuild_module.region_size(region))
            label = lf.ui.tr("selective_refinement.region_label").format(number=region["number"], x=x, y=y, z=z)
            records.append((("id", str(region["number"])), ("label", label)))
        return tuple(records)

    def _report_records(self):
        keys = {"rebuilt": "selective_refinement.region_rebuilt",
                "not_flat": "selective_refinement.region_not_flat",
                "empty": "selective_refinement.region_empty"}
        return tuple(
            (("text", lf.ui.tr(keys[report["status"]]).format(
                number=report["number"], removed=report["removed"], added=report["added"],
                percent=report["flat_percent"])),)
            for report in self._rebuilder.reports)

    def _can_rebuild(self):
        rebuilder = self._rebuilder
        return bool(rebuilder.regions and rebuilder.dataset) and not rebuilder.busy

    def _rebuild_status(self):
        key, values = self._rebuilder.message
        return lf.ui.tr(key).format(**values) if key else ""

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

    def _copy_command(self):
        command = self._rebuilder.retrain_command()
        if command:
            lf.ui.set_clipboard_text(command)
            lf.log.info(f"Retrain command: {command}")
            self._rebuilder.message = ("selective_refinement.copied", {})

    # Snapshot recording

    def _can_record(self):
        recorder = self._recorder
        return recorder.is_recording or (bool(recorder.output_folder) and lf.has_scene())

    def _record_label(self):
        if self._recorder.is_recording:
            return lf.ui.tr("selective_refinement.stop")
        return lf.ui.tr("selective_refinement.record")

    def _record_status(self):
        recorder = self._recorder
        if recorder.error:
            return lf.ui.tr("selective_refinement.failed").format(error=recorder.error)
        if recorder.is_recording:
            return lf.ui.tr("selective_refinement.recording").format(count=len(recorder.recording.frames))
        if not lf.has_scene():
            return lf.ui.tr("selective_refinement.no_scene")
        last = recorder.last_recording
        if last is None:
            return ""
        if not last.frames:
            return lf.ui.tr("selective_refinement.empty")
        return lf.ui.tr("selective_refinement.saved").format(count=len(last.frames), folder=last.folder)

    def _choose_folder(self):
        recorder = self._recorder
        if recorder.is_recording:
            return
        folder = lf.ui.open_folder_dialog(
            lf.ui.tr("selective_refinement.choose_folder"), recorder.output_folder)
        if folder:
            recorder.output_folder = folder
            recorder.error = ""

    def _toggle_record(self):
        if self._recorder.is_recording:
            self._recorder.stop()
        else:
            self._recorder.start()
