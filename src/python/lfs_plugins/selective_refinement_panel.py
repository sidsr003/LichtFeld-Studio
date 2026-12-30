# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Main-panel tab for selective refinement: record snapshots of defective areas."""

import lichtfeld as lf

# The module, not the object: hot reload replaces RECORDER.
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
        model.bind_func("folder", lambda: self._recorder.output_folder)
        model.bind_func("has_folder", lambda: bool(self._recorder.output_folder))
        model.bind_func("recording", lambda: self._recorder.is_recording)
        model.bind_func("can_record", self._can_record)
        model.bind_func("record_label", self._record_label)
        model.bind_func("status", self._status)
        model.bind_func("has_status", lambda: bool(self._status()))
        model.bind_func("has_error", lambda: bool(self._recorder.error))
        model.bind_event("choose_folder", lambda _handle, _event, _args: self._choose_folder())
        model.bind_event("toggle_record", lambda _handle, _event, _args: self._toggle_record())
        self._handle = model.get_handle()

    def on_mount(self, doc):
        self._signature = None

    def on_unmount(self, doc):
        # A recording carries on while the panel is not shown.
        doc.remove_data_model("selective_refinement")
        self._handle = None

    def on_update(self, doc):
        signature = (self._recorder.output_folder, self._recorder.is_recording,
                     self._can_record(), self._status())
        if signature == self._signature:
            return False
        self._signature = signature
        if self._handle:
            self._handle.dirty_all()
        return True

    @property
    def _recorder(self):
        return recorder_module.RECORDER

    def _can_record(self):
        recorder = self._recorder
        return recorder.is_recording or (bool(recorder.output_folder) and lf.has_scene())

    def _record_label(self):
        if self._recorder.is_recording:
            return lf.ui.tr("selective_refinement.stop")
        return lf.ui.tr("selective_refinement.record")

    def _status(self):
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
