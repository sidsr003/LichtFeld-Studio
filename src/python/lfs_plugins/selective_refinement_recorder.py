# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Saves snapshots of the viewport, with their camera poses, while the user looks around a defect.

Each recording gets its own folder holding the images and a ``cameras.json`` manifest, so that a
later step can render the same views again and map image regions back into the scene.
"""

import json
import math
import os
import threading
from datetime import datetime
from pathlib import Path

import lichtfeld as lf

CAPTURE_INTERVAL_S = 0.2
MAX_IMAGE_EDGE = 1920
# A snapshot is only taken once the view differs from the previous one by at least this much.
MIN_ROTATION_DEG = 2.0
MIN_TRANSLATION = 0.01
MIN_ZOOM_CHANGE = 0.01  # Relative change of field of view or orthographic scale.

MANIFEST_NAME = "cameras.json"
# Poses are stored exactly as the viewer reports them, which is what lf.render_view accepts.
COORDINATE_SYSTEM = (
    "LichtFeld viewer world. rotation is camera-to-world (row major), position is the camera "
    "centre. Camera axes: +X right, +Y up, +Z back. For dataset (COLMAP) coordinates use "
    "F*rotation*F and F*position with F = diag(1, -1, -1); this assumes the model has not been "
    "moved in the scene."
)


def snapshot_size(width, height):
    """Scale a viewport size down, if needed, so that its longer edge fits MAX_IMAGE_EDGE."""
    scale = min(1.0, MAX_IMAGE_EDGE / max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale))


def read_viewport_pose():
    """Return the current viewport camera, or None while there is no usable viewport."""
    view = lf.get_current_view()
    if view is None or view.width <= 0 or view.height <= 0:
        return None
    return {
        "rotation": view.rotation.cpu().tolist(),
        "position": view.translation.cpu().tolist(),
        "viewport_width": int(view.width),
        "viewport_height": int(view.height),
        "fov_y_degrees": float(view.fov_y),
        "orthographic": bool(view.orthographic),
        "ortho_scale": float(view.ortho_scale),
        # Tensors the renderer needs; left out of the manifest.
        "_view": view,
    }


def view_changed(previous, current):
    """Whether the camera has moved, turned or zoomed enough to be worth another snapshot."""
    if (previous["viewport_width"], previous["viewport_height"], previous["orthographic"]) != (
            current["viewport_width"], current["viewport_height"], current["orthographic"]):
        return True
    # The rotation between two poses has trace 1 + 2 cos(angle).
    trace = sum(a * b for row_a, row_b in zip(previous["rotation"], current["rotation"])
                for a, b in zip(row_a, row_b))
    angle = math.degrees(math.acos(max(-1.0, min(1.0, (trace - 1.0) / 2.0))))
    if angle >= MIN_ROTATION_DEG or math.dist(previous["position"], current["position"]) >= MIN_TRANSLATION:
        return True
    zoom = "ortho_scale" if current["orthographic"] else "fov_y_degrees"
    return abs(current[zoom] - previous[zoom]) > MIN_ZOOM_CHANGE * abs(previous[zoom])


class Recording:
    """The snapshots of one press of Record, written to their own folder."""

    def __init__(self, parent):
        stamp = datetime.now().strftime("recording_%Y%m%d_%H%M%S")
        self.folder = Path(parent) / stamp
        suffix = 1
        while self.folder.exists():
            suffix += 1
            self.folder = Path(parent) / f"{stamp}_{suffix}"
        self.folder.mkdir(parents=True)
        self.frames = []
        self._last_pose = None

    def capture(self, pose):
        """Render and save a snapshot of ``pose`` unless it matches the previous one."""
        if self._last_pose is not None and not view_changed(self._last_pose, pose):
            return False
        view = pose["_view"]
        width, height = snapshot_size(pose["viewport_width"], pose["viewport_height"])
        image = lf.render_view_u8(
            view.rotation, view.translation, width, height, pose["fov_y_degrees"],
            orthographic=pose["orthographic"], ortho_scale=pose["ortho_scale"],
            reference_height=pose["viewport_height"])
        if image is None:
            raise RuntimeError("the viewport could not be rendered")
        # JPEG rather than PNG: this runs on the UI thread and must not stall navigation.
        name = f"frame_{len(self.frames) + 1:04d}.jpg"
        lf.io.save_image(str(self.folder / name), image.to("float32") / 255.0, include_provenance=False)

        frame = {"file": name, "width": width, "height": height}
        frame.update((key, value) for key, value in pose.items() if not key.startswith("_"))
        self.frames.append(frame)
        self._last_pose = pose
        self._write_manifest()
        return True

    def _write_manifest(self):
        # Rewritten after every snapshot, so that a crash loses nothing already recorded.
        manifest = {"version": 1, "coordinate_system": COORDINATE_SYSTEM, "frames": self.frames}
        temporary = self.folder / (MANIFEST_NAME + ".tmp")
        temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(temporary, self.folder / MANIFEST_NAME)

    def discard_if_empty(self):
        if not self.frames:
            try:
                self.folder.rmdir()
            except OSError:
                lf.log.warn(f"Could not remove empty recording folder {self.folder}")


class Recorder:
    """Starts and stops recordings.

    Every method runs on the UI thread. A timer thread only asks the UI thread to take the next
    snapshot, so recording continues while another tab is in front.
    """

    def __init__(self):
        self.output_folder = ""
        self.recording = None
        self.last_recording = None
        self.error = ""
        self._stop_timer = None
        self._tick_pending = False

    @property
    def is_recording(self):
        return self.recording is not None

    def start(self):
        if self.is_recording or not self.output_folder or not lf.has_scene():
            return
        self.error = ""
        self.last_recording = None
        try:
            self.recording = Recording(self.output_folder)
        except OSError as error:
            self.error = str(error)
            return
        self._tick_pending = False
        self._stop_timer = threading.Event()
        self._capture()
        if self.is_recording:
            threading.Thread(target=self._run_timer, args=(self._stop_timer,),
                             name="selective-refinement-recorder", daemon=True).start()

    def stop(self):
        if not self.is_recording:
            return
        self._stop_timer.set()
        self.recording.discard_if_empty()
        self.last_recording = self.recording
        self.recording = None

    def _run_timer(self, stop_timer):
        while not stop_timer.wait(CAPTURE_INTERVAL_S):
            # Don't let requests pile up while the UI thread is busy.
            if self._tick_pending:
                continue
            self._tick_pending = True
            lf.ui.schedule_on_ui_thread(lambda: self._tick(stop_timer))
            # An idle viewer draws no frames, and scheduled work only runs during one.
            lf.ui.request_redraw()

    def _tick(self, stop_timer):
        self._tick_pending = False
        # A request may arrive after its recording was stopped.
        if not stop_timer.is_set():
            self._capture()

    def _capture(self):
        try:
            if not lf.has_scene():
                self.stop()
                return
            pose = read_viewport_pose()
            if pose is not None:
                self.recording.capture(pose)
        except Exception as error:
            lf.log.error(f"Selective refinement recording failed: {error}")
            self.error = str(error)
            self.stop()


RECORDER = Recorder()


def unregister():
    """Called by hot reload before this module is replaced."""
    RECORDER.stop()
