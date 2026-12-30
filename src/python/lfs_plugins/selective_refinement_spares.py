# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Saves extra video frames beside a dataset while the SLAM session still knows their poses."""

import shutil
import uuid
from pathlib import Path

import lichtfeld as lf

FOLDER = "refinement_frames"
FRAMES_PER_SECOND = 8.0  # The dataset itself takes about 2 by default.
ENABLED = True



def save_spare_frames(session, dataset, *, undistort=False, output_transform=None, cancel=None):
    """Export sharp frames into ``<dataset>/refinement_frames``. Failure never affects the dataset.

    Must run before the session releases its resources, which discards the camera poses.
    """
    if not ENABLED:
        return
    folder = Path(dataset) / FOLDER
    partial = folder.with_name(f"{FOLDER}.{uuid.uuid4().hex}.partial")
    try:
        shutil.rmtree(folder, ignore_errors=True)
        selection = {"enabled": True, "sharp_only": True, "spatial_select": False,
                     "target_export_fps": FRAMES_PER_SECOND}
        options = {"binary": True, "undistort": undistort}
        if output_transform is not None:
            options["output_transform"] = output_transform
        native_cancel = getattr(cancel, "native", None)
        if native_cancel is not None:
            options["cancel"] = native_cancel
        lf.log.info(f"Saving spare frames for selective refinement to {folder}")
        # Only the images and poses are used, so keep the exported point cloud tiny.
        session.export_colmap(str(partial), 1000, selection, **options)
        partial.rename(folder)
        lf.log.info(f"Spare frames saved to {folder}")
    except Exception as error:
        lf.log.warn(f"Could not save spare frames for selective refinement: {error}")
    finally:
        shutil.rmtree(partial, ignore_errors=True)
