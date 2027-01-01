# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Capture Home: build one map of a house from several videos, one after another.

The first video is tracked as usual. Each further video continues the camera path from a moment
of an earlier one, chosen by the user or searched for, and its first frames are located against
what was seen there.
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

import lichtfeld as lf

from .panels import panel_class
from .types import Panel

__lfs_panel_classes__ = ["CaptureHomePanel"]
__lfs_panel_ids__ = ["lfs.capture_home"]

MAX_THUMBNAILS = 150  # long videos are sampled
LATE_JOIN_SECONDS = 2.0  # a video located later than this says so: what came before is not in the map
FINAL_REFINE_SECONDS = 120.0
_CLOUD_INTERVAL_S = 1.0
# The frames the Capture tab puts in a dataset by default: sharp, well spread, about 2 per second.
DATASET_FRAMES = {"enabled": True, "sharp_only": True, "min_sharpness_ratio": 0.8, "spatial_select": True,
                  "max_overlap_pct": 70.0, "target_max_frames": 0, "target_export_fps": 2.0}


def clock(seconds):
    minutes, seconds = divmod(max(0.0, seconds), 60.0)
    return f"{int(minutes)}:{seconds:04.1f}"


@lru_cache(maxsize=4096)  # asked for again on every refresh
def thumbnail_style(path):
    try:
        status = os.stat(path)
    except OSError:
        return ""
    source = (f"preview://kind=image&thumb=256&rev={status.st_size}-{status.st_mtime_ns}"
              f"&path={quote(path, safe='/:._-~')}")
    return f"decorator: image({source} contain center);"


class HouseModel:
    """The tab's state, independent of the user interface."""

    def __init__(self):
        self._executor = None
        self.session = None
        self.publisher = None
        self.first_video = ""
        self.dense = True
        self.refine = True  # as for a single video
        self.reset()

    def reset(self):
        """Ends any session and forgets its house."""
        if self.session is not None:
            self.session.stop()
        self._remove_cloud()
        thumbnail_style.cache_clear()  # a new run reuses file names
        self.session = None
        self.publisher = None
        self.snapshot = {}
        self.revision = None
        self.next_cloud = 0.0
        self.videos = []
        self.parent = None
        self.moment = None  # keyframe index in the parent video
        self.next_video = ""
        self.requested_round = None
        self.export = None
        self.dataset = None
        self.opening = False  # the exported dataset is loading
        self.error = ""

    @property
    def phase(self):
        """One of idle, tracking, waiting, finishing, finished, failed."""
        if self.session is None:
            return "idle"
        phase = self.snapshot.get("phase", "")
        if phase == "finished":
            return "finished"
        if phase in ("stopped", "error"):
            return "failed"
        if phase in ("refining", "colorizing"):
            return "finishing"
        house = self.snapshot.get("house")
        if house and house["waiting"] and (self.requested_round is None or house["round"] > self.requested_round):
            return "waiting"
        return "tracking"

    def start(self):
        if self.session is not None or not self.first_video:
            return
        kwargs = {"house": True, "fps": 30.0, "realtime": False, "save_camera_images": True,
                  "color_transform": "auto",  # HDR and log footage, converted as in Capture
                  "no_dense": not self.dense, "bulk_publish_interval": 1.0,
                  "final_sparse_ba_budget_seconds": FINAL_REFINE_SECONDS if self.refine else 0.0}
        try:
            session = lf.slam.Session()
            session.start(self.first_video, **kwargs)
        except Exception as error:
            self.error = str(error)
            return
        self.error = ""
        self.session = session
        self.publisher = lf.slam.ScenePublisher()
        self.publisher.set_transient(True)

    def poll(self):
        if self.session is None:
            return
        state = self.session.snapshot(self.revision if self.revision is not None else 2**64 - 1)
        if state is not None:
            self.revision = state["revision"]
            state.pop("preview", None)
            self.snapshot = state
            house = state.get("house")
            if house:
                self.videos = house["videos"]
            if self.phase == "waiting":
                self.requested_round = None
        self._show_cloud(state is not None)
        self._finish_export()
        self._finish_opening()

    def _show_cloud(self, changed):
        if self.dataset is not None:
            return  # the exported dataset replaces the live preview, which must not be drawn over it
        now = time.monotonic()
        full = now >= self.next_cloud or (changed and self.phase in ("waiting", "finished"))
        if full:
            self.next_cloud = now + _CLOUD_INTERVAL_S
        if not self.publisher.publish(self.session, full):
            return
        settings = lf.get_render_settings()
        if settings is not None:
            settings.point_cloud_mode = True
            settings.show_camera_frustums = True
            settings.camera_frustum_scale = 0.045
            settings.voxel_size = 0.0015

    def _remove_cloud(self):
        scene = lf.get_scene() if self.publisher is not None else None
        if scene is not None and self.publisher.name and scene.get_node(self.publisher.name) is not None:
            scene.remove_node(self.publisher.name)

    def joined(self, index):
        return 0 <= index < len(self.videos) and bool(self.videos[index]["keyframes"])

    def pick_video(self, index):
        """Chooses the video to start from. Picking it again goes back to searching."""
        if self.joined(index):
            self.parent, self.moment = None if index == self.parent else index, None

    def pick_moment(self, index):
        if self.parent is not None and 0 <= index < len(self.videos[self.parent]["keyframes"]):
            self.moment = index

    def thumbnails(self):
        """Keyframe indices offered as starting moments."""
        if self.parent is None:
            return []
        count = len(self.videos[self.parent]["keyframes"])
        if count <= MAX_THUMBNAILS:
            return list(range(count))
        return sorted({round(i * (count - 1) / (MAX_THUMBNAILS - 1)) for i in range(MAX_THUMBNAILS)})

    def moment_seconds(self):
        if self.parent is None or self.moment is None:
            return None
        return self.videos[self.parent]["keyframes"][self.moment][0]

    def can_add(self):
        # Without a video picked, the start is searched for. With one, its moment is still needed.
        return (self.phase == "waiting" and bool(self.next_video) and (self.parent is None or self.moment is not None)
                and any(self.joined(i) for i in range(len(self.videos))))

    def add_room(self):
        if not self.can_add():
            return
        start = () if self.parent is None else (self.parent, self.moment_seconds())
        try:
            self.session.add_house_room(self.next_video, *start)
        except Exception as error:
            self.error = str(error)
            return
        self.requested_round = self.snapshot["house"]["round"]
        self.parent = self.moment = None
        self.next_video = ""
        self.error = ""

    def finish(self):
        if self.phase != "waiting":
            return
        try:
            self.session.finish_house()
        except Exception as error:
            self.error = str(error)
            return
        self.requested_round = self.snapshot["house"]["round"]

    def export_dataset(self, folder):
        """Writes a dataset into a new folder inside `folder`, then opens it."""
        if self.phase != "finished" or self.export is not None or not folder:
            return
        base = f"{Path(self.first_video).stem}_house"
        destination, number = Path(folder) / base, 2
        while destination.exists():
            destination, number = Path(folder) / f"{base}_{number}", number + 1
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="capture-home")
        self.error = ""
        self.dataset = destination
        self.export = self._executor.submit(
            self.session.export_colmap, str(destination), 4000000, DATASET_FRAMES,
            output_transform=self.publisher.dataset_output_transform())
        self.export.add_done_callback(lambda _: lf.ui.request_redraw())

    def _finish_export(self):
        if self.export is None or not self.export.done():
            return
        export, self.export = self.export, None
        try:
            export.result()
            settings = lf.get_render_settings()
            if settings is not None:
                settings.point_cloud_mode = False
            # The training settings the Capture tab applies, set before loading reads them.
            params = lf.optimization_params()
            if params and params.has_params():
                masks = self.dataset / "masks"
                params.mask_mode = (lf.MaskMode.IGNORE if masks.is_dir() and any(masks.iterdir())
                                    else lf.MaskMode.NONE)
                params.gut = False
                params.undistort = False
                params.pose_opt = True
            lf.load_file(str(self.dataset), is_dataset=True, min_track_length=0,
                         discard_changes=True, preserve_view=True)
            self.opening = True
        except Exception as error:
            self.dataset = None
            self.error = str(error)

    def _finish_opening(self):
        """Settings that depend on the loaded cameras, once the dataset is in the scene."""
        if not self.opening or Path(lf.dataset_params().data_path) != self.dataset:
            return
        scene = lf.get_scene()
        if scene is None or not scene.get_active_cameras():
            return
        self.opening = False
        params = lf.optimization_params()
        if params and params.has_params():
            params.undistort = scene.has_active_distorted_cameras() and scene.can_undistort_active_cameras()
            if hasattr(params, "clear_auto_schedule_manual_override_and_reconcile"):
                params.clear_auto_schedule_manual_override_and_reconcile()


MODEL = HouseModel()


@panel_class("capture_home")
class CaptureHomePanel(Panel):
    def __init__(self):
        self._handle = None
        self._signature = None

    def on_bind_model(self, ctx):
        model = ctx.create_data_model("capture_home")
        if model is None:
            return
        model.bind_record_list("videos")
        model.bind_record_list("moments")
        for flag in ("is_idle", "is_tracking", "is_waiting", "is_finishing", "is_finished", "is_failed"):
            model.bind_func(flag, lambda phase=flag[3:]: MODEL.phase == phase)
        model.bind_func("first_video", lambda: Path(MODEL.first_video).name)
        model.bind_func("can_start", lambda: bool(MODEL.first_video))
        model.bind_func("dense", lambda: MODEL.dense)
        model.bind_func("refine", lambda: MODEL.refine)
        model.bind_func("has_videos", lambda: bool(MODEL.videos))
        model.bind_func("choosing_moment", lambda: MODEL.phase == "waiting" and MODEL.parent is not None)
        model.bind_func("moment_text", self._moment_text)
        model.bind_func("next_video", lambda: Path(MODEL.next_video).name)
        model.bind_func("can_add", lambda: MODEL.can_add())
        model.bind_func("status", self._status)
        model.bind_func("error", self._error)
        model.bind_func("has_error", lambda: bool(self._error()))
        model.bind_func("can_export", lambda: MODEL.export is None)

        events = {
            "browse_first": self._browse_first,
            "browse_next": self._browse_next,
            "toggle_dense": lambda: setattr(MODEL, "dense", not MODEL.dense),
            "toggle_refine": lambda: setattr(MODEL, "refine", not MODEL.refine),
            "start": MODEL.start,
            "add_room": MODEL.add_room,
            "finish": MODEL.finish,
            "export": lambda: MODEL.export_dataset(lf.ui.open_folder_dialog()),
            "discard": MODEL.reset,
        }
        for name, action in events.items():
            model.bind_event(name, lambda _h, _e, _a, action=action: self._do(action))
        model.bind_event("pick_video", lambda _h, _e, args: self._pick(MODEL.pick_video, args))
        model.bind_event("pick_moment", lambda _h, _e, args: self._pick(MODEL.pick_moment, args))
        self._handle = model.get_handle()

    def on_mount(self, doc):
        self._signature = None

    def on_unmount(self, doc):
        doc.remove_data_model("capture_home")
        self._handle = None

    def on_update(self, doc):
        MODEL.poll()
        return self._refresh()

    def _browse_first(self):
        path = lf.ui.open_video_file_dialog()
        if path:
            MODEL.first_video = str(path)

    def _browse_next(self):
        path = lf.ui.open_video_file_dialog()
        if path:
            MODEL.next_video = str(path)

    def _do(self, action):
        action()
        self._refresh()

    def _pick(self, action, args):
        if args:
            action(int(float(args[0])))
            self._refresh()

    def _refresh(self):
        videos, moments = self._videos(), self._moments()
        signature = (videos, moments, MODEL.phase, MODEL.first_video, MODEL.next_video, MODEL.dense,
                     MODEL.refine, MODEL.parent, MODEL.moment, MODEL.export is None, self._status(), self._error())
        if signature == self._signature:
            return False
        self._signature = signature
        if self._handle:
            self._handle.update_record_list("videos", videos)
            self._handle.update_record_list("moments", moments)
            self._handle.dirty_all()
        return True

    def _videos(self):
        records = []
        for index, video in enumerate(MODEL.videos):
            count = len(video["keyframes"])
            # The video being processed has no views listed yet.
            processing = (not count and index == len(MODEL.videos) - 1
                          and MODEL.phase in ("tracking", "finishing"))
            classes = "ch-video"
            if count:
                detail = lf.ui.tr("capture_home.views").format(count=count)
            elif processing:
                detail = lf.ui.tr("capture_home.processing")
            else:
                detail = lf.ui.tr("capture_home.not_connected")
                classes += " ch-video--failed"
            if index == MODEL.parent:
                classes += " ch-video--selected"
            join = self._join_text(video) if count or processing else ""
            records.append({"index": str(index), "name": f"{index + 1}. {Path(video['path']).name}",
                            "detail": detail, "join": join, "cls": classes})
        return records

    def _join_text(self, video):
        """Where the video was found to continue the map."""
        if not video.get("join"):
            return ""
        number, seconds, own_seconds = video["join"]
        text = lf.ui.tr("capture_home.joined").format(number=number + 1, time=clock(seconds))
        if own_seconds >= LATE_JOIN_SECONDS:
            text += " " + lf.ui.tr("capture_home.joined_late").format(time=clock(own_seconds))
        return text

    def _moments(self):
        if MODEL.phase != "waiting" or MODEL.parent is None:
            return []
        video = MODEL.videos[MODEL.parent]
        records = []
        for index in MODEL.thumbnails():
            seconds, path = video["keyframes"][index]
            style = thumbnail_style(path)
            if video["rotation"]:
                style += f" transform: rotate({video['rotation']}deg);"
            records.append({"index": str(index), "time": clock(seconds), "style": style,
                            "cls": "ch-moment ch-moment--selected" if index == MODEL.moment else "ch-moment"})
        return records

    def _moment_text(self):
        if MODEL.parent is None:
            return lf.ui.tr("capture_home.automatic") if MODEL.next_video else ""
        seconds = MODEL.moment_seconds()
        return "" if seconds is None else lf.ui.tr("capture_home.starts_at").format(
            number=MODEL.parent + 1, time=clock(seconds))

    def _status(self):
        if MODEL.export is not None:
            return lf.ui.tr("capture_home.exporting")
        if MODEL.phase == "finished" and MODEL.dataset:
            return lf.ui.tr("capture_home.exported").format(path=MODEL.dataset)
        return str(MODEL.snapshot.get("message", "")) if MODEL.phase != "idle" else ""

    def _error(self):
        house = MODEL.snapshot.get("house")
        if MODEL.error:
            return MODEL.error
        if MODEL.phase == "waiting" and house["error"]:
            return lf.ui.tr("capture_home.cannot_open").format(error=house["error"])
        if MODEL.phase == "waiting" and MODEL.videos and not MODEL.videos[-1]["keyframes"]:
            return lf.ui.tr("capture_home.last_not_connected")
        if MODEL.phase == "failed":
            return str(MODEL.snapshot.get("error", ""))
        # A source that is not an ordinary video is tracked without ever waiting for another.
        if MODEL.phase == "finished" and not house:
            return lf.ui.tr("capture_home.unsupported")
        return ""
