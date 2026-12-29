#!/usr/bin/env python3
"""
RTSP Camera Grid Viewer
-----------------------
A desktop app to configure RTSP cameras and watch them on a grid.

Requirements:
    pip install PySide6 opencv-python

Run:
    python rtsp_grid_viewer.py

Features
  * Add / edit / remove / reorder cameras (drag in the sidebar), enable/disable with a checkbox
  * Optional username/password fields (injected into the URL, URL-encoded)
  * TCP or UDP RTSP transport per camera, rotation, connection test
  * Grid layouts: Auto, 1x1 ... 5x5, with paging when cameras exceed the grid
  * Double-click a tile for single view, double-click / Esc to return
  * Auto-reconnect with back-off, per-tile FPS and status
  * Snapshots (full resolution) of one or all cameras
  * Only cameras on the current page are streamed (saves CPU / bandwidth)
  * Config saved to ~/.rtsp_grid_viewer.json

Sources can also be a local video file path or a webcam index (e.g. "0") for testing.
"""

from __future__ import annotations

import ipaddress
import json
import re
import socket
import math
import os
import sys
import threading
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")   # must be set before importing cv2
import cv2  # noqa: E402
import numpy as np  # noqa: E402
try:
    import onnxruntime as ort
except ImportError:
    ort = None
from PySide6.QtCore import QObject, QPoint, QPointF, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QFont, QImage, QKeySequence, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QDoubleSpinBox, QGroupBox,
    QHeaderView, QPlainTextEdit, QProgressBar, QSlider, QTableWidget, QTableWidgetItem,
    QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QFrame, QGridLayout,
    QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMenu,
    QMessageBox, QPushButton, QSizePolicy, QSpinBox, QSplitter, QStatusBar, QTabWidget,
    QToolBar, QVBoxLayout, QWidget,
)

APP_NAME = "RTSP Camera Grid"
CONFIG_PATH = Path.home() / ".rtsp_grid_viewer.json"
DEFAULT_SNAPSHOT_DIR = str(Path.home() / "Pictures" / "rtsp_snapshots")
IDLE_READ_TIMEOUT_MS = 60_000     # how long a quiet camera may send nothing before we reconnect

HERE = Path(__file__).resolve().parent
CLIP_MODEL_PATH = HERE / "container_clip.onnx"
CLIP_TEXT_PATH = HERE / "container_text.npy"
DETECTIONS_DIR = HERE / "detections"
IGNORE_AREAS_PATH = CONFIG_PATH.with_name(".rtsp_grid_viewer_ignore_areas.json")
EMPTY_LANE_DIR = CONFIG_PATH.with_name(".rtsp_grid_viewer_empty_lanes")   # <camera id>_<time>.png
LANE_THRESH = 0.5            # empty lanes tested at 0.0-0.3, arrivals at 0.8 and up
MAX_EMPTY_LANES = 6          # pictures kept per camera (day, night, rain...)
CLIP_N_POS = 3
CLIP_THRESH = 0.3
CLIP_CONFIRM = 2
CLIP_COOLDOWN = 5.0
CLIP_INTERVAL = 0.2      # minimum pause between checks of one camera
CLIP_THREADS = 2         # CPU threads for the model; the rest stay free for video decoding
# Scene-change gate: the model is skipped while the picture has not changed since its last run.
CLIP_CHANGE_LEVEL = 8        # grey levels (0-255) a thumbnail pixel must move to count as changed
CLIP_CHANGE_RATIO = 0.005    # share of changed pixels that triggers a check; lower = more sensitive
CLIP_RECHECK = 10.0          # run the model at least this often (s), even on a still scene
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)

LAYOUTS = {
    "Auto": None,
    "1 × 1": (1, 1),
    "2 × 2": (2, 2),
    "3 × 3": (3, 3),
    "4 × 4": (4, 4),
    "5 × 5": (5, 5),
    "2 × 3": (2, 3),
    "3 × 4": (3, 4),
}

# Common URL templates. Replace <ip> with the camera address.
URL_PRESETS = {
    "— Quick fill —": "",
    "System Camera (Webcam 0)": "0",
    "Hikvision (main)": "rtsp://<ip>:554/Streaming/Channels/101",
    "Hikvision (sub)": "rtsp://<ip>:554/Streaming/Channels/102",
    "Prama (main)": "rtsp://<ip>:554/Streaming/Channels/101",
    "Prama (sub)": "rtsp://<ip>:554/Streaming/Channels/102",
    "Dahua / Amcrest (main)": "rtsp://<ip>:554/cam/realmonitor?channel=1&subtype=0",
    "Dahua / Amcrest (sub)": "rtsp://<ip>:554/cam/realmonitor?channel=1&subtype=1",
    "Reolink (main)": "rtsp://<ip>:554/h264Preview_01_main",
    "Reolink (sub)": "rtsp://<ip>:554/h264Preview_01_sub",
    "TP-Link Tapo (stream1)": "rtsp://<ip>:554/stream1",
    "GeoVision (main, 8554)": "rtsp://<ip>:8554/CH001.sdp",
    "GeoVision (sub, 8554)": "rtsp://<ip>:8554/CH002.sdp",
    "GeoVision (main, 554)": "rtsp://<ip>:554/CH001.sdp",
    "GeoVision (newer, profile1)": "rtsp://<ip>:554/profile1",
    "Axis": "rtsp://<ip>/axis-media/media.amp",
    "Uniview": "rtsp://<ip>:554/unicast/c1/s0/live",
    "Generic ONVIF": "rtsp://<ip>:554/onvif1",
}


# --------------------------------------------------------------------------- model

@dataclass
class Camera:
    name: str
    url: str
    username: str = ""
    password: str = ""
    transport: str = "tcp"        # "tcp" | "udp"
    rotation: int = 0             # 0 / 90 / 180 / 270
    enabled: bool = True
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    ignore_areas: list[list[dict[str, float]]] = field(default_factory=list)
    detect_areas: list[list[dict[str, float]]] = field(default_factory=list)
    detection_threshold: float = CLIP_THRESH
    lane_threshold: float = LANE_THRESH      # used once the camera has empty-lane pictures

    def source(self):
        """Value to hand to cv2.VideoCapture."""
        u = self.url.strip()
        if u.isdigit():                      # webcam index
            return int(u)
        return inject_credentials(u, self.username, self.password)

    def display_url(self) -> str:
        return mask_password(str(self.source()))


@dataclass
class Settings:
    layout: str = "Auto"
    max_fps: int = 15
    keep_aspect: bool = True
    show_overlay: bool = True
    snapshot_dir: str = DEFAULT_SNAPSHOT_DIR
    show_sidebar: bool = True
    min_detect_fps: int = 5       # detect only above this rate; idle motion cameras send broken frames
    default_cam_added: bool = False


def inject_credentials(url: str, user: str, pwd: str) -> str:
    if not user:
        return url
    parts = urlsplit(url)
    if parts.scheme.lower() not in ("rtsp", "rtsps", "http", "https") or not parts.netloc:
        return url
    if "@" in parts.netloc:                 # URL already carries credentials
        return url
    cred = quote(user, safe="")
    if pwd:
        cred += ":" + quote(pwd, safe="")
    return urlunsplit(parts._replace(netloc=f"{cred}@{parts.netloc}"))


def mask_password(url: str) -> str:
    try:
        parts = urlsplit(url)
        if parts.password:
            netloc = parts.netloc.replace(":" + parts.password + "@", ":•••••@")
            return urlunsplit(parts._replace(netloc=netloc))
    except ValueError:
        pass
    return url


def _normalize_ignore_areas(raw) -> list[list[dict[str, float]]]:
    shapes: list[list[dict[str, float]]] = []
    if not isinstance(raw, list):
        return shapes
    for shape in raw:
        if not isinstance(shape, list):
            continue
        pts: list[dict[str, float]] = []
        for pt in shape:
            if isinstance(pt, dict) and "x" in pt and "y" in pt:
                try:
                    x = min(1.0, max(0.0, float(pt["x"])))
                    y = min(1.0, max(0.0, float(pt["y"])))
                    pts.append({"x": round(x, 4), "y": round(y, 4)})
                except (TypeError, ValueError):
                    pass
        if len(pts) >= 3:
            shapes.append(pts)
    return shapes


def load_config():
    extra_ignores: dict[str, list] = {}
    extra_detects: dict[str, list] = {}
    if IGNORE_AREAS_PATH.exists():
        try:
            idata = json.loads(IGNORE_AREAS_PATH.read_text(encoding="utf-8"))
            for cid, entry in idata.get("cameras", {}).items():
                if isinstance(entry, dict):
                    if "ignore_areas" in entry:
                        extra_ignores[cid] = _normalize_ignore_areas(entry["ignore_areas"])
                    if "detect_areas" in entry:
                        extra_detects[cid] = _normalize_ignore_areas(entry["detect_areas"])
        except Exception:
            pass
    if CONFIG_PATH.exists():
        try:
            data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            s_fields = Settings.__dataclass_fields__
            c_fields = Camera.__dataclass_fields__
            settings = Settings(**{k: v for k, v in data.get("settings", {}).items() if k in s_fields})
            cams = []
            for raw_c in data.get("cameras", []):
                c_dict = {k: v for k, v in raw_c.items() if k in c_fields}
                if "ignore_areas" in c_dict:
                    c_dict["ignore_areas"] = _normalize_ignore_areas(c_dict["ignore_areas"])
                elif c_dict.get("id") in extra_ignores:
                    c_dict["ignore_areas"] = extra_ignores[c_dict["id"]]
                if "detect_areas" in c_dict:
                    c_dict["detect_areas"] = _normalize_ignore_areas(c_dict["detect_areas"])
                elif c_dict.get("id") in extra_detects:
                    c_dict["detect_areas"] = extra_detects[c_dict["id"]]
                if "detection_threshold" in c_dict:
                    try:
                        c_dict["detection_threshold"] = round(min(1.0, max(0.05, float(c_dict["detection_threshold"]))), 2)
                    except (TypeError, ValueError):
                        c_dict["detection_threshold"] = CLIP_THRESH
                cams.append(Camera(**c_dict))
            return settings, cams
        except Exception as exc:  # corrupted config: keep a backup and start fresh
            backup = CONFIG_PATH.with_suffix(".broken.json")
            CONFIG_PATH.replace(backup)
            print(f"Config unreadable ({exc}); moved to {backup}", file=sys.stderr)
    return Settings(), []


def save_ignore_areas(cams: list[Camera]):
    data = {
        "cameras": {
            c.id: {
                "name": c.name,
                "ignore_areas": c.ignore_areas,
                "detect_areas": c.detect_areas,
            }
            for c in cams
            if c.ignore_areas or c.detect_areas
        }
    }
    tmp = IGNORE_AREAS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(IGNORE_AREAS_PATH)


def save_config(settings: Settings, cams: list[Camera]):
    data = {"settings": asdict(settings), "cameras": [asdict(c) for c in cams]}
    tmp = CONFIG_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(CONFIG_PATH)
    try:
        os.chmod(CONFIG_PATH, 0o600)        # passwords are stored in this file
    except OSError:
        pass
    try:
        save_ignore_areas(cams)
    except OSError as exc:
        print(f"Could not save ignore areas ({exc})", file=sys.stderr)


# --------------------------------------------------------------------------- capture

class _TransportGate:
    """
    OpenCV's FFmpeg backend reads RTSP options from a process-wide env variable
    at open time. This gate lets any number of opens with the SAME transport run
    in parallel, while opens with a different transport wait their turn.
    """

    def __init__(self):
        self._cv = threading.Condition()
        self._active = None
        self._count = 0

    def acquire(self, transport: str):
        with self._cv:
            while self._count and self._active != transport:
                self._cv.wait()
            self._active = transport
            self._count += 1
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"rtsp_transport;{transport}"

    def release(self):
        with self._cv:
            self._count -= 1
            if not self._count:
                self._active = None
            self._cv.notify_all()


_gate = _TransportGate()


def open_capture(source, transport: str = "tcp", timeout_ms: int = 8000):
    if isinstance(source, int):
        if os.name == "nt" and hasattr(cv2, "CAP_DSHOW"):
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap
            cap.release()
        return cv2.VideoCapture(source)
    params = []
    # Read timeout is long on purpose: cameras with "smart stream" / low-bitrate-when-idle
    # send almost no frames on a static scene. A short timeout would drop and reconnect
    # them, and every reconnect shows grey smear until the next keyframe arrives.
    for name, ms in (("CAP_PROP_OPEN_TIMEOUT_MSEC", timeout_ms),
                     ("CAP_PROP_READ_TIMEOUT_MSEC", max(timeout_ms, IDLE_READ_TIMEOUT_MS))):
        if hasattr(cv2, name):
            params += [getattr(cv2, name), ms]
    if hasattr(cv2, "CAP_PROP_HW_ACCELERATION"):    # GPU decode; OpenCV falls back to CPU if unavailable
        params += [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY]
    _gate.acquire(transport)
    try:
        try:
            cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG, params)
        except Exception:
            cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    finally:
        _gate.release()
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    return cap


def is_live_source(source) -> bool:
    if isinstance(source, int):
        return True
    return "://" in str(source)


ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


class StreamSignals(QObject):
    frame = Signal(QImage)
    state = Signal(str, str)     # state ("connecting" | "live" | "error" | "stopped"), message
    fps = Signal(float)


class StreamWorker:
    """Reads one camera in a daemon thread and emits downscaled QImages."""

    MAX_READ_FAILS = 25

    def __init__(self, cam: Camera, max_fps: int):
        self.cam = cam
        self.max_fps = max(1, max_fps)
        self.signals = StreamSignals()
        self.last_frame = None          # full-resolution BGR frame (for snapshots)
        self._frame_seq = 0
        self.fps = 0.0                  # frames received per second, over the last second or more
        self._target = (640, 360)
        self.ui_busy = False            # a frame is queued for the GUI and not shown yet
        self._running = False
        self._lock = threading.Lock()
        self._thread = None

    # --- control
    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._run, name=f"cam-{self.cam.name}", daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    def set_target_size(self, w: int, h: int):
        self._target = (max(1, w), max(1, h))

    def snapshot(self):
        with self._lock:
            return None if self.last_frame is None else self.last_frame.copy()

    def latest_frame(self):
        with self._lock:
            if self.last_frame is None:
                return None, self._frame_seq
            # no copy: the capture loop replaces this array, it never writes into it
            return self.last_frame, self._frame_seq

    # --- helpers
    def _emit(self, sig, *args):
        if not self._running:
            return
        try:
            getattr(self.signals, sig).emit(*args)
        except RuntimeError:            # receiver already deleted
            self._running = False

    def _sleep(self, seconds: float):
        end = time.monotonic() + seconds
        while self._running and time.monotonic() < end:
            time.sleep(0.1)

    def _to_qimage(self, frame):
        tw, th = self._target
        h, w = frame.shape[:2]
        scale = min(tw / w, th / h, 1.0)
        if scale < 0.98:
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()

    # --- thread body
    def _run(self):
        source = self.cam.source()
        live = is_live_source(source)
        backoff = 1.0
        while self._running:
            self._emit("state", "connecting", "Connecting…")
            cap = open_capture(source, self.cam.transport)
            if not self._running:
                cap.release()
                break
            if not cap.isOpened():
                cap.release()
                self._emit("state", "error", f"Cannot open stream\nretrying in {int(backoff)}s")
                self._sleep(backoff)
                backoff = min(backoff * 2, 30)
                continue

            backoff = 1.0
            self._emit("state", "live", "")
            file_fps = cap.get(cv2.CAP_PROP_FPS) if not live else 0
            frame_period = 1.0 / file_fps if file_fps and file_fps > 0 else 1 / 25
            fails, frames, last_emit = 0, 0, 0.0
            t0 = time.monotonic()

            while self._running:
                loop_start = time.monotonic()
                # grab() decodes (needed to keep the stream in sync); retrieve() does the costly
                # YUV->BGR conversion, so only do it for frames we actually display.
                ok = cap.grab()
                if not ok and not live:                # local file: loop it
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok = cap.grab()
                if not ok:
                    fails += 1
                    if fails >= self.MAX_READ_FAILS:
                        break
                    time.sleep(0.04)
                    continue
                fails = 0

                frames += 1
                now = time.monotonic()
                if now - t0 >= 1.0:
                    self.fps = frames / (now - t0)
                    self._emit("fps", self.fps)
                    frames, t0 = 0, now

                if now - last_emit >= 1.0 / self.max_fps:
                    ok, frame = cap.retrieve()
                    if ok and frame is not None:
                        last_emit = now
                        if self.cam.rotation in ROTATIONS:
                            frame = cv2.rotate(frame, ROTATIONS[self.cam.rotation])
                        with self._lock:
                            self.last_frame = frame    # snapshots: at most 1/max_fps old
                            self._frame_seq += 1
                        if not self.ui_busy:       # slow GUI: drop frames, don't queue them up
                            self.ui_busy = True
                            self._emit("frame", self._to_qimage(frame))

                if not live:                           # play files in real time
                    delay = frame_period - (time.monotonic() - loop_start)
                    if delay > 0:
                        time.sleep(delay)

            cap.release()
            self.fps = 0.0
            if self._running:
                self._emit("fps", 0.0)
                self._emit("state", "error", "Stream lost\nreconnecting…")
                self._sleep(backoff)
                backoff = min(backoff * 2, 30)


# --------------------------------------------------------------------------- CLIP container detector

def _clip_prep(img):
    """CLIP preprocessing: shortest side -> 224 (bicubic), centre crop, normalise."""
    h, w = img.shape[:2]
    s = 224 / min(h, w)
    img = cv2.resize(img, (max(224, round(w * s)), max(224, round(h * s))), interpolation=cv2.INTER_CUBIC)
    h, w = img.shape[:2]
    y, x = (h - 224) // 2, (w - 224) // 2
    img = cv2.cvtColor(img[y:y + 224, x:x + 224], cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    return ((img - CLIP_MEAN) / CLIP_STD).transpose(2, 0, 1)


def active_mask(shape, ignore_areas, detect_areas) -> np.ndarray:
    """255 where detection should look: inside detect areas (or everywhere), minus ignore areas."""
    h, w = shape[:2]
    keep = np.full((h, w), 0 if detect_areas else 255, dtype=np.uint8)
    for shapes, value in ((detect_areas, 255), (ignore_areas, 0)):
        for poly in shapes:
            if len(poly) >= 3:
                cv2.fillPoly(keep, [_poly_points(poly, w, h)], value)
    return keep


def _poly_points(shape, w: int, h: int) -> np.ndarray:
    return np.array(
        [[min(w - 1, max(0, int(round(pt["x"] * w)))),
          min(h - 1, max(0, int(round(pt["y"] * h))))] for pt in shape],
        dtype=np.int32,
    )


def apply_detection_masks(
    frame,
    ignore_areas: list[list[dict[str, float]]],
    detect_areas: list[list[dict[str, float]]],
):
    """
    Prepare a copy of `frame` for container detection:
      - When `detect_areas` is non-empty, only keep pixels inside those polygons
        (cropped to their bounding box so CLIP focuses on the selected zone).
      - Exclude pixels inside `ignore_areas`.
    Returns None if no active pixels remain.
    """
    if not ignore_areas and not detect_areas:
        return frame
    h, w = frame.shape[:2]
    if h == 0 or w == 0:
        return None
    keep = active_mask((h, w), ignore_areas, detect_areas)
    x, y, bw, bh = cv2.boundingRect(keep)
    if bw == 0 or bh == 0:
        return None
    zone = np.s_[y:y + bh, x:x + bw]
    return cv2.bitwise_and(frame[zone], frame[zone], mask=keep[zone])


def _scene_thumb(frame) -> np.ndarray:
    return cv2.cvtColor(cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def _scene_changed(a, b) -> bool:
    return float((cv2.absdiff(a, b) > CLIP_CHANGE_LEVEL).mean()) > CLIP_CHANGE_RATIO


def _lane_gray(frame) -> np.ndarray:
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (320, max(1, round(h * 320 / w))), interpolation=cv2.INTER_AREA)
    return small if small.ndim == 2 else cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def _lane_change(gray, empty, active) -> float:
    """
    How much of the lane no longer shows the surface pattern of the `empty` picture (0..1).
    Compares local texture, not brightness or colour, so lighting changes and colour glitches
    barely count. `active` is a mask of the pixels that matter; the most changed patch of about
    a fifth of the picture width decides.
    """
    def blur(v):
        return cv2.GaussianBlur(v, (0, 0), 6)

    def texture(img):
        v = img.astype(np.float32)
        v -= blur(v)
        return v, blur(v * v)

    a, var_a = texture(gray)
    b, var_b = texture(cv2.resize(empty, gray.shape[::-1]))
    mask = (active > 0).astype(np.float32)
    weight = cv2.blur(mask, (64, 64), borderType=cv2.BORDER_CONSTANT)
    patches = weight >= 0.5 * weight.max()
    best = 1.0
    for dy in (-2, 0, 2):               # tolerate a slightly shaking camera
        for dx in (-2, 0, 2):
            sb, svar = np.roll(b, (dy, dx), (0, 1)), np.roll(var_b, (dy, dx), (0, 1))
            # 9 = texture weaker than ~3 grey levels is noise; flat against flat counts as unchanged
            same = np.clip((blur(a * sb) + 9) / (np.sqrt(var_a * svar) + 9), 0, 1)
            changed = cv2.blur((1 - same) * mask, (64, 64), borderType=cv2.BORDER_CONSTANT)
            best = min(best, float((changed[patches] / weight[patches]).max()))
    return best


def empty_lane_files(cam_id: str) -> list[Path]:
    return sorted(EMPTY_LANE_DIR.glob(f"{cam_id}_*.png"))


def save_empty_lane(cam_id: str, frame):
    EMPTY_LANE_DIR.mkdir(parents=True, exist_ok=True)
    path = EMPTY_LANE_DIR / f"{cam_id}_{datetime.now():%Y%m%d_%H%M%S_%f}.png"
    if not cv2.imwrite(str(path), _lane_gray(frame)):
        raise OSError(f"could not write {path}")
    for old in empty_lane_files(cam_id)[:-MAX_EMPTY_LANES]:
        old.unlink()


def _clip_crops(frame) -> list:
    """Full frame and four 3/4 crops, plus squares along the long side of strip-shaped zones."""
    h, w = frame.shape[:2]
    ch, cw = max(1, h * 3 // 4), max(1, w * 3 // 4)
    crops = [frame] + [frame[y:y + ch, x:x + cw] for y in (0, h - ch) for x in (0, w - cw)]
    side, length = min(h, w), max(h, w)
    if length > 2 * side:       # _clip_prep centre-crops, so the ends of a strip would never be seen
        # ponytail: capped at 8 squares, so zones longer than 8:1 still have gaps
        for o in np.linspace(0, length - side, min(8, math.ceil(length / side))).astype(int):
            crops.append(frame[:, o:o + side] if w > h else frame[o:o + side])
    return crops


def _clip_container_score(infer, text, frame) -> float:
    """Best container probability over all crops of the frame (0..1)."""
    h, w = frame.shape[:2]
    if h == 0 or w == 0:
        return 0.0
    emb = infer(np.stack([_clip_prep(c) for c in _clip_crops(frame)]))
    logits = 100 * emb @ text.T
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    return float(p[:, :CLIP_N_POS].sum(axis=1).max())


class _ClipSignals(QObject):
    scored = Signal(str, float, bool)   # cam_id, score, True if compared with empty-lane pictures
    saved = Signal(str, str)      # cam_id, saved_path


@dataclass
class _CamCheck:
    """Detector state for one camera; replaced whenever its stream or settings change."""
    worker: StreamWorker
    cam: Camera
    seq: int = -1
    next_check: float = 0.0       # monotonic; 0 = new or just edited, goes first
    last_infer: float = 0.0
    thumb: np.ndarray | None = None
    score: float = 0.0
    streak: int = 0
    empties: list | None = None   # empty-lane pictures, loaded on first use


class ClipDetector:
    """Runs container_clip.onnx in a background thread across active StreamWorkers."""

    def __init__(self):
        self.signals = _ClipSignals()
        self._lock = threading.Lock()
        self._workers: dict[str, StreamWorker] = {}
        self._checks: dict[str, _CamCheck] = {}
        self._last_save: dict[str, float] = {}
        self.min_fps = 0                # cameras at or below this rate are not checked
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self):
        if not CLIP_MODEL_PATH.exists() or not CLIP_TEXT_PATH.exists():
            return
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="clip-detector", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()

    def set_workers(self, workers: dict[str, StreamWorker]):
        with self._lock:
            self._workers = dict(workers)

    def _emit(self, sig: str, *args):
        if self._stop.is_set():
            return
        try:
            getattr(self.signals, sig).emit(*args)
        except RuntimeError:
            self._stop.set()

    def _run(self):
        try:
            text = np.load(CLIP_TEXT_PATH)
            if ort is not None:
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = CLIP_THREADS
                # by default idle model threads busy-wait and starve the video decoders
                opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
                sess = ort.InferenceSession(str(CLIP_MODEL_PATH), opts, providers=["CPUExecutionProvider"])
                infer = lambda batch: sess.run(None, {"image": batch})[0]
            else:
                dnn = cv2.dnn.readNetFromONNX(str(CLIP_MODEL_PATH))

                def infer(batch):
                    dnn.setInput(batch)
                    return dnn.forward()
        except Exception as exc:
            print(f"CLIP detector disabled ({exc})", file=sys.stderr)
            return

        while not self._stop.is_set():
            chk = self._next_check()
            if chk is None:
                self._stop.wait(0.05)
                continue
            try:
                self._check(chk, infer, text)
                chk.next_check = time.monotonic() + CLIP_INTERVAL
            except Exception as exc:        # one bad frame or a full disk must not end detection
                print(f"Detection failed for {chk.cam.name} ({exc}); retrying in 5 s", file=sys.stderr)
                chk.next_check = time.monotonic() + 5.0

    def _next_check(self) -> _CamCheck | None:
        """The camera that has waited longest and has a new frame; edited cameras go first."""
        with self._lock:
            workers = dict(self._workers)
        for cid in list(self._checks):
            if cid not in workers:
                del self._checks[cid]
        now, due = time.monotonic(), None
        for cid, worker in workers.items():
            cam, chk = worker.cam, self._checks.get(cid)
            if chk is None or chk.worker is not worker or chk.cam is not cam:
                chk = self._checks[cid] = _CamCheck(worker, cam)
            if worker.fps <= self.min_fps:
                chk.streak = 0              # hits from before the pause must not count afterwards
                continue
            frame, seq = worker.latest_frame()
            if frame is None or seq == chk.seq or chk.next_check > now:
                continue
            if due is None or chk.next_check < due.next_check:
                due = chk
        return due

    def _check(self, chk: _CamCheck, infer, text):
        worker, cam = chk.worker, chk.cam
        frame, chk.seq = worker.latest_frame()
        view = apply_detection_masks(frame, cam.ignore_areas, cam.detect_areas)
        thumb = None if view is None else _scene_thumb(view)
        now = time.monotonic()
        if (chk.thumb is None or thumb is None
                or 0 < chk.streak < CLIP_CONFIRM            # a first hit needs a real second check
                or now - chk.last_infer >= CLIP_RECHECK
                or _scene_changed(chk.thumb, thumb)):
            if chk.empties is None:
                pics = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in empty_lane_files(cam.id)]
                chk.empties = [p for p in pics if p is not None]
            lane = bool(chk.empties)
            thresh = cam.lane_threshold if lane else cam.detection_threshold
            if view is None:
                score = 0.0
            elif lane:
                gray = _lane_gray(frame)
                active = active_mask(gray.shape, cam.ignore_areas, cam.detect_areas)
                score = 1.0
                for empty in chk.empties:
                    score = min(score, _lane_change(gray, empty, active))
                    if score < thresh / 2:      # clearly empty, no need to try the rest
                        break
            else:
                score = _clip_container_score(infer, text, view)
            with self._lock:
                current = self._workers.get(cam.id) is worker and worker.cam is cam
            if not current:                 # masks or stream changed meanwhile: result is outdated
                return
            chk.score, chk.thumb, chk.last_infer = score, thumb, now
            chk.streak = chk.streak + 1 if score >= thresh else 0
            self._emit("scored", cam.id, score, lane)

        now = time.monotonic()
        if chk.streak >= CLIP_CONFIRM and now - self._last_save.get(cam.id, -CLIP_COOLDOWN) >= CLIP_COOLDOWN:
            DETECTIONS_DIR.mkdir(parents=True, exist_ok=True)
            safe = "".join(ch if ch.isalnum() or ch in "-_ " else "_" for ch in cam.name).strip() or "camera"
            path = DETECTIONS_DIR / (f"{safe}_container_{datetime.now():%Y%m%d_%H%M%S_%f}"[:-3] + ".jpg")
            if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                raise OSError(f"could not write {path}")
            self._last_save[cam.id] = now
            self._emit("saved", cam.id, str(path))


# --------------------------------------------------------------------------- tile widget

STATE_COLORS = {
    "connecting": QColor(240, 180, 40),
    "live": QColor(60, 200, 90),
    "error": QColor(230, 70, 60),
    "stopped": QColor(130, 130, 130),
}


class VideoTile(QWidget):
    doubleClicked = Signal(str)
    selected = Signal(str)
    contextRequested = Signal(str, QPoint)

    def __init__(self, cam: Camera, parent=None):
        super().__init__(parent)
        self.cam = cam
        self.worker: StreamWorker | None = None
        self._image: QImage | None = None
        self._state, self._message, self._fps = "stopped", "Idle", 0.0
        self._container_score: float | None = None
        self.min_fps = 0                # detection is paused at or below this rate
        self._lane_mode = False         # score comes from the empty-lane comparison
        self.keep_aspect = True
        self.show_overlay = True
        self.is_selected = False
        self.setMinimumSize(160, 90)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)

    def attach(self, worker: StreamWorker):
        self.worker = worker
        worker.signals.frame.connect(self.on_frame)
        worker.signals.state.connect(self.on_state)
        worker.signals.fps.connect(self.on_fps)
        worker.set_target_size(self.width(), self.height())

    def detach(self):
        if self.worker:
            for sig, slot in ((self.worker.signals.frame, self.on_frame),
                              (self.worker.signals.state, self.on_state),
                              (self.worker.signals.fps, self.on_fps)):
                try:
                    sig.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
            self.worker.stop()
        self.worker = None
        self._state, self._message, self._fps = "stopped", "Idle", 0.0
        self._container_score = None

    def set_container_score(self, score: float, lane: bool):
        self._container_score = score
        self._lane_mode = lane
        self.update()

    def _hit(self) -> bool:
        return self._fps > self.min_fps and self._container_score is not None and self._container_score >= (
            self.cam.lane_threshold if self._lane_mode else self.cam.detection_threshold)

    # slots
    def on_frame(self, img: QImage):
        if self.worker:
            self.worker.ui_busy = False
        self._image = img
        self.update()

    def on_state(self, state: str, msg: str):
        self._state, self._message = state, msg
        if state != "live":
            self._fps = 0.0
        self.update()

    def on_fps(self, fps: float):
        self._fps = fps
        self.update()

    # Qt events
    def resizeEvent(self, e):
        if self.worker:
            self.worker.set_target_size(self.width(), self.height())
        super().resizeEvent(e)

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.selected.emit(self.cam.id)
        super().mousePressEvent(e)

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.doubleClicked.emit(self.cam.id)

    def contextMenuEvent(self, e):
        self.selected.emit(self.cam.id)
        self.contextRequested.emit(self.cam.id, e.globalPos())

    def paintEvent(self, _):
        p = QPainter(self)
        r = self.rect()
        p.fillRect(r, QColor(14, 15, 18))

        if self._image is not None and not self._image.isNull():
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            if self.keep_aspect:
                sz = self._image.size().scaled(r.size(), Qt.AspectRatioMode.KeepAspectRatio)
                target = QRect(QPoint(r.x() + (r.width() - sz.width()) // 2,
                                      r.y() + (r.height() - sz.height()) // 2), sz)
            else:
                target = r
            p.drawImage(target, self._image)
            if self._state != "live":
                p.fillRect(r, QColor(0, 0, 0, 150))       # dim stale frame

        # centre message
        if self._state != "live" or self._image is None:
            p.setPen(QColor(220, 220, 220))
            f = QFont(self.font())
            f.setPointSize(max(9, min(14, self.height() // 22)))
            p.setFont(f)
            msg = self._message or ("Waiting for video…" if self._state == "live" else "")
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, msg)

        # top overlay bar
        if self.show_overlay:
            bar_h = 24
            p.fillRect(QRect(0, 0, r.width(), bar_h), QColor(0, 0, 0, 150))
            f = QFont(self.font())
            f.setPointSize(9)
            f.setBold(True)
            p.setFont(f)
            p.setPen(QColor(240, 240, 240))
            p.drawText(QRect(10, 0, r.width() - 110, bar_h),
                       Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.cam.name)
            f.setBold(False)
            p.setFont(f)
            right = f"{self._fps:4.1f} fps" if self._state == "live" else self._state
            p.drawText(QRect(r.width() - 100, 0, 78, bar_h),
                       Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, right)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setBrush(STATE_COLORS.get(self._state, QColor(130, 130, 130)))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QPoint(r.width() - 12, bar_h // 2), 5, 5)

            paused = self._fps <= self.min_fps
            if self._state == "live" and (paused or self._container_score is not None):
                hit = self._hit()
                label = ("OCCUPIED" if hit else "lane empty") if self._lane_mode else ("CONTAINER" if hit else "container")
                label = "paused: low fps" if paused else f"{label} {self._container_score:.2f}"
                f = QFont(self.font())
                f.setPointSize(9)
                f.setBold(hit)
                p.setFont(f)
                rect = QRect(8, r.height() - 28, 126, 20)
                p.fillRect(rect, QColor(30, 150, 60, 200) if hit else QColor(0, 0, 0, 150))
                p.setPen(QColor(255, 255, 255) if hit else QColor(200, 200, 200))
                p.drawText(rect, Qt.AlignmentFlag.AlignCenter, label)

        # detection / selection border
        if self.is_selected:
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(70, 150, 255), 2))
            p.drawRect(r.adjusted(1, 1, -1, -1))
        elif self._state == "live" and self._hit():
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(60, 200, 90), 2))
            p.drawRect(r.adjusted(1, 1, -1, -1))
        p.end()


# --------------------------------------------------------------------------- dialogs

class _TestSignals(QObject):
    done = Signal(bool, str)


class _GrabSignals(QObject):
    done = Signal(bool, object, str)


class IgnoreAreaCanvas(QWidget):
    """Drag-to-draw and corner-adjustable mask canvas supporting red ignore & green detect areas."""

    changed = Signal()
    CORNER_HIT_RADIUS = 10.0
    EDGE_HIT_RADIUS = 8.0

    _COLORS = {
        "ignore": (
            QColor(220, 50, 50, 110),
            QColor(255, 90, 90),
            QColor(220, 50, 50, 180),
            QColor(220, 50, 50),
            QColor(255, 180, 40, 70),
            QColor(255, 200, 60),
        ),
        "detect": (
            QColor(40, 190, 80, 110),
            QColor(70, 230, 110),
            QColor(40, 190, 80, 180),
            QColor(40, 190, 80),
            QColor(70, 230, 110, 70),
            QColor(90, 245, 130),
        ),
    }

    def __init__(self, ignore_shapes=None, detect_shapes=None, frame=None, parent=None):
        super().__init__(parent)
        self._shapes: list[tuple[str, list[dict[str, float]]]] = (
            [("ignore", s) for s in _normalize_ignore_areas(ignore_shapes or [])]
            + [("detect", s) for s in _normalize_ignore_areas(detect_shapes or [])]
        )
        self._mode: str = "ignore"
        self._drag_start: QPointF | None = None
        self._drag_end: QPointF | None = None
        self._active_corner: tuple[int, int] | None = None
        self._hover_corner: tuple[int, int] | None = None
        self._hover_edge: tuple[int, int] | None = None
        self._image: QImage | None = None
        self.setMinimumSize(480, 270)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        if frame is not None:
            self.set_frame(frame)

    def set_mode(self, mode: str):
        if mode in ("ignore", "detect"):
            self._mode = mode

    def set_frame(self, frame):
        if frame is None:
            self._image = None
        else:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            self._image = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        self.update()

    def ignore_shapes(self) -> list[list[dict[str, float]]]:
        return [[dict(pt) for pt in shape] for kind, shape in self._shapes if kind == "ignore"]

    def detect_shapes(self) -> list[list[dict[str, float]]]:
        return [[dict(pt) for pt in shape] for kind, shape in self._shapes if kind == "detect"]

    def undo(self):
        if self._shapes:
            self._shapes.pop()
            self._active_corner = None
            self._hover_corner = None
            self._hover_edge = None
            self.update()
            self.changed.emit()

    def clear(self):
        if self._shapes or self._drag_start is not None:
            self._shapes.clear()
            self._drag_start = None
            self._drag_end = None
            self._active_corner = None
            self._hover_corner = None
            self._hover_edge = None
            self.update()
            self.changed.emit()

    def _image_rect(self) -> QRect:
        r = self.rect()
        if self._image is not None and not self._image.isNull():
            sz = self._image.size().scaled(r.size(), Qt.AspectRatioMode.KeepAspectRatio)
        else:
            # Default 16:9 area when no frame has been captured yet
            w = r.width()
            h = int(w * 9 / 16)
            if h > r.height():
                h = r.height()
                w = int(h * 16 / 9)
            sz = QRect(0, 0, max(1, w), max(1, h)).size()
        return QRect(
            QPoint(r.x() + (r.width() - sz.width()) // 2,
                   r.y() + (r.height() - sz.height()) // 2),
            sz,
        )

    def _to_norm(self, pos: QPointF) -> dict[str, float]:
        ir = self._image_rect()
        x = min(max(pos.x(), ir.left()), ir.right())
        y = min(max(pos.y(), ir.top()), ir.bottom())
        nx = (x - ir.left()) / max(1, ir.width())
        ny = (y - ir.top()) / max(1, ir.height())
        return {"x": round(min(1.0, max(0.0, nx)), 4), "y": round(min(1.0, max(0.0, ny)), 4)}

    def _to_widget(self, pt: dict[str, float], ir: QRect) -> QPointF:
        return QPointF(ir.x() + pt["x"] * ir.width(), ir.y() + pt["y"] * ir.height())

    def _build_rect_shape(self, wp0: QPointF, wp1: QPointF) -> list[dict[str, float]]:
        p0 = self._to_norm(wp0)
        p1 = self._to_norm(wp1)
        x0, x1 = sorted((p0["x"], p1["x"]))
        y0, y1 = sorted((p0["y"], p1["y"]))
        if x1 - x0 < 0.005 or y1 - y0 < 0.005:
            return []
        return [
            {"x": x0, "y": y0},
            {"x": x1, "y": y0},
            {"x": x1, "y": y1},
            {"x": x0, "y": y1},
        ]

    def _hit_corner(self, pos: QPointF) -> tuple[int, int] | None:
        ir = self._image_rect()
        for s_idx in range(len(self._shapes) - 1, -1, -1):
            _, shape = self._shapes[s_idx]
            for p_idx, pt in enumerate(shape):
                wpt = self._to_widget(pt, ir)
                if math.hypot(pos.x() - wpt.x(), pos.y() - wpt.y()) <= self.CORNER_HIT_RADIUS:
                    return (s_idx, p_idx)
        return None

    def _hit_edge(self, pos: QPointF) -> tuple[int, int] | None:
        ir = self._image_rect()
        for s_idx in range(len(self._shapes) - 1, -1, -1):
            _, shape = self._shapes[s_idx]
            n = len(shape)
            if n < 3:
                continue
            wpts = [self._to_widget(pt, ir) for pt in shape]
            for i in range(n):
                a = wpts[i]
                b = wpts[(i + 1) % n]
                mid = QPointF((a.x() + b.x()) / 2.0, (a.y() + b.y()) / 2.0)
                if math.hypot(pos.x() - mid.x(), pos.y() - mid.y()) <= self.CORNER_HIT_RADIUS:
                    return (s_idx, i)
                abx, aby = b.x() - a.x(), b.y() - a.y()
                len2 = abx * abx + aby * aby
                if len2 < 1.0:
                    continue
                t = ((pos.x() - a.x()) * abx + (pos.y() - a.y()) * aby) / len2
                if 0.0 < t < 1.0:
                    proj_x = a.x() + t * abx
                    proj_y = a.y() + t * aby
                    if math.hypot(pos.x() - proj_x, pos.y() - proj_y) <= self.EDGE_HIT_RADIUS:
                        return (s_idx, i)
        return None

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            hit = self._hit_corner(e.position())
            if hit is not None:
                self._active_corner = hit
                self._hover_edge = None
                self.update()
                return
            edge = self._hit_edge(e.position())
            if edge is not None:
                s_idx, edge_idx = edge
                self._shapes[s_idx][1].insert(edge_idx + 1, self._to_norm(e.position()))
                self._active_corner = (s_idx, edge_idx + 1)
                self._hover_edge = None
                self.changed.emit()
                self.update()
                return
            self._drag_start = e.position()
            self._drag_end = e.position()
            self.update()

    def mouseMoveEvent(self, e):
        if self._active_corner is not None and (e.buttons() & Qt.MouseButton.LeftButton):
            s_idx, p_idx = self._active_corner
            if 0 <= s_idx < len(self._shapes) and 0 <= p_idx < len(self._shapes[s_idx][1]):
                self._shapes[s_idx][1][p_idx] = self._to_norm(e.position())
                self.update()
            return
        if (e.buttons() & Qt.MouseButton.LeftButton) and self._drag_start is not None:
            self._drag_end = e.position()
            self.update()
            return
        hit = self._hit_corner(e.position())
        edge = None if hit is not None else self._hit_edge(e.position())
        if hit != self._hover_corner or edge != self._hover_edge:
            self._hover_corner = hit
            self._hover_edge = edge
            if hit is not None:
                self.setCursor(Qt.CursorShape.SizeAllCursor)
            elif edge is not None:
                self.setCursor(Qt.CursorShape.PointingHandCursor)
            else:
                self.setCursor(Qt.CursorShape.CrossCursor)
            self.update()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self._active_corner is not None:
            s_idx, p_idx = self._active_corner
            if 0 <= s_idx < len(self._shapes) and 0 <= p_idx < len(self._shapes[s_idx][1]):
                self._shapes[s_idx][1][p_idx] = self._to_norm(e.position())
                self.changed.emit()
            self._active_corner = None
            self.update()
            return
        if e.button() == Qt.MouseButton.LeftButton and self._drag_start is not None:
            pts = self._build_rect_shape(self._drag_start, e.position())
            self._drag_start = None
            self._drag_end = None
            if len(pts) >= 3:
                self._shapes.append((self._mode, pts))
                self.changed.emit()
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        r = self.rect()
        p.fillRect(r, QColor(14, 15, 18))
        ir = self._image_rect()

        if self._image is not None and not self._image.isNull():
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            p.drawImage(ir, self._image)
        else:
            p.fillRect(ir, QColor(24, 26, 32))
            p.setPen(QPen(QColor(70, 75, 85), 1))
            p.drawRect(ir.adjusted(0, 0, -1, -1))
            p.setPen(QColor(170, 175, 185))
            p.drawText(ir, Qt.AlignmentFlag.AlignCenter,
                       "Click “Capture frame” to load a camera frame\n(or drag to draw a mask area and adjust its corners)")

        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        for s_idx, (kind, shape) in enumerate(self._shapes):
            if len(shape) < 3:
                continue
            fill, stroke, mid_pen, corner_pen, _, _ = self._COLORS.get(kind, self._COLORS["ignore"])
            wpts = [self._to_widget(pt, ir) for pt in shape]
            p.setBrush(fill)
            p.setPen(QPen(stroke, 2))
            p.drawPolygon(QPolygonF(wpts))
            n = len(wpts)
            for i in range(n):
                a = wpts[i]
                b = wpts[(i + 1) % n]
                mid = QPointF((a.x() + b.x()) / 2.0, (a.y() + b.y()) / 2.0)
                ehov = (s_idx, i) == self._hover_edge
                p.setBrush(QColor(255, 210, 60) if ehov else QColor(255, 255, 255, 170))
                p.setPen(QPen(QColor(20, 20, 20) if ehov else mid_pen, 1.5))
                p.drawEllipse(mid, 5.0 if ehov else 3.5, 5.0 if ehov else 3.5)
            for p_idx, wpt in enumerate(wpts):
                active = (s_idx, p_idx) in (self._active_corner, self._hover_corner)
                p.setBrush(QColor(255, 210, 60) if active else QColor(255, 255, 255))
                p.setPen(QPen(QColor(20, 20, 20) if active else corner_pen, 2))
                p.drawEllipse(wpt, 6.0 if active else 5.0, 6.0 if active else 5.0)

        if self._drag_start is not None and self._drag_end is not None:
            preview = self._build_rect_shape(self._drag_start, self._drag_end)
            if len(preview) >= 3:
                _, _, _, _, p_fill, p_stroke = self._COLORS.get(self._mode, self._COLORS["ignore"])
                poly = QPolygonF([self._to_widget(pt, ir) for pt in preview])
                p.setBrush(p_fill)
                p.setPen(QPen(p_stroke, 2))
                p.drawPolygon(poly)
        p.end()


class CameraDialog(QDialog):
    def __init__(self, parent=None, cam: Camera | None = None, frame=None):
        super().__init__(parent)
        self.setWindowTitle("Edit camera" if cam else "Add camera")
        self.setMinimumWidth(620)
        self.resize(660, 520)
        self._cam_id = cam.id if cam else None

        self.name = QLineEdit(cam.name if cam else "")
        self.name.setPlaceholderText("e.g. Front door")
        self.preset = QComboBox()
        self.preset.addItems(URL_PRESETS.keys())
        self.preset.currentTextChanged.connect(self._apply_preset)
        self.url = QLineEdit(cam.url if cam else "")
        self.url.setPlaceholderText("rtsp://192.168.1.64:554/Streaming/Channels/101")
        self.user = QLineEdit(cam.username if cam else "")
        self.user.setPlaceholderText("optional")
        self.pwd = QLineEdit(cam.password if cam else "")
        self.pwd.setEchoMode(QLineEdit.EchoMode.Password)
        self.pwd.setPlaceholderText("optional")
        show_pwd = QCheckBox("Show")
        show_pwd.toggled.connect(lambda on: self.pwd.setEchoMode(
            QLineEdit.EchoMode.Normal if on else QLineEdit.EchoMode.Password))
        pwd_row = QHBoxLayout()
        pwd_row.addWidget(self.pwd)
        pwd_row.addWidget(show_pwd)

        self.transport = QComboBox()
        self.transport.addItems(["tcp", "udp"])
        self.transport.setCurrentText(cam.transport if cam else "tcp")
        self.rotation = QComboBox()
        self.rotation.addItems(["0", "90", "180", "270"])
        self.rotation.setCurrentText(str(cam.rotation if cam else 0))
        self.enabled = QCheckBox("Show in grid")
        self.enabled.setChecked(cam.enabled if cam else True)

        self.test_btn = QPushButton("Test connection")
        self.test_btn.clicked.connect(self._test)
        self.test_result = QLabel("")
        self.test_result.setWordWrap(True)

        form = QFormLayout()
        form.addRow("Name", self.name)
        form.addRow("Template", self.preset)
        form.addRow("Stream URL", self.url)
        form.addRow("Username", self.user)
        form.addRow("Password", pwd_row)
        form.addRow("Transport", self.transport)
        form.addRow("Rotation (°)", self.rotation)
        form.addRow("", self.enabled)
        test_row = QHBoxLayout()
        test_row.addWidget(self.test_btn)
        test_row.addWidget(self.test_result, 1)
        form.addRow("", test_row)

        hint = QLabel("Tip: a webcam index like <b>0</b> or a local video file path also works.")
        hint.setStyleSheet("color: gray;")

        cam_tab = QWidget()
        cam_lay = QVBoxLayout(cam_tab)
        cam_lay.addLayout(form)
        cam_lay.addWidget(hint)
        cam_lay.addStretch(1)

        # Mask areas tab (Ignore area + Detect area)
        self.ignore_canvas = IgnoreAreaCanvas(
            cam.ignore_areas if cam else [],
            cam.detect_areas if cam else [],
            frame,
        )
        self.ignore_mode_btn = QPushButton("Ignore area")
        self.ignore_mode_btn.setCheckable(True)
        self.ignore_mode_btn.setChecked(True)
        self.ignore_mode_btn.setStyleSheet(
            "QPushButton:checked { background: #7a2424; color: #fff; border: 1px solid #e05555; font-weight: bold; }"
        )
        self.detect_mode_btn = QPushButton("Detect area")
        self.detect_mode_btn.setCheckable(True)
        self.detect_mode_btn.setStyleSheet(
            "QPushButton:checked { background: #1f6b35; color: #fff; border: 1px solid #46d970; font-weight: bold; }"
        )
        self._mask_mode_group = QButtonGroup(self)
        self._mask_mode_group.setExclusive(True)
        self._mask_mode_group.addButton(self.ignore_mode_btn)
        self._mask_mode_group.addButton(self.detect_mode_btn)
        self.ignore_mode_btn.toggled.connect(lambda on: on and self._mask_mode_changed("ignore"))
        self.detect_mode_btn.toggled.connect(lambda on: on and self._mask_mode_changed("detect"))

        self.capture_btn = QPushButton("Capture frame")
        self.capture_btn.clicked.connect(self._capture_ignore_frame)
        undo_btn = QPushButton("Undo")
        undo_btn.clicked.connect(self.ignore_canvas.undo)
        clear_btn = QPushButton("Clear all")
        clear_btn.clicked.connect(self.ignore_canvas.clear)
        self.ignore_status = QLabel()
        self.ignore_canvas.changed.connect(self._update_ignore_status)
        self._update_ignore_status()

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Mask type:"))
        mode_row.addWidget(self.ignore_mode_btn)
        mode_row.addWidget(self.detect_mode_btn)
        self.ignore_hint = QLabel()
        self.ignore_hint.setStyleSheet("color: gray;")
        mode_row.addWidget(self.ignore_hint, 1)
        self._mask_mode_changed("ignore")

        ctrl_row = QHBoxLayout()
        ctrl_row.addWidget(self.capture_btn)
        ctrl_row.addWidget(undo_btn)
        ctrl_row.addWidget(clear_btn)
        ctrl_row.addWidget(self.ignore_status, 1)

        ignore_tab = QWidget()
        ignore_lay = QVBoxLayout(ignore_tab)
        ignore_lay.addLayout(mode_row)
        ignore_lay.addWidget(self.ignore_canvas, 1)
        ignore_lay.addLayout(ctrl_row)

        # Detection threshold tab
        thresh_val = cam.detection_threshold if cam else CLIP_THRESH
        self.detect_thresh = QDoubleSpinBox()
        self.detect_thresh.setRange(0.05, 1.00)
        self.detect_thresh.setSingleStep(0.05)
        self.detect_thresh.setDecimals(2)
        self.detect_thresh.setValue(thresh_val)

        self.detect_slider = QSlider(Qt.Orientation.Horizontal)
        self.detect_slider.setRange(5, 100)
        self.detect_slider.setValue(int(round(thresh_val * 100)))

        self.detect_pct_label = QLabel(f"{int(round(thresh_val * 100))}%")
        self.detect_pct_label.setMinimumWidth(40)

        def _on_spin(val: float):
            pct = int(round(val * 100))
            self.detect_slider.blockSignals(True)
            self.detect_slider.setValue(pct)
            self.detect_slider.blockSignals(False)
            self.detect_pct_label.setText(f"{pct}%")

        def _on_slider(pct: int):
            self.detect_thresh.blockSignals(True)
            self.detect_thresh.setValue(pct / 100.0)
            self.detect_thresh.blockSignals(False)
            self.detect_pct_label.setText(f"{pct}%")

        self.detect_thresh.valueChanged.connect(_on_spin)
        self.detect_slider.valueChanged.connect(_on_slider)

        reset_thresh_btn = QPushButton(f"Reset ({CLIP_THRESH:.2f})")
        reset_thresh_btn.clicked.connect(lambda: self.detect_thresh.setValue(CLIP_THRESH))

        thresh_row = QHBoxLayout()
        thresh_row.addWidget(self.detect_slider, 1)
        thresh_row.addWidget(self.detect_thresh)
        thresh_row.addWidget(self.detect_pct_label)
        thresh_row.addWidget(reset_thresh_btn)

        detect_form = QFormLayout()
        detect_form.addRow("Container detection threshold", thresh_row)
        self.lane_thresh = QDoubleSpinBox()
        self.lane_thresh.setRange(0.05, 1.00)
        self.lane_thresh.setSingleStep(0.05)
        self.lane_thresh.setValue(cam.lane_threshold if cam else LANE_THRESH)
        detect_form.addRow("Lane occupied threshold", self.lane_thresh)
        detect_hint = QLabel(
            "With empty-lane pictures (right-click the camera, “Set as empty lane”) only the lane occupied "
            f"threshold is used (default {LANE_THRESH:.2f}, lower = more sensitive). Without them:\n"
            "Images are captured only when this camera's container detection score reaches or exceeds "
            f"this value (e.g. 0.80 = 80%; default {CLIP_THRESH:.2f})."
        )
        detect_hint.setWordWrap(True)
        detect_hint.setStyleSheet("color: gray;")

        detect_tab = QWidget()
        detect_lay = QVBoxLayout(detect_tab)
        detect_lay.addLayout(detect_form)
        detect_lay.addWidget(detect_hint)
        detect_lay.addStretch(1)

        tabs = QTabWidget()
        tabs.addTab(cam_tab, "Camera")
        tabs.addTab(ignore_tab, "Mask areas")
        tabs.addTab(detect_tab, "Detection")

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addWidget(tabs, 1)

        lay.addWidget(buttons)

        self._test_signals = _TestSignals()
        self._test_signals.done.connect(self._test_done)
        self._grab_signals = _GrabSignals()
        self._grab_signals.done.connect(self._capture_done)

    def _apply_preset(self, key):
        tpl = URL_PRESETS.get(key, "")
        if not tpl:
            return
        host = urlsplit(self.url.text()).hostname if "://" in self.url.text() else None
        self.url.setText(tpl.replace("<ip>", host or "<ip>"))
        if "<ip>" in self.url.text():
            start = self.url.text().index("<ip>")
            self.url.setFocus()
            self.url.setSelection(start, 4)

    def camera(self) -> Camera:
        cam = Camera(
            name=self.name.text().strip() or "Camera",
            url=self.url.text().strip(),
            username=self.user.text().strip(),
            password=self.pwd.text(),
            transport=self.transport.currentText(),
            rotation=int(self.rotation.currentText()),
            enabled=self.enabled.isChecked(),
            ignore_areas=self.ignore_canvas.ignore_shapes(),
            detect_areas=self.ignore_canvas.detect_shapes(),
            detection_threshold=round(self.detect_thresh.value(), 2),
            lane_threshold=round(self.lane_thresh.value(), 2),
        )
        if self._cam_id:
            cam.id = self._cam_id
        return cam

    def _mask_mode_changed(self, mode: str):
        self.ignore_canvas.set_mode(mode)
        if mode == "detect":
            self.ignore_hint.setText("Green: detect containers only inside this area (drag corners or pull lines).")
        else:
            self.ignore_hint.setText("Red: ignore this area during detection (drag corners or pull lines).")

    def _update_ignore_status(self):
        ig = self.ignore_canvas.ignore_shapes()
        dt = self.ignore_canvas.detect_shapes()
        if not ig and not dt:
            self.ignore_status.setText("No mask areas")
        else:
            parts = []
            if ig:
                parts.append(f"{len(ig)} ignore")
            if dt:
                parts.append(f"{len(dt)} detect")
            self.ignore_status.setText(" · ".join(parts))

    def _capture_ignore_frame(self):
        cam = self.camera()
        if not cam.url or "<ip>" in cam.url:
            self.ignore_status.setText("Enter a valid Stream URL first.")
            return
        self.capture_btn.setEnabled(False)
        self.ignore_status.setText("Capturing frame…")
        sig = self._grab_signals

        def run():
            cap = open_capture(cam.source(), cam.transport)
            ok, frame = (cap.read() if cap.isOpened() else (False, None))
            cap.release()
            if ok and frame is not None and cam.rotation in ROTATIONS:
                frame = cv2.rotate(frame, ROTATIONS[cam.rotation])
            try:
                if ok and frame is not None:
                    sig.done.emit(True, frame, "")
                else:
                    sig.done.emit(False, None, "Could not capture frame from stream.")
            except RuntimeError:
                pass

        threading.Thread(target=run, daemon=True).start()

    def _capture_done(self, ok: bool, frame, msg: str):
        self.capture_btn.setEnabled(True)
        if ok and frame is not None:
            self.ignore_canvas.set_frame(frame)
            self._update_ignore_status()
        else:
            self.ignore_status.setText(msg)

    def _accept(self):
        if not self.url.text().strip() or "<ip>" in self.url.text():
            QMessageBox.warning(self, APP_NAME, "Please enter a valid stream URL.")
            return
        self.accept()

    def _test(self):
        cam = self.camera()
        if not cam.url:
            self.test_result.setText("Enter a URL first.")
            return
        self.test_btn.setEnabled(False)
        self.test_result.setStyleSheet("")
        self.test_result.setText("Testing…")
        sig = self._test_signals

        def run():
            t = time.monotonic()
            cap = open_capture(cam.source(), cam.transport)
            ok, frame = (cap.read() if cap.isOpened() else (False, None))
            fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0
            cap.release()
            dt = time.monotonic() - t
            try:
                if ok and frame is not None:
                    h, w = frame.shape[:2]
                    extra = f", {fps:.0f} fps" if 0 < fps < 200 else ""
                    sig.done.emit(True, f"OK — {w}×{h}{extra} (in {dt:.1f}s)")
                else:
                    sig.done.emit(False, "Failed — could not read a frame. Check URL, credentials, "
                                         "network and try the other transport.")
            except RuntimeError:
                pass  # dialog closed

        threading.Thread(target=run, daemon=True).start()

    def _test_done(self, ok, msg):
        self.test_btn.setEnabled(True)
        self.test_result.setStyleSheet("color: #3c3;" if ok else "color: #e55;")
        self.test_result.setText(msg)


class SettingsDialog(QDialog):
    def __init__(self, settings: Settings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.max_fps = QSpinBox()
        self.max_fps.setRange(1, 60)
        self.max_fps.setValue(settings.max_fps)
        self.max_fps.setSuffix(" fps")
        self.min_detect_fps = QSpinBox()
        self.min_detect_fps.setRange(0, 30)
        self.min_detect_fps.setValue(settings.min_detect_fps)
        self.min_detect_fps.setSuffix(" fps")
        self.keep_aspect = QCheckBox("Keep aspect ratio")
        self.keep_aspect.setChecked(settings.keep_aspect)
        self.overlay = QCheckBox("Show name / status overlay")
        self.overlay.setChecked(settings.show_overlay)
        self.snap_dir = QLineEdit(settings.snapshot_dir)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addWidget(self.snap_dir)
        row.addWidget(browse)

        form = QFormLayout()
        form.addRow("Display rate cap", self.max_fps)
        form.addRow("Detect only above", self.min_detect_fps)
        form.addRow("", self.keep_aspect)
        form.addRow("", self.overlay)
        form.addRow("Snapshot folder", row)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(buttons)

    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, "Snapshot folder", self.snap_dir.text())
        if d:
            self.snap_dir.setText(d)

    def apply_to(self, s: Settings):
        s.max_fps = self.max_fps.value()
        s.min_detect_fps = self.min_detect_fps.value()
        s.keep_aspect = self.keep_aspect.isChecked()
        s.show_overlay = self.overlay.isChecked()
        s.snapshot_dir = self.snap_dir.text().strip() or DEFAULT_SNAPSHOT_DIR


# --------------------------------------------------------------------------- brand auto-detect

BRANDS = ("Hikvision", "GeoVision")

# Make names as people write them -> the URL family they use.
# Prama (India) and HiWatch are Hikvision OEM brands and use Hikvision's URLs.
BRAND_ALIASES = {
    "hikvision": "Hikvision", "hik": "Hikvision", "hikvison": "Hikvision",
    "prama": "Hikvision", "prama-hikvision": "Hikvision", "hiwatch": "Hikvision",
    "geovision": "GeoVision", "geo": "GeoVision", "gv": "GeoVision", "geovison": "GeoVision",
}


def _port_open(host: str, port: int, timeout: float = 1.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _http_brand_hint(host: str, timeout: float = 2.0) -> str | None:
    """Look at the camera's web page / Server header for a brand hint."""
    try:
        req = urllib.request.Request(f"http://{host}/", headers={"User-Agent": "Mozilla/5.0"})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout) as r:
            text = (str(r.headers) + r.read(4096).decode("latin-1", "ignore")).lower()
    except urllib.error.HTTPError as e:
        text = (str(e.headers) or "").lower()
    except Exception:
        return None
    if any(k in text for k in ("hikvision", "app-webs", "dnvrs-webs", "doc/page/login", "isapi")):
        return "Hikvision"
    if any(k in text for k in ("geovision", "geohttpserver", "gv-")):
        return "GeoVision"
    return None


def brand_candidates(brand: str, host: str, sub: bool):
    """Ordered (port, path) guesses for a brand. Sub-stream first if requested, main as fallback."""
    if brand == "Hikvision":
        paths = [(554, "/Streaming/Channels/102"), (554, "/Streaming/Channels/101")]
        return paths if sub else paths[::-1]
    main = [(8554, "/CH001.sdp"), (554, "/CH001.sdp"), (554, "/profile1"), (554, "/media/video1")]
    subs = [(8554, "/CH002.sdp"), (554, "/CH002.sdp"), (554, "/profile2"), (554, "/media/video2")]
    return subs + main if sub else main


def detect_camera(host, creds, brand_choice="Auto-detect", sub=False, cancelled=lambda: False,
                  progress=lambda msg: None, timeout_ms=5000):
    """
    Try likely RTSP URLs for `host`. `creds` maps brand -> (user, password).
    Returns dict(brand, url, width, height, ok, note).
    """
    open_ports = {p for p in (554, 8554) if _port_open(host, p)}
    if not open_ports:
        return dict(ok=False, brand=None, url=None, note="RTSP ports 554/8554 closed or host unreachable")

    if brand_choice in BRANDS:
        order = [brand_choice]
    else:
        hint = _http_brand_hint(host)
        if hint:
            order = [hint] + [b for b in BRANDS if b != hint]
        elif open_ports == {8554}:
            order = ["GeoVision", "Hikvision"]
        else:
            order = ["Hikvision", "GeoVision"]

    best_guess = None
    for brand in order:
        user, pwd = creds.get(brand, ("", ""))
        for port, path in brand_candidates(brand, host, sub):
            if cancelled():
                return dict(ok=False, brand=None, url=None, note="Cancelled")
            if port not in open_ports:
                continue
            url = f"rtsp://{host}:{port}{path}"
            best_guess = best_guess or (brand, url)
            progress(f"Trying {brand} {port}{path}")
            cap = open_capture(inject_credentials(url, user, pwd), "tcp", timeout_ms)
            ok, frame = cap.read() if cap.isOpened() else (False, None)
            cap.release()
            if ok and frame is not None:
                h, w = frame.shape[:2]
                return dict(ok=True, brand=brand, url=url, width=w, height=h, note=f"{w}×{h}")
    brand, url = best_guess or (order[0], None)
    return dict(ok=False, brand=brand, url=url,
                note="Port open but no stream — check username/password")


_HOST_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-]*(\.[A-Za-z0-9\-]+)+")
_RANGE_RE = re.compile(r"(\d+\.\d+\.\d+\.)(\d+)-(\d+)")


def parse_entries(text: str) -> list[tuple[str, str | None, str]]:
    """
    Parse pasted text into (host, brand, make) tuples.

    Accepts plain IP lists, ranges (10.0.0.20-25), or tables copied from a
    spreadsheet such as "10.189.36.13<TAB>geovision". A make on the same line
    picks the brand (Prama -> Hikvision URLs). Header rows and other words
    are ignored.
    """
    seen, out = set(), []
    for line in text.splitlines():
        tokens = [t for t in re.split(r"[\s,;|]+", line.strip()) if t]
        hosts, brand, make = [], None, ""
        for tok in tokens:
            m = _RANGE_RE.fullmatch(tok)
            if m:
                hosts += [f"{m.group(1)}{i}" for i in range(int(m.group(2)), int(m.group(3)) + 1)]
                continue
            try:
                ipaddress.ip_address(tok)
                hosts.append(tok)
                continue
            except ValueError:
                pass
            alias = BRAND_ALIASES.get(tok.lower())
            if alias:
                brand, make = alias, tok[:1].upper() + tok[1:].lower()
                if make.lower() == "geovision":
                    make = "GeoVision"
                elif make.lower() == "hikvision":
                    make = "Hikvision"
            elif _HOST_RE.fullmatch(tok):           # e.g. cam1.local
                hosts.append(tok)
        for h in hosts:
            if h not in seen:
                seen.add(h)
                out.append((h, brand, make or (brand or "")))
    return out


def parse_hosts(text: str) -> list[str]:
    return [h for h, _, _ in parse_entries(text)]


class _DetectSignals(QObject):
    row = Signal(int, str, str, str)   # row, status, brand, detail
    result = Signal(int, dict)
    finished = Signal()


class BulkAddDialog(QDialog):
    """Paste many IPs, give credentials per brand, auto-detect and add."""

    def __init__(self, existing_hosts: set[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Bulk add cameras")
        self.resize(820, 680)
        self.existing_hosts = existing_hosts
        self.results: dict[int, dict] = {}
        self.hosts: list[str] = []
        self.makes: list[str] = []
        self._cancel = False
        self._pool = None

        self.ip_edit = QPlainTextEdit()
        self.ip_edit.setPlaceholderText(
            "One IP per line, or paste a table copied from Excel, e.g.\n"
            "10.189.36.13    geovision\n10.189.36.31    Prama\n"
            "A make on the line picks the brand. Ranges like 10.0.0.20-25 work too.")
        self.ip_edit.setMaximumHeight(150)

        self.brand = QComboBox()
        self.brand.addItems(["Auto-detect", *BRANDS])
        self.sub = QCheckBox("Prefer sub-stream (lighter — recommended for big grids)")
        self.sub.setChecked(True)
        self.prefix = QLineEdit("Cam")

        cred_box = QGroupBox("Credentials")
        cg = QGridLayout(cred_box)
        self.cred_fields = {}
        for row, b in enumerate(BRANDS):
            u, p = QLineEdit("admin"), QLineEdit()
            p.setEchoMode(QLineEdit.EchoMode.Password)
            p.setPlaceholderText("password")
            cg.addWidget(QLabel("Hikvision / Prama" if b == "Hikvision" else b), row, 0)
            cg.addWidget(u, row, 1)
            cg.addWidget(p, row, 2)
            self.cred_fields[b] = (u, p)

        opts = QFormLayout()
        opts.addRow("Brand if not given", self.brand)
        opts.addRow("Name prefix", self.prefix)
        opts.addRow("", self.sub)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["IP", "Status", "Brand", "Details"])
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.add_failed = QCheckBox("Also add cameras that failed (best-guess URL, fix later via Edit)")

        self.detect_btn = QPushButton("Detect")
        self.detect_btn.setDefault(True)
        self.detect_btn.clicked.connect(self._start)
        self.add_btn = QPushButton("Add cameras")
        self.add_btn.setEnabled(False)
        self.add_btn.clicked.connect(self.accept)
        cancel = QPushButton("Close")
        cancel.clicked.connect(self.reject)
        btns = QHBoxLayout()
        btns.addWidget(self.progress, 1)
        btns.addWidget(self.detect_btn)
        btns.addWidget(self.add_btn)
        btns.addWidget(cancel)

        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("<b>Camera IPs</b>"))
        lay.addWidget(self.ip_edit)
        top = QHBoxLayout()
        top.addLayout(opts, 1)
        top.addWidget(cred_box, 1)
        lay.addLayout(top)
        lay.addWidget(self.table, 1)
        lay.addWidget(self.add_failed)
        lay.addLayout(btns)

        self._sig = _DetectSignals()
        self._sig.row.connect(self._set_row)
        self._sig.result.connect(self._on_result)
        self._sig.finished.connect(self._done)

    def _set_row(self, r, status, brand, detail):
        for c, v in ((1, status), (2, brand), (3, detail)):
            if v is not None:
                self.table.setItem(r, c, QTableWidgetItem(v))

    def _start(self):
        entries = parse_entries(self.ip_edit.toPlainText())
        self.hosts = [h for h, _, _ in entries]
        self.makes = [mk for _, _, mk in entries]
        brands = [b for _, b, _ in entries]
        if not self.hosts:
            QMessageBox.information(self, APP_NAME, "Paste at least one IP address.")
            return
        self.results.clear()
        self.table.setRowCount(len(self.hosts))
        creds = {b: (u.text().strip(), p.text()) for b, (u, p) in self.cred_fields.items()}
        default_brand, sub = self.brand.currentText(), self.sub.isChecked()
        todo = []
        for r, h in enumerate(self.hosts):
            self.table.setItem(r, 0, QTableWidgetItem(h))
            label = self._brand_label(brands[r], self.makes[r])
            if h in self.existing_hosts:
                self._set_row(r, "Skipped", label, "Already in camera list")
            else:
                self._set_row(r, "Queued", label, "")
                todo.append((r, h, brands[r] or default_brand))
        if not todo:
            return
        self.detect_btn.setEnabled(False)
        self.add_btn.setEnabled(False)
        self.progress.setVisible(True)
        self.progress.setRange(0, len(todo))
        self.progress.setValue(0)
        self._cancel = False
        sig, remaining = self._sig, [len(todo)]
        lock = threading.Lock()

        def job(r, h, brand):
            try:
                sig.row.emit(r, "Checking…", None, "")
                res = detect_camera(h, creds, brand, sub, cancelled=lambda: self._cancel,
                                    progress=lambda m: sig.row.emit(r, "Checking…", None, m))
                sig.result.emit(r, res)
            except RuntimeError:
                return
            finally:
                with lock:
                    remaining[0] -= 1
                    last = remaining[0] == 0
                if last:
                    try:
                        sig.finished.emit()
                    except RuntimeError:
                        pass

        self._pool = ThreadPoolExecutor(max_workers=8)
        for r, h, b in todo:
            self._pool.submit(job, r, h, b)
        self._pool.shutdown(wait=False)

    @staticmethod
    def _brand_label(brand, make):
        if not brand:
            return ""
        return brand if not make or make.lower() == brand.lower() else f"{make} ({brand})"

    def _on_result(self, r, res):
        self.results[r] = res
        self.progress.setValue(self.progress.value() + 1)
        if res["ok"]:
            self._set_row(r, "✔ OK", self._brand_label(res["brand"], self.makes[r]),
                          f'{res["note"]}  —  {res["url"]}')
            self.table.item(r, 1).setForeground(QColor(40, 170, 70))
        else:
            self._set_row(r, "✘ Failed", self._brand_label(res.get("brand"), self.makes[r]), res["note"])
            self.table.item(r, 1).setForeground(QColor(210, 60, 50))

    def _done(self):
        self.table.resizeColumnToContents(2)
        self.detect_btn.setEnabled(True)
        self.detect_btn.setText("Detect again")
        ok = sum(1 for v in self.results.values() if v["ok"])
        self.add_btn.setEnabled(bool(self.results))
        self.add_btn.setText(f"Add {ok} camera(s)" if ok else "Add cameras")

    def cameras(self) -> list[Camera]:
        cams = []
        prefix = self.prefix.text().strip()
        for r in sorted(self.results):
            res = self.results[r]
            if not res["ok"] and not (self.add_failed.isChecked() and res.get("url")):
                continue
            host = self.hosts[r]
            brand = res.get("brand") or ""
            user, pwd = (f.text() for f in self.cred_fields[brand]) if brand in self.cred_fields else ("", "")
            short = host.split(".")[-1] if host.replace(".", "").isdigit() else host
            make = self.makes[r] or brand
            cams.append(Camera(name=f"{prefix} {short} · {make}".strip(), url=res["url"],
                               username=user.strip(), password=pwd, enabled=True))
        return cams

    def done(self, code):
        self._cancel = True
        super().done(code)


# --------------------------------------------------------------------------- main window

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1400, 860)
        self.settings, self.cameras = load_config()
        if not self.settings.default_cam_added:
            if not any(c.url.strip() == "0" for c in self.cameras):
                self.cameras.insert(0, Camera(name="System Camera", url="0", enabled=True))
            self.settings.default_cam_added = True
            self._save()
        self.tiles: dict[str, VideoTile] = {}
        self.workers: dict[str, StreamWorker] = {}
        self.page = 0
        self.solo_id: str | None = None
        self.selected_id: str | None = None
        self._fillers: list[QWidget] = []
        self._clip = ClipDetector()
        self._clip.min_fps = self.settings.min_detect_fps
        self._clip.signals.scored.connect(self._on_clip_score)
        self._clip.signals.saved.connect(self._on_clip_saved)
        self._clip.start()

        self._build_ui()
        self._populate_list()
        self.refresh_grid()

        self._status_timer = QTimer(self)
        self._status_timer.timeout.connect(self._update_status)
        self._status_timer.start(1000)

    # ---------------- UI construction
    def _build_ui(self):
        tb = QToolBar("Main")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.addToolBar(tb)

        def act(text, slot, shortcut=None, tip=None):
            a = QAction(text, self)
            a.triggered.connect(slot)
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
            if tip:
                a.setToolTip(tip)
            self.addAction(a)
            return a

        tb.addAction(act("＋ Add camera", self.add_camera, "Ctrl+N"))
        tb.addAction(act("Bulk add / detect…", self.bulk_add, "Ctrl+Shift+N"))
        tb.addSeparator()
        tb.addWidget(QLabel(" Layout "))
        self.layout_combo = QComboBox()
        self.layout_combo.addItems(LAYOUTS.keys())
        self.layout_combo.setCurrentText(self.settings.layout if self.settings.layout in LAYOUTS else "Auto")
        self.layout_combo.currentTextChanged.connect(self._layout_changed)
        tb.addWidget(self.layout_combo)
        self.prev_act = act("◀", lambda: self._change_page(-1), "PgUp", "Previous page")
        self.next_act = act("▶", lambda: self._change_page(1), "PgDown", "Next page")
        tb.addAction(self.prev_act)
        self.page_label = QLabel(" 1/1 ")
        tb.addWidget(self.page_label)
        tb.addAction(self.next_act)
        tb.addSeparator()
        tb.addAction(act("Snapshot", self.snapshot_selected, "Ctrl+S", "Snapshot of selected camera"))
        tb.addAction(act("Snapshot all", self.snapshot_all, "Ctrl+Shift+S"))
        tb.addAction(act("Reconnect all", self.reconnect_all, "Ctrl+R"))
        tb.addSeparator()
        tb.addAction(act("Sidebar", self.toggle_sidebar, "Ctrl+B"))
        tb.addAction(act("Fullscreen", self.toggle_fullscreen, "F11"))
        tb.addAction(act("Settings", self.open_settings, "Ctrl+,"))
        act("Exit view", self._escape, "Esc")

        # sidebar
        self.sidebar = QWidget()
        sl = QVBoxLayout(self.sidebar)
        sl.setContentsMargins(6, 6, 6, 6)
        title = QLabel("<b>Cameras</b>")
        self.cam_list = QListWidget()
        self.cam_list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.cam_list.itemChanged.connect(self._list_item_changed)
        self.cam_list.itemDoubleClicked.connect(lambda it: self.edit_camera(it.data(Qt.ItemDataRole.UserRole)))
        self.cam_list.model().rowsMoved.connect(self._list_reordered)
        self.cam_list.currentItemChanged.connect(
            lambda cur, _: cur and self._select(cur.data(Qt.ItemDataRole.UserRole)))
        btns = QHBoxLayout()
        for text, slot in (("Add", self.add_camera), ("Bulk…", self.bulk_add), ("Edit", lambda: self.edit_camera(self.selected_id)),
                           ("Remove", lambda: self.remove_camera(self.selected_id))):
            b = QPushButton(text)
            b.clicked.connect(slot)
            btns.addWidget(b)
        hint = QLabel("Drag to reorder · tick to show")
        hint.setStyleSheet("color: gray; font-size: 11px;")
        sl.addWidget(title)
        sl.addWidget(self.cam_list, 1)
        sl.addLayout(btns)
        sl.addWidget(hint)
        self.sidebar.setMinimumWidth(200)

        # grid
        self.grid_host = QFrame()
        self.grid_host.setStyleSheet("background:#0b0c0e;")
        self.grid = QGridLayout(self.grid_host)
        self.grid.setContentsMargins(2, 2, 2, 2)
        self.grid.setSpacing(2)
        self.empty_label = QLabel("No cameras yet.\nClick “＋ Add camera” or “Bulk add / detect…” to get started.")
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setStyleSheet("color:#aaa; font-size:16px;")

        self.splitter = QSplitter()
        self.splitter.addWidget(self.sidebar)
        self.splitter.addWidget(self.grid_host)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([240, 1160])
        self.setCentralWidget(self.splitter)
        self.sidebar.setVisible(self.settings.show_sidebar)

        self.setStatusBar(QStatusBar())
        self.stats_label = QLabel()
        self.statusBar().addPermanentWidget(self.stats_label)
        self.statusBar().showMessage("Double-click a tile for single view · right-click for options", 8000)

    # ---------------- sidebar list
    def _populate_list(self):
        self.cam_list.blockSignals(True)
        self.cam_list.clear()
        for cam in self.cameras:
            it = QListWidgetItem(cam.name)
            it.setData(Qt.ItemDataRole.UserRole, cam.id)
            it.setToolTip(cam.display_url())
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsDragEnabled)
            it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsDropEnabled)
            it.setCheckState(Qt.CheckState.Checked if cam.enabled else Qt.CheckState.Unchecked)
            self.cam_list.addItem(it)
            if cam.id == self.selected_id:
                self.cam_list.setCurrentItem(it)
        self.cam_list.blockSignals(False)

    def _list_item_changed(self, item):
        cam = self._cam(item.data(Qt.ItemDataRole.UserRole))
        if cam:
            cam.enabled = item.checkState() == Qt.CheckState.Checked
            self._save()
            self.refresh_grid()

    def _list_reordered(self, *_):
        order = [self.cam_list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.cam_list.count())]
        by_id = {c.id: c for c in self.cameras}
        self.cameras = [by_id[i] for i in order if i in by_id]
        self._save()
        self.refresh_grid()

    # ---------------- grid
    def _visible_cameras(self):
        enabled = [c for c in self.cameras if c.enabled]
        if self.solo_id:
            cam = self._cam(self.solo_id)
            if cam and cam.enabled:
                return [cam], 1, 1, 1
            self.solo_id = None
        n = len(enabled)
        dims = LAYOUTS.get(self.layout_combo.currentText())
        if dims is None:                                   # auto
            cols = max(1, math.ceil(math.sqrt(n)))
            rows = max(1, math.ceil(n / cols)) if n else 1
            return enabled, rows, cols, 1
        rows, cols = dims
        per_page = rows * cols
        pages = max(1, math.ceil(n / per_page))
        self.page = min(self.page, pages - 1)
        start = self.page * per_page
        return enabled[start:start + per_page], rows, cols, pages

    def refresh_grid(self):
        visible, rows, cols, pages = self._visible_cameras()
        visible_ids = {c.id for c in visible}

        # stop streams that are no longer visible
        for cid in list(self.tiles):
            if cid not in visible_ids:
                tile = self.tiles.pop(cid)
                tile.detach()
                self.workers.pop(cid, None)
                tile.setParent(None)
                tile.deleteLater()

        # clear layout (fillers are throw-away, tiles are reused)
        while self.grid.count():
            self.grid.takeAt(0)
        for f in self._fillers:
            f.setParent(None)
            f.deleteLater()
        self._fillers.clear()
        for r in range(10):
            self.grid.setRowStretch(r, 0)
            self.grid.setColumnStretch(r, 0)
        self.empty_label.setParent(None)

        if not visible:
            msg = ("No cameras yet.\nClick “＋ Add camera” or “Bulk add / detect…” to get started." if not self.cameras
                   else "All cameras are hidden.\nTick them in the sidebar to show them.")
            self.empty_label.setText(msg)
            self.grid.addWidget(self.empty_label, 0, 0)
        else:
            for i, cam in enumerate(visible):
                tile = self.tiles.get(cam.id)
                if tile is None:
                    tile = VideoTile(cam)
                    tile.doubleClicked.connect(self._toggle_solo)
                    tile.selected.connect(self._select)
                    tile.contextRequested.connect(self._tile_menu)
                    self.tiles[cam.id] = tile
                tile.cam = cam
                tile.keep_aspect = self.settings.keep_aspect
                tile.show_overlay = self.settings.show_overlay
                tile.min_fps = self.settings.min_detect_fps
                tile.is_selected = cam.id == self.selected_id
                self.grid.addWidget(tile, i // cols, i % cols)
                tile.show()
                if cam.id not in self.workers:
                    w = StreamWorker(cam, self.settings.max_fps)
                    tile.attach(w)
                    self.workers[cam.id] = w
                    w.start()
            for r in range(rows):
                self.grid.setRowStretch(r, 1)
            for c in range(cols):
                self.grid.setColumnStretch(c, 1)
            # keep empty cells from collapsing
            for i in range(len(visible), rows * cols):
                filler = QWidget()
                filler.setStyleSheet("background:#111215;")
                self._fillers.append(filler)
                self.grid.addWidget(filler, i // cols, i % cols)

        self.page_label.setText(" single view " if self.solo_id else f" {self.page + 1}/{pages} ")
        multi = pages > 1 and not self.solo_id
        self.prev_act.setEnabled(multi)
        self.next_act.setEnabled(multi)
        self._clip.set_workers(self.workers)
        self._update_status()

    def _restart_stream(self, cid):
        tile = self.tiles.get(cid)
        if tile:
            tile.detach()
            self.workers.pop(cid, None)
            tile.setParent(None)
            tile.deleteLater()
            del self.tiles[cid]
        self.refresh_grid()

    # ---------------- actions
    def _cam(self, cid):
        return next((c for c in self.cameras if c.id == cid), None)

    def _select(self, cid):
        self.selected_id = cid
        for tid, t in self.tiles.items():
            sel = tid == cid
            if t.is_selected != sel:
                t.is_selected = sel
                t.update()
        for i in range(self.cam_list.count()):
            it = self.cam_list.item(i)
            if it.data(Qt.ItemDataRole.UserRole) == cid and self.cam_list.currentItem() is not it:
                self.cam_list.blockSignals(True)
                self.cam_list.setCurrentItem(it)
                self.cam_list.blockSignals(False)

    def add_camera(self):
        dlg = CameraDialog(self)
        if dlg.exec():
            cam = dlg.camera()
            self.cameras.append(cam)
            self.selected_id = cam.id
            self._save()
            self._populate_list()
            self.refresh_grid()

    def bulk_add(self):
        existing = set()
        for c in self.cameras:
            try:
                existing.add(urlsplit(c.url).hostname or c.url)
            except ValueError:
                pass
        dlg = BulkAddDialog(existing, self)
        if dlg.exec():
            new = dlg.cameras()
            if not new:
                return
            self.cameras.extend(new)
            self._save()
            self._populate_list()
            self.refresh_grid()
            self.statusBar().showMessage(f"Added {len(new)} camera(s).", 6000)

    def edit_camera(self, cid):
        cam = self._cam(cid)
        if not cam:
            QMessageBox.information(self, APP_NAME, "Select a camera first.")
            return
        w = self.workers.get(cid)
        frame = w.snapshot() if w else None
        dlg = CameraDialog(self, cam, frame=frame)
        if dlg.exec():
            new = dlg.camera()
            idx = self.cameras.index(cam)
            self.cameras[idx] = new
            self._save()
            self._populate_list()
            if new.source() != cam.source() or new.transport != cam.transport or not self._apply_live(new):
                self._restart_stream(cid)

    def _apply_live(self, cam: Camera) -> bool:
        """Hand new settings to a running stream without reconnecting; the detector starts over."""
        w, tile = self.workers.get(cam.id), self.tiles.get(cam.id)
        if not w or not tile:
            return False
        w.cam = cam
        tile._container_score = None        # the old score belongs to the old settings
        self.refresh_grid()
        tile.update()
        return True

    def _empty_lanes_changed(self, cid):
        cam = self._cam(cid)
        new = replace(cam)                  # a new object makes the detector reload the pictures
        self.cameras[self.cameras.index(cam)] = new
        self._apply_live(new)

    def _set_empty_lane(self, cid):
        w = self.workers.get(cid)
        frame = w.snapshot() if w else None
        if frame is None:
            self.statusBar().showMessage("No frame available yet for that camera.", 4000)
            return
        try:
            save_empty_lane(cid, frame)
        except OSError as exc:
            QMessageBox.warning(self, APP_NAME, f"Could not save the empty-lane picture: {exc}")
            return
        self._empty_lanes_changed(cid)
        self.statusBar().showMessage(
            f"Saved as empty lane ({len(empty_lane_files(cid))} of {MAX_EMPTY_LANES} pictures).", 6000)

    def _clear_empty_lanes(self, cid):
        if QMessageBox.question(self, APP_NAME, "Delete this camera's empty-lane pictures?"
                                ) != QMessageBox.StandardButton.Yes:
            return
        for path in empty_lane_files(cid):
            path.unlink(missing_ok=True)
        self._empty_lanes_changed(cid)

    def remove_camera(self, cid):
        cam = self._cam(cid)
        if not cam:
            QMessageBox.information(self, APP_NAME, "Select a camera first.")
            return
        if QMessageBox.question(self, APP_NAME, f"Remove “{cam.name}”?") != QMessageBox.StandardButton.Yes:
            return
        self.cameras.remove(cam)
        if self.solo_id == cid:
            self.solo_id = None
        self.selected_id = None
        self._save()
        self._populate_list()
        self.refresh_grid()

    def _toggle_solo(self, cid):
        self.solo_id = None if self.solo_id else cid
        self.refresh_grid()

    def _escape(self):
        if self.solo_id:
            self.solo_id = None
            self.refresh_grid()
        elif self.isFullScreen():
            self.toggle_fullscreen()

    def _layout_changed(self, text):
        self.settings.layout = text
        self.page = 0
        self.solo_id = None
        self._save()
        self.refresh_grid()

    def _change_page(self, delta):
        _, _, _, pages = self._visible_cameras()
        self.page = (self.page + delta) % pages
        self.refresh_grid()

    def _tile_menu(self, cid, pos):
        m = QMenu(self)
        m.addAction("Single view" if not self.solo_id else "Back to grid", lambda: self._toggle_solo(cid))
        m.addAction("Snapshot", lambda: self._snapshot(cid, notify=True))
        m.addAction("Reconnect", lambda: self._restart_stream(cid))
        m.addSeparator()
        n = len(empty_lane_files(cid))
        m.addAction(f"Set as empty lane ({n} saved)", lambda: self._set_empty_lane(cid))
        if n:
            m.addAction("Clear empty-lane pictures…", lambda: self._clear_empty_lanes(cid))
        m.addSeparator()
        m.addAction("Edit…", lambda: self.edit_camera(cid))
        m.addAction("Hide from grid", lambda: self._hide(cid))
        m.addAction("Remove…", lambda: self.remove_camera(cid))
        m.exec(pos)

    def _hide(self, cid):
        cam = self._cam(cid)
        if cam:
            cam.enabled = False
            if self.solo_id == cid:
                self.solo_id = None
            self._save()
            self._populate_list()
            self.refresh_grid()

    def _snapshot(self, cid, notify=False):
        w = self.workers.get(cid)
        cam = self._cam(cid)
        frame = w.snapshot() if w else None
        if frame is None or cam is None:
            if notify:
                self.statusBar().showMessage("No frame available yet for that camera.", 4000)
            return None
        folder = Path(self.settings.snapshot_dir)
        folder.mkdir(parents=True, exist_ok=True)
        safe = "".join(ch if ch.isalnum() or ch in "-_ " else "_" for ch in cam.name).strip() or "camera"
        path = folder / f"{safe}_{datetime.now():%Y%m%d_%H%M%S}.jpg"
        cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if notify:
            self.statusBar().showMessage(f"Saved {path}", 6000)
        return path

    def snapshot_selected(self):
        cid = self.selected_id or self.solo_id
        if not cid or cid not in self.workers:
            self.statusBar().showMessage("Click a tile to select a camera first.", 4000)
            return
        self._snapshot(cid, notify=True)

    def snapshot_all(self):
        saved = [p for p in (self._snapshot(cid) for cid in list(self.workers)) if p]
        self.statusBar().showMessage(
            f"Saved {len(saved)} snapshot(s) to {self.settings.snapshot_dir}" if saved
            else "No frames available yet.", 6000)

    def reconnect_all(self):
        for cid in list(self.tiles):
            t = self.tiles.pop(cid)
            t.detach()
            t.setParent(None)
            t.deleteLater()
        self.workers.clear()
        self.refresh_grid()

    def toggle_sidebar(self):
        self.settings.show_sidebar = not self.sidebar.isVisible()
        self.sidebar.setVisible(self.settings.show_sidebar)
        self._save()

    def toggle_fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
            for tb in self.findChildren(QToolBar):
                tb.setVisible(True)
            self.statusBar().setVisible(True)
            self.sidebar.setVisible(self.settings.show_sidebar)
        else:
            for tb in self.findChildren(QToolBar):
                tb.setVisible(False)
            self.statusBar().setVisible(False)
            self.sidebar.setVisible(False)
            self.showFullScreen()

    def open_settings(self):
        dlg = SettingsDialog(self.settings, self)
        if dlg.exec():
            old_fps = self.settings.max_fps
            dlg.apply_to(self.settings)
            self._save()
            if self.settings.max_fps != old_fps:
                for w in self.workers.values():
                    w.max_fps = self.settings.max_fps
            self._clip.min_fps = self.settings.min_detect_fps
            for t in self.tiles.values():
                t.min_fps = self.settings.min_detect_fps
                t.keep_aspect = self.settings.keep_aspect
                t.show_overlay = self.settings.show_overlay
                t.update()

    def _on_clip_score(self, cid: str, score: float, lane: bool):
        tile = self.tiles.get(cid)
        if tile:
            tile.set_container_score(score, lane)

    def _on_clip_saved(self, cid: str, path: str):
        cam = self._cam(cid)
        name = cam.name if cam else cid
        self.statusBar().showMessage(f"Detected ({name}) -> {path}", 6000)

    def _update_status(self):
        live = sum(1 for t in self.tiles.values() if t._state == "live")
        shown = sum(1 for c in self.cameras if c.enabled)
        self.stats_label.setText(
            f"{len(self.cameras)} cameras · {shown} enabled · {len(self.tiles)} streaming · {live} live  ")

    def _save(self):
        try:
            save_config(self.settings, self.cameras)
        except OSError as exc:
            self.statusBar().showMessage(f"Could not save config: {exc}", 6000)

    def closeEvent(self, e):
        self._clip.stop()
        self._save()
        for t in self.tiles.values():
            t.detach()          # threads are daemons; they exit with the process
        super().closeEvent(e)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()