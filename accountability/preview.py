"""Thread-safe live MJPEG preview hub with on-demand encoding and optional overlays."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Iterator

import cv2
import numpy as np

from accountability.zones import Detection, ZoneConfig


ZONE_COLORS_BGR = {
    "active": (136, 168, 77),     # matches dashboard --chart-1 (#4da888) in BGR
    "idle": (93, 154, 212),       # matches dashboard --chart-2 (#d49a5d) in BGR
    "away": (140, 140, 140),
    "room_other": (120, 220, 80),
}


@dataclass(frozen=True)
class PreviewOverlayState:
    """Snapshot of the latest YOLO detection result drawn onto live preview frames."""

    config: ZoneConfig
    detections: tuple[Detection, ...]
    winning_det: Detection | None
    raw_state: str
    raw_source: str
    confirmed_state: str | None
    idle_occ: float | None
    idle_occ_threshold: float
    pending_state: str | None = None
    pending_count: int = 0
    confirm_count: int = 1
    updated_at: datetime | None = None


def draw_overlay(frame: np.ndarray, state: PreviewOverlayState) -> np.ndarray:
    """Render calibrated zones, latest detections, and a compact status bar onto frame."""
    h, w = frame.shape[:2]
    canvas = frame.copy()
    overlay = frame.copy()

    font_scale_zone = max(0.38, min(0.55, w / 1180.0))
    font_scale_det = max(0.34, min(0.50, w / 1280.0))
    line_thick = 1 if w < 900 else 2

    # Zone polygons
    for name, pts_norm in state.config.zones.items():
        color = ZONE_COLORS_BGR.get(name, (180, 180, 180))
        pts_px = np.array(
            [[int(round(px * w)), int(round(py * h))] for px, py in pts_norm],
            dtype=np.int32,
        )
        cv2.fillPoly(overlay, [pts_px], color)
        cv2.polylines(canvas, [pts_px], isClosed=True, color=color, thickness=line_thick)
        cv2.putText(
            canvas,
            f"{name} (>={state.config.threshold_for(name):.2f})",
            (int(pts_px[0][0]) + 2, max(16, int(pts_px[0][1]) - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale_zone,
            color,
            1,
            cv2.LINE_AA,
        )

    cv2.addWeighted(overlay, 0.16, canvas, 0.84, 0, canvas)

    # Latest YOLO person boxes & torso anchors
    for det in state.detections:
        x1, y1, x2, y2 = det.to_pixels(w, h)
        is_winner = det == state.winning_det
        below_min = det.confidence < state.config.min_confidence
        if is_winner:
            box_color = (80, 255, 80)
        elif below_min:
            box_color = (110, 110, 180)
        else:
            box_color = (170, 170, 170)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2 if is_winner else 1)
        ax = int(round(det.anchor[0] * w))
        ay = int(round(det.anchor[1] * h))
        cv2.circle(canvas, (ax, ay), 4 if is_winner else 3, box_color, -1)
        cv2.putText(
            canvas,
            f"{det.confidence:.2f}",
            (x1 + 2, max(14, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale_det,
            box_color,
            1,
            cv2.LINE_AA,
        )

    # Compact status strip at top
    confirmed = (state.confirmed_state or "...").upper()
    pending = (
        f"  -> {state.pending_state} ({state.pending_count}/{state.confirm_count})"
        if state.pending_state
        else ""
    )
    occ_text = (
        f"  |  occ {state.idle_occ:.2f}/{state.idle_occ_threshold:.2f}"
        if state.idle_occ is not None
        else ""
    )
    bar_h = max(24, int(round(h * 0.075)))
    hud = canvas.copy()
    cv2.rectangle(hud, (0, 0), (w, bar_h), (18, 18, 20), -1)
    cv2.addWeighted(hud, 0.72, canvas, 0.28, 0, canvas)
    state_color = ZONE_COLORS_BGR.get(state.confirmed_state or "", (235, 235, 235))
    cv2.putText(
        canvas,
        f"{confirmed}  |  raw: {state.raw_state} [{state.raw_source}]{pending}{occ_text}",
        (8, int(round(bar_h * 0.68))),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.36, min(0.54, w / 1150.0)),
        state_color,
        1,
        cv2.LINE_AA,
    )
    return canvas


def _resize_to_width(frame: np.ndarray, target_width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if target_width <= 0 or w <= target_width:
        return frame
    new_h = max(1, int(round(h * (target_width / w))))
    return cv2.resize(frame, (target_width, new_h), interpolation=cv2.INTER_LINEAR)


def _encode_jpeg(frame: np.ndarray, quality: int) -> bytes | None:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return None
    return buf.tobytes()


class LivePreviewHub:
    """Distributes resized MJPEG frames to dashboard clients only while someone watches."""

    def __init__(
        self,
        *,
        fps: float = 15.0,
        target_width: int = 640,
        jpeg_quality: int = 75,
    ) -> None:
        self.fps = max(1.0, float(fps))
        self.target_width = int(target_width)
        self.jpeg_quality = max(30, min(95, int(jpeg_quality)))

        self._cond = threading.Condition()
        self._raw_clients = 0
        self._overlay_clients = 0
        self._raw_jpeg: bytes | None = None
        self._overlay_jpeg: bytes | None = None
        self._raw_seq = 0
        self._overlay_seq = 0
        self._overlay_state: PreviewOverlayState | None = None
        self._closed = False

    @property
    def frame_interval(self) -> float:
        return 1.0 / self.fps

    @property
    def has_clients(self) -> bool:
        with self._cond:
            return (not self._closed) and (self._raw_clients > 0 or self._overlay_clients > 0)

    @property
    def is_closed(self) -> bool:
        with self._cond:
            return self._closed

    def wait_for_clients(self, timeout: float = 0.5) -> bool:
        """Block until at least one client connects, the hub closes, or timeout expires."""
        with self._cond:
            if not self._closed and self._raw_clients == 0 and self._overlay_clients == 0:
                self._cond.wait(timeout=timeout)
            return (not self._closed) and (self._raw_clients > 0 or self._overlay_clients > 0)

    @contextmanager
    def subscribe(self, overlay: bool = False) -> Iterator[None]:
        """Track an active MJPEG viewer connection so capture/encoding stays idle when closed."""
        with self._cond:
            if overlay:
                self._overlay_clients += 1
            else:
                self._raw_clients += 1
            self._cond.notify_all()
        try:
            yield
        finally:
            with self._cond:
                if overlay:
                    self._overlay_clients = max(0, self._overlay_clients - 1)
                else:
                    self._raw_clients = max(0, self._raw_clients - 1)
                if self._raw_clients == 0:
                    self._raw_jpeg = None
                if self._overlay_clients == 0:
                    self._overlay_jpeg = None
                self._cond.notify_all()

    def set_overlay_state(self, state: PreviewOverlayState) -> None:
        """Update the latest YOLO detection overlay metadata used for live frames."""
        with self._cond:
            self._overlay_state = state

    def publish_frame(self, frame: np.ndarray) -> None:
        """Resize and JPEG-encode frame only for the stream variant(s) with active clients."""
        with self._cond:
            if self._closed:
                return
            want_raw = self._raw_clients > 0
            want_overlay = self._overlay_clients > 0
            overlay_state = self._overlay_state

        if not (want_raw or want_overlay):
            return

        small = _resize_to_width(frame, self.target_width)
        raw_bytes = _encode_jpeg(small, self.jpeg_quality) if want_raw else None
        overlay_bytes = None
        if want_overlay:
            drawn = draw_overlay(small, overlay_state) if overlay_state is not None else small
            overlay_bytes = _encode_jpeg(drawn, self.jpeg_quality)

        with self._cond:
            if self._closed:
                return
            updated = False
            if raw_bytes is not None and self._raw_clients > 0:
                self._raw_jpeg = raw_bytes
                self._raw_seq += 1
                updated = True
            if overlay_bytes is not None and self._overlay_clients > 0:
                self._overlay_jpeg = overlay_bytes
                self._overlay_seq += 1
                updated = True
            if updated:
                self._cond.notify_all()

    def wait_for_frame(
        self, last_seq: int, *, overlay: bool = False, timeout: float = 1.0
    ) -> tuple[int, bytes | None]:
        """Wait for a frame newer than last_seq; returns (seq, jpeg_bytes_or_None)."""
        with self._cond:
            def current() -> tuple[int, bytes | None]:
                if overlay:
                    return (self._overlay_seq, self._overlay_jpeg)
                return (self._raw_seq, self._raw_jpeg)

            seq, data = current()
            if not self._closed and (seq == last_seq or data is None):
                self._cond.wait(timeout=timeout)
                seq, data = current()
            if self._closed:
                return (seq, None)
            if seq == last_seq or data is None:
                return (last_seq, None)
            return (seq, data)

    def close(self) -> None:
        """Wake all waiting capture/stream threads so shutdown completes immediately."""
        with self._cond:
            self._closed = True
            self._raw_jpeg = None
            self._overlay_jpeg = None
            self._cond.notify_all()
