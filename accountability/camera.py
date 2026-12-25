"""Windows-friendly webcam capture helpers for Logitech and other UVC cameras."""

from __future__ import annotations

import platform
import time
from types import TracebackType

import cv2
import numpy as np


_BACKEND_MAP = {
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
    "any": cv2.CAP_ANY,
}


def resolve_backends(preferred: str = "auto") -> list[tuple[str, int]]:
    """Return ordered list of OpenCV capture backends to try."""
    if preferred != "auto":
        if preferred not in _BACKEND_MAP:
            raise ValueError(
                f"Unknown camera backend '{preferred}'. Choose from: auto, {', '.join(_BACKEND_MAP)}"
            )
        return [(preferred, _BACKEND_MAP[preferred])]

    if platform.system() == "Windows":
        # DirectShow is usually faster and more reliable with Logitech webcams on Windows.
        return [("dshow", cv2.CAP_DSHOW), ("msmf", cv2.CAP_MSMF), ("any", cv2.CAP_ANY)]

    return [("any", cv2.CAP_ANY)]


class Camera:
    """Context-managed webcam wrapper with backend fallback and exposure warm-up."""

    def __init__(
        self,
        index: int = 0,
        backend: str = "auto",
        width: int | None = 1280,
        height: int | None = 720,
        warmup_frames: int = 5,
    ) -> None:
        self.index = index
        self.backend = backend
        self.width = width
        self.height = height
        self.warmup_frames = warmup_frames
        self.backend_name: str | None = None
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> Camera:
        if self._cap is not None and self._cap.isOpened():
            return self

        last_error: str | None = None
        for name, flag in resolve_backends(self.backend):
            cap = cv2.VideoCapture(self.index, flag)
            if not cap.isOpened():
                cap.release()
                last_error = f"Backend '{name}' failed to open camera index {self.index}."
                continue

            if self.width:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            if self.height:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

            # Reduce stale frame buffering for low-rate polling.
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            # Discard initial dark/auto-exposure frames common on Logitech webcams.
            ok = False
            for _ in range(max(1, self.warmup_frames)):
                ok, _frame = cap.read()
                if not ok:
                    time.sleep(0.05)

            if not ok:
                cap.release()
                last_error = f"Backend '{name}' opened camera {self.index} but failed to read frames."
                continue

            self._cap = cap
            self.backend_name = name
            return self

        raise RuntimeError(
            last_error or f"Could not open camera index {self.index}."
        )

    def read(self, flush_frames: int = 0) -> np.ndarray:
        """Read the latest frame, optionally grabbing/discarding buffered frames first."""
        if self._cap is None or not self._cap.isOpened():
            raise RuntimeError("Camera is not open.")

        for _ in range(flush_frames):
            self._cap.grab()

        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Failed to read frame from camera index {self.index}.")
        return frame

    @property
    def resolution(self) -> tuple[int, int]:
        """Return actual (width, height) reported by the camera."""
        if self._cap is None or not self._cap.isOpened():
            raise RuntimeError("Camera is not open.")
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (w, h)

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> Camera:
        return self.open()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
