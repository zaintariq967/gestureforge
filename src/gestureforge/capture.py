"""Threaded latest-frame camera capture with failure and reconnect handling."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from gestureforge.config import CaptureConfig

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class CapturedFrame:
    """Container for a single captured camera frame and its timing metadata."""

    image: np.ndarray
    sequence_id: int
    captured_at: float
    timestamp_ms: int


CaptureFactory = Callable[[int], cv2.VideoCapture]


def _default_capture_factory(camera_index: int) -> cv2.VideoCapture:
    """Open an OpenCV VideoCapture for the given camera index."""
    return cv2.VideoCapture(camera_index)


class CameraCapture:
    """Background-threaded camera reader keeping only the freshest frame.

    Never writes frames to disk. Handles read failures, camera disconnects, and
    clean resource release.
    """

    def __init__(
        self,
        config: CaptureConfig,
        capture_factory: CaptureFactory | None = None,
    ) -> None:
        self._config = config
        self._factory = capture_factory or _default_capture_factory
        self._cap: cv2.VideoCapture | None = None
        self._lock = threading.Lock()
        self._frame_ready = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest: CapturedFrame | None = None
        self._sequence_id = 0
        self._start_time = time.perf_counter()
        self._consecutive_failures = 0
        self._last_error: str | None = None
        self._is_connected = False

    @property
    def is_connected(self) -> bool:
        """Return whether the camera device is currently open and yielding frames."""
        return self._is_connected

    @property
    def last_error(self) -> str | None:
        """Return the most recent capture error message, if any."""
        return self._last_error

    def start(self) -> None:
        """Open the camera and start the background capture thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._start_time = time.perf_counter()
        self._open_camera()
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="gestureforge-capture",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop the capture thread and release the camera handle."""
        self._stop_event.set()
        self._frame_ready.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        self._release_camera()

    def __enter__(self) -> "CameraCapture":
        self.start()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.stop()

    def read_latest(self, timeout: float = 0.5) -> CapturedFrame | None:
        """Return the latest unread frame, waiting up to ``timeout`` seconds."""
        if not self._frame_ready.wait(timeout=timeout):
            return None
        with self._lock:
            frame = self._latest
            self._latest = None
            self._frame_ready.clear()
            return frame

    def _open_camera(self) -> bool:
        """Initialize the underlying VideoCapture and apply resolution/FPS."""
        self._release_camera()
        try:
            cap = self._factory(self._config.camera_index)
        except Exception as exc:  # pragma: no cover - defensive
            self._last_error = f"Camera open exception: {exc}"
            self._is_connected = False
            logger.error(self._last_error)
            return False

        if cap is None or not cap.isOpened():
            self._last_error = f"Unable to open camera index {self._config.camera_index}"
            self._is_connected = False
            if cap is not None:
                cap.release()
            logger.warning(self._last_error)
            return False

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self._config.width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self._config.height))
        cap.set(cv2.CAP_PROP_FPS, float(self._config.target_fps))
        self._cap = cap
        self._consecutive_failures = 0
        self._last_error = None
        self._is_connected = True
        logger.info(
            "Camera %d opened (%dx%d @ %d FPS target)",
            self._config.camera_index,
            self._config.width,
            self._config.height,
            self._config.target_fps,
        )
        return True

    def _release_camera(self) -> None:
        """Release the underlying VideoCapture if currently held."""
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None
        self._is_connected = False

    def _capture_loop(self) -> None:
        """Continuously grab frames and overwrite the single-slot buffer."""
        while not self._stop_event.is_set():
            if self._cap is None or not self._cap.isOpened():
                if not self._open_camera():
                    self._stop_event.wait(self._config.reconnect_delay_seconds)
                    continue

            ok, frame = self._cap.read()
            if not ok or frame is None or frame.size == 0:
                self._consecutive_failures += 1
                self._last_error = (
                    f"Frame read failed ({self._consecutive_failures}/"
                    f"{self._config.max_read_failures})"
                )
                if self._consecutive_failures >= self._config.max_read_failures:
                    logger.warning("Max camera read failures reached; reconnecting.")
                    self._release_camera()
                    self._stop_event.wait(self._config.reconnect_delay_seconds)
                else:
                    time.sleep(0.005)
                continue

            self._consecutive_failures = 0
            self._last_error = None
            self._is_connected = True

            if self._config.flip_horizontal:
                frame = cv2.flip(frame, 1)

            now = time.perf_counter()
            self._sequence_id += 1
            timestamp_ms = max(1, int((now - self._start_time) * 1000.0))

            captured = CapturedFrame(
                image=frame,
                sequence_id=self._sequence_id,
                captured_at=now,
                timestamp_ms=timestamp_ms,
            )
            with self._lock:
                self._latest = captured
                self._frame_ready.set()
