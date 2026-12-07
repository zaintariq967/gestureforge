"""Base tracker interfaces, landmark structures, and MediaPipe asset management."""

from __future__ import annotations

import logging
import ssl
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Generic, TypeVar

import certifi
import numpy as np

logger = logging.getLogger(__name__)

TResult = TypeVar("TResult")


@dataclass(slots=True)
class HandDetection:
    """Normalized and world 3D landmarks for a single detected hand."""

    landmarks: np.ndarray  # shape (21, 3) normalized [x, y, z]
    world_landmarks: np.ndarray  # shape (21, 3) metric [x, y, z]
    handedness: str  # "Left", "Right", or "Unknown"
    score: float


@dataclass(slots=True)
class PoseDetection:
    """Normalized and world 3D landmarks for a single detected body pose."""

    landmarks: np.ndarray  # shape (33, 3) normalized [x, y, z]
    world_landmarks: np.ndarray  # shape (33, 3) metric [x, y, z]
    visibility: np.ndarray  # shape (33,) float32 visibility scores
    presence: np.ndarray  # shape (33,) float32 presence scores

    @property
    def bounding_area(self) -> float:
        """Approximate normalized 2D bounding-box area for largest-person selection."""
        xs = self.landmarks[:, 0]
        ys = self.landmarks[:, 1]
        width = float(np.max(xs) - np.min(xs))
        height = float(np.max(ys) - np.min(ys))
        return max(0.0, width * height)


@dataclass(slots=True)
class TrackingFrame:
    """Combined tracker outputs for a single video frame."""

    timestamp_ms: int
    hands: list[HandDetection] = field(default_factory=list)
    poses: list[PoseDetection] = field(default_factory=list)


class BaseTracker(ABC, Generic[TResult]):
    """Abstract base class for vision landmark trackers."""

    def __init__(self) -> None:
        self._last_timestamp_ms = 0

    def _next_monotonic_timestamp(self, timestamp_ms: int) -> int:
        """Ensure MediaPipe VIDEO mode receives strictly increasing timestamps."""
        ts = max(int(timestamp_ms), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = ts
        return ts

    @abstractmethod
    def process(self, bgr_image: np.ndarray, timestamp_ms: int) -> TResult:
        """Run landmark inference on a BGR image."""

    @abstractmethod
    def close(self) -> None:
        """Release underlying tracker resources."""

    def __enter__(self) -> "BaseTracker[TResult]":
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()


def ensure_model_asset(
    model_path: str | Path,
    model_url: str,
    auto_download: bool = True,
) -> Path:
    """Ensure a MediaPipe ``.task`` model file exists locally.

    Downloads the official MediaPipe asset atomically if ``auto_download`` is enabled.
    """
    path = Path(model_path)
    if path.exists() and path.stat().st_size > 0:
        return path

    if not auto_download:
        raise FileNotFoundError(
            f"Missing MediaPipe model asset at '{path}'. "
            f"Enable auto_download_models or download manually from: {model_url}"
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    logger.info("Downloading MediaPipe model asset to %s ...", path)
    ssl_ctx = ssl.create_default_context(cafile=certifi.where())
    try:
        with urllib.request.urlopen(model_url, context=ssl_ctx, timeout=60) as resp:
            data = resp.read()
        if not data:
            raise RuntimeError(f"Empty response downloading model from {model_url}")
        tmp_path.write_bytes(data)
        tmp_path.replace(path)
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to download MediaPipe model asset from {model_url}: {exc}"
        ) from exc

    logger.info("Downloaded %s (%d bytes)", path, path.stat().st_size)
    return path
