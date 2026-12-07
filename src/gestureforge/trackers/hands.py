"""MediaPipe Tasks HandLandmarker wrapper."""

from __future__ import annotations

import logging

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.core import base_options
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    HandLandmarksConnections,
    RunningMode,
)

from gestureforge.config import HandTrackerConfig
from gestureforge.trackers.base import BaseTracker, HandDetection, ensure_model_asset

logger = logging.getLogger(__name__)

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = tuple(
    (conn.start, conn.end) for conn in HandLandmarksConnections.HAND_CONNECTIONS
)


class HandTracker(BaseTracker[list[HandDetection]]):
    """Tracks up to ``num_hands`` hands using MediaPipe Tasks HandLandmarker."""

    def __init__(
        self,
        config: HandTrackerConfig,
        auto_download: bool = True,
    ) -> None:
        super().__init__()
        self._config = config
        model_path = ensure_model_asset(
            model_path=config.model_path,
            model_url=config.model_url,
            auto_download=auto_download,
        )
        options = HandLandmarkerOptions(
            base_options=base_options.BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.VIDEO,
            num_hands=config.num_hands,
            min_hand_detection_confidence=config.min_hand_detection_confidence,
            min_hand_presence_confidence=config.min_hand_presence_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
        )
        self._landmarker = HandLandmarker.create_from_options(options)
        logger.info(
            "Initialized HandLandmarker (num_hands=%d, model=%s)",
            config.num_hands,
            model_path,
        )

    def process(self, bgr_image: np.ndarray, timestamp_ms: int) -> list[HandDetection]:
        """Detect hands and 21 3D landmarks in a BGR image."""
        if bgr_image is None or bgr_image.size == 0:
            return []

        rgb = np.ascontiguousarray(cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = self._next_monotonic_timestamp(timestamp_ms)
        result = self._landmarker.detect_for_video(mp_image, ts)

        detections: list[HandDetection] = []
        for idx, hand_lms in enumerate(result.hand_landmarks):
            landmarks = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_lms],
                dtype=np.float32,
            )
            if idx < len(result.hand_world_landmarks):
                world = np.array(
                    [[lm.x, lm.y, lm.z] for lm in result.hand_world_landmarks[idx]],
                    dtype=np.float32,
                )
            else:
                world = np.zeros_like(landmarks)

            handedness = "Unknown"
            score = 0.0
            if idx < len(result.handedness) and result.handedness[idx]:
                cat = result.handedness[idx][0]
                handedness = cat.category_name or cat.display_name or "Unknown"
                score = float(cat.score or 0.0)

            detections.append(
                HandDetection(
                    landmarks=landmarks,
                    world_landmarks=world,
                    handedness=handedness,
                    score=score,
                )
            )
        return detections

    def close(self) -> None:
        """Close the MediaPipe HandLandmarker instance."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
