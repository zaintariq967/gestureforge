"""MediaPipe Tasks PoseLandmarker wrapper."""

from __future__ import annotations

import logging

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.core import base_options
from mediapipe.tasks.python.vision import (
    PoseLandmarker,
    PoseLandmarkerOptions,
    PoseLandmarksConnections,
    RunningMode,
)

from gestureforge.config import PoseTrackerConfig
from gestureforge.trackers.base import BaseTracker, PoseDetection, ensure_model_asset

logger = logging.getLogger(__name__)

POSE_CONNECTIONS: tuple[tuple[int, int], ...] = tuple(
    (conn.start, conn.end) for conn in PoseLandmarksConnections.POSE_LANDMARKS
)


class PoseTracker(BaseTracker[list[PoseDetection]]):
    """Tracks full-body pose landmarks using MediaPipe Tasks PoseLandmarker."""

    def __init__(
        self,
        config: PoseTrackerConfig,
        auto_download: bool = True,
    ) -> None:
        super().__init__()
        self._config = config
        model_path = ensure_model_asset(
            model_path=config.model_path,
            model_url=config.model_url,
            auto_download=auto_download,
        )
        options = PoseLandmarkerOptions(
            base_options=base_options.BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.VIDEO,
            num_poses=config.num_poses,
            min_pose_detection_confidence=config.min_pose_detection_confidence,
            min_pose_presence_confidence=config.min_pose_presence_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
            output_segmentation_masks=False,
        )
        self._landmarker = PoseLandmarker.create_from_options(options)
        logger.info(
            "Initialized PoseLandmarker (num_poses=%d, model=%s)",
            config.num_poses,
            model_path,
        )

    def process(self, bgr_image: np.ndarray, timestamp_ms: int) -> list[PoseDetection]:
        """Detect body poses and 33 3D landmarks in a BGR image."""
        if bgr_image is None or bgr_image.size == 0:
            return []

        rgb = np.ascontiguousarray(cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = self._next_monotonic_timestamp(timestamp_ms)
        result = self._landmarker.detect_for_video(mp_image, ts)

        detections: list[PoseDetection] = []
        for idx, pose_lms in enumerate(result.pose_landmarks):
            landmarks = np.array(
                [[lm.x, lm.y, lm.z] for lm in pose_lms],
                dtype=np.float32,
            )
            visibility = np.array(
                [float(lm.visibility if lm.visibility is not None else 1.0) for lm in pose_lms],
                dtype=np.float32,
            )
            presence = np.array(
                [float(lm.presence if lm.presence is not None else 1.0) for lm in pose_lms],
                dtype=np.float32,
            )
            if idx < len(result.pose_world_landmarks):
                world = np.array(
                    [[lm.x, lm.y, lm.z] for lm in result.pose_world_landmarks[idx]],
                    dtype=np.float32,
                )
            else:
                world = np.zeros_like(landmarks)

            detections.append(
                PoseDetection(
                    landmarks=landmarks,
                    world_landmarks=world,
                    visibility=visibility,
                    presence=presence,
                )
            )
        return detections

    def close(self) -> None:
        """Close the MediaPipe PoseLandmarker instance."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
