"""OpenCV HUD overlay for live tracking visualization, FPS, and latency."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from gestureforge.config import HudConfig
from gestureforge.metrics import MetricsSnapshot
from gestureforge.trackers.base import HandDetection, PoseDetection
from gestureforge.trackers.hands import HAND_CONNECTIONS
from gestureforge.trackers.pose import POSE_CONNECTIONS


@dataclass(slots=True)
class HudState:
    """Current UI/pipeline state displayed on the HUD."""

    mode: str = "mouse_parity"
    paused: bool = False
    dry_run: bool = False
    killed: bool = False
    status_text: str = "IDLE"
    active_region: tuple[float, float, float, float] | None = None  # x0, y0, x1, y1 in [0, 1]
    cursor_norm: tuple[float, float] | None = None
    pinch_active: bool = False


class HudRenderer:
    """Draws non-destructive telemetry and landmark skeletons onto a frame copy."""

    def __init__(self, config: HudConfig) -> None:
        self._config = config

    def render(
        self,
        bgr_image: np.ndarray,
        metrics: MetricsSnapshot,
        state: HudState,
        hands: list[HandDetection] | None = None,
        poses: list[PoseDetection] | None = None,
    ) -> np.ndarray:
        """Render HUD overlays onto a copy of ``bgr_image``."""
        canvas = bgr_image.copy()
        height, width = canvas.shape[:2]

        if self._config.show_active_region and state.active_region is not None:
            x0, y0, x1, y1 = state.active_region
            p1 = (int(x0 * width), int(y0 * height))
            p2 = (int(x1 * width), int(y1 * height))
            cv2.rectangle(canvas, p1, p2, (200, 140, 40), 2)

        if self._config.show_landmarks:
            if hands:
                for hand in hands:
                    self._draw_hand(canvas, hand, width, height)
            if poses:
                for pose in poses:
                    self._draw_pose(canvas, pose, width, height)

        if state.cursor_norm is not None:
            cx = int(state.cursor_norm[0] * width)
            cy = int(state.cursor_norm[1] * height)
            color = (0, 220, 120) if state.pinch_active else (255, 180, 0)
            cv2.circle(canvas, (cx, cy), 10, color, cv2.FILLED)

        self._draw_telemetry_banner(canvas, metrics, state)
        return canvas

    @staticmethod
    def _draw_hand(
        canvas: np.ndarray,
        hand: HandDetection,
        width: int,
        height: int,
    ) -> None:
        pts = [
            (int(lm[0] * width), int(lm[1] * height))
            for lm in hand.landmarks
        ]
        for start, end in HAND_CONNECTIONS:
            if start < len(pts) and end < len(pts):
                cv2.line(canvas, pts[start], pts[end], (180, 180, 180), 2)
        for idx, pt in enumerate(pts):
            color = (0, 255, 180) if idx in (4, 8, 12) else (255, 120, 60)
            cv2.circle(canvas, pt, 4, color, cv2.FILLED)

    @staticmethod
    def _draw_pose(
        canvas: np.ndarray,
        pose: PoseDetection,
        width: int,
        height: int,
    ) -> None:
        pts = [
            (int(lm[0] * width), int(lm[1] * height))
            for lm in pose.landmarks
        ]
        for start, end in POSE_CONNECTIONS:
            if start < len(pts) and end < len(pts):
                if pose.visibility[start] > 0.3 and pose.visibility[end] > 0.3:
                    cv2.line(canvas, pts[start], pts[end], (100, 220, 255), 2)
        for idx, pt in enumerate(pts):
            if pose.visibility[idx] > 0.3:
                cv2.circle(canvas, pt, 4, (0, 200, 255), cv2.FILLED)

    def _draw_telemetry_banner(
        self,
        canvas: np.ndarray,
        metrics: MetricsSnapshot,
        state: HudState,
    ) -> None:
        margin = self._config.overlay_margin_px
        scale = self._config.fps_font_scale
        cv2.rectangle(canvas, (8, 8), (430, 108), (20, 20, 26), cv2.FILLED)

        line1 = (
            f"Mode: {state.mode} | FPS: {metrics.fps:4.1f} | "
            f"Lat: {metrics.total_latency_ms:4.1f} ms"
        )
        line2 = (
            f"Track: {metrics.track_latency_ms:4.1f} ms | "
            f"Action: {metrics.action_latency_ms:4.1f} ms | {state.status_text}"
        )
        badges: list[str] = []
        if state.killed:
            badges.append("KILLED")
        elif state.paused:
            badges.append("PAUSED")
        else:
            badges.append("ACTIVE")
        if state.dry_run:
            badges.append("DRY-RUN")
        line3 = f"State: {' / '.join(badges)} | [P] Pause  [Q/Esc] Quit"

        status_color = (0, 110, 255) if state.paused else (80, 235, 130)
        if state.killed:
            status_color = (60, 60, 255)

        cv2.putText(
            canvas, line1, (margin, 32), cv2.FONT_HERSHEY_SIMPLEX, scale, (240, 240, 245), 1
        )
        cv2.putText(
            canvas, line2, (margin, 60), cv2.FONT_HERSHEY_SIMPLEX, scale * 0.85, (190, 205, 220), 1
        )
        cv2.putText(
            canvas, line3, (margin, 90), cv2.FONT_HERSHEY_SIMPLEX, scale * 0.82, status_color, 1
        )
