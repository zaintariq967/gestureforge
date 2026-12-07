"""GestureForge CLI and Phase 1 mouse-parity runtime."""

from __future__ import annotations

import argparse
import logging
import math
import time
from typing import Sequence

import cv2
import numpy as np

from gestureforge.actions import ActionExecutor, KillSwitchMonitor
from gestureforge.capture import CameraCapture
from gestureforge.config import AppConfig, MouseParityConfig, load_config, setup_logging
from gestureforge.hud import HudRenderer, HudState
from gestureforge.metrics import LatencyMetrics
from gestureforge.trackers.base import HandDetection
from gestureforge.trackers.hands import HandTracker

logger = logging.getLogger(__name__)

# MediaPipe hand landmark indices
WRIST = 0
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
PINKY_MCP = 17


def is_finger_extended(
    landmarks: np.ndarray,
    mcp_idx: int,
    pip_idx: int,
    tip_idx: int,
    cos_threshold: float,
) -> bool:
    """Orientation-independent finger extension check using 3D bone angle cosine."""
    v1 = landmarks[pip_idx] - landmarks[mcp_idx]
    v2 = landmarks[tip_idx] - landmarks[pip_idx]
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return False
    cos_angle = float(np.dot(v1, v2) / (n1 * n2))
    return cos_angle >= cos_threshold


def normalized_finger_distance(landmarks: np.ndarray, idx_a: int, idx_b: int) -> float:
    """Euclidean distance between two hand landmarks normalized by palm width/length."""
    palm_span = float(np.linalg.norm(landmarks[INDEX_MCP, :2] - landmarks[PINKY_MCP, :2]))
    palm_length = float(np.linalg.norm(landmarks[WRIST, :2] - landmarks[MIDDLE_MCP, :2]))
    scale = max(palm_span, palm_length, 1e-4)
    dist = float(np.linalg.norm(landmarks[idx_a, :2] - landmarks[idx_b, :2]))
    return dist / scale


class ParityMouseController:
    """Phase 1 behavior-parity mouse controller fixing click spam and pixel thresholds."""

    def __init__(self, cfg: MouseParityConfig, executor: ActionExecutor) -> None:
        self._cfg = cfg
        self._executor = executor
        self._prev_x: float | None = None
        self._prev_y: float | None = None
        self._pinching = False
        self._pinch_frames = 0
        self._last_click_time = 0.0

    def reset(self) -> None:
        """Reset transient smoothing and pinch states."""
        self._prev_x = None
        self._prev_y = None
        self._pinching = False
        self._pinch_frames = 0

    def update(self, hand: HandDetection, now: float) -> tuple[str, bool]:
        """Process one hand detection and execute debounced parity mouse actions."""
        lms = hand.landmarks
        index_up = is_finger_extended(
            lms, INDEX_MCP, INDEX_PIP, INDEX_TIP, self._cfg.finger_extension_cos_threshold
        )
        middle_up = is_finger_extended(
            lms, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP, self._cfg.finger_extension_cos_threshold
        )

        margin = self._cfg.frame_reduction_ratio
        span = max(1e-4, 1.0 - 2.0 * margin)

        if index_up and not middle_up:
            self._pinching = False
            self._pinch_frames = 0
            nx = float(np.clip((lms[INDEX_TIP, 0] - margin) / span, 0.0, 1.0))
            ny = float(np.clip((lms[INDEX_TIP, 1] - margin) / span, 0.0, 1.0))
            target_x = nx * (self._executor.screen.width - 1)
            target_y = ny * (self._executor.screen.height - 1)

            if self._prev_x is None or self._prev_y is None:
                sx, sy = target_x, target_y
            else:
                alpha = 1.0 / max(1.0, self._cfg.ema_smoothing)
                sx = self._prev_x + (target_x - self._prev_x) * alpha
                sy = self._prev_y + (target_y - self._prev_y) * alpha
            self._prev_x, self._prev_y = sx, sy
            self._executor.move_mouse(sx, sy)
            return "MOVE", False

        if index_up and middle_up:
            ratio = normalized_finger_distance(lms, INDEX_TIP, MIDDLE_TIP)
            if not self._pinching:
                if ratio <= self._cfg.click_pinch_ratio_enter:
                    self._pinch_frames += 1
                    if self._pinch_frames >= self._cfg.click_debounce_frames:
                        if (now - self._last_click_time) >= self._cfg.click_cooldown_seconds:
                            self._executor.click_mouse("left", count=1)
                            self._last_click_time = now
                        self._pinching = True
                        return "CLICK", True
                else:
                    self._pinch_frames = 0
                return "CLICK_READY", False

            if ratio >= self._cfg.click_pinch_ratio_exit:
                self._pinching = False
                self._pinch_frames = 0
            return "PINCH_HELD", True

        self._pinching = False
        self._pinch_frames = 0
        return "IDLE", False


def run_mouse_parity(
    config: AppConfig,
    show_hud: bool = True,
    max_frames: int | None = None,
) -> int:
    """Run the Phase 1 mouse-parity loop with threaded capture, trackers, and HUD."""
    executor = ActionExecutor(dry_run=config.safety.dry_run)
    controller = ParityMouseController(config.mouse_parity, executor)
    hud = HudRenderer(config.hud)
    metrics = LatencyMetrics(window_size=config.hud.metrics_window_size)

    kill_switch = KillSwitchMonitor(
        trigger_key=config.safety.kill_switch_key,
        on_trigger=executor.release_all,
    )
    kill_switch.start()

    paused = False
    processed = 0
    margin = config.mouse_parity.frame_reduction_ratio
    active_region = (margin, margin, 1.0 - margin, 1.0 - margin)

    try:
        with HandTracker(
            config.trackers.hands,
            auto_download=config.trackers.auto_download_models,
        ) as hand_tracker, CameraCapture(config.capture) as capture:
            while not kill_switch.triggered:
                if max_frames is not None and processed >= max_frames:
                    break

                frame = capture.read_latest(timeout=0.5)
                if frame is None:
                    if show_hud:
                        key = cv2.waitKey(1) & 0xFF
                        if key in (27, ord(config.safety.hud_quit_key.lower())):
                            break
                    continue

                t0 = time.perf_counter()
                hands = hand_tracker.process(frame.image, frame.timestamp_ms)
                track_duration = time.perf_counter() - t0

                t1 = time.perf_counter()
                status_text = "NO_HAND"
                pinch_active = False
                cursor_norm: tuple[float, float] | None = None

                if paused:
                    status_text = "PAUSED"
                    controller.reset()
                elif hands:
                    primary = hands[0]
                    cursor_norm = (
                        float(primary.landmarks[INDEX_TIP, 0]),
                        float(primary.landmarks[INDEX_TIP, 1]),
                    )
                    status_text, pinch_active = controller.update(primary, time.perf_counter())

                action_duration = time.perf_counter() - t1
                snapshot = metrics.record(
                    captured_at=frame.captured_at,
                    track_duration_s=track_duration,
                    action_duration_s=action_duration,
                )
                processed += 1

                if show_hud:
                    hud_state = HudState(
                        mode="mouse_parity",
                        paused=paused,
                        dry_run=config.safety.dry_run,
                        killed=kill_switch.triggered,
                        status_text=status_text,
                        active_region=active_region,
                        cursor_norm=cursor_norm,
                        pinch_active=pinch_active,
                    )
                    rendered = hud.render(
                        bgr_image=frame.image,
                        metrics=snapshot,
                        state=hud_state,
                        hands=hands,
                    )
                    cv2.imshow(config.hud.window_name, rendered)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord(config.safety.hud_quit_key.lower())):
                        kill_switch.trigger()
                        break
                    if key == ord(config.safety.hud_pause_key.lower()):
                        paused = not paused
                        if paused:
                            executor.release_all()
                        logger.info("Pipeline %s", "PAUSED" if paused else "RESUMED")
    finally:
        executor.release_all()
        kill_switch.stop()
        if show_hud:
            cv2.destroyAllWindows()

    final_snap = metrics.snapshot()
    logger.info(
        "Session finished: frames=%d avg_fps=%.1f avg_latency=%.1fms p95=%.1fms",
        processed,
        final_snap.fps,
        final_snap.total_latency_ms,
        final_snap.p95_latency_ms,
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for GestureForge."""
    parser = argparse.ArgumentParser(
        prog="gestureforge",
        description="GestureForge: Personal, trainable hand & body gesture controller.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file (defaults to config.yaml).",
    )
    parser.add_argument(
        "--mode",
        choices=["mouse_parity"],
        default="mouse_parity",
        help="Operating mode.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Override camera device index.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Log intended OS actions without injecting mouse/keyboard events.",
    )
    parser.add_argument(
        "--no-hud",
        action="store_true",
        help="Run without opening the OpenCV HUD window.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum frames to process before exiting.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for GestureForge."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    setup_logging(cfg.logging)

    if args.camera is not None:
        cfg.capture.camera_index = args.camera
    if args.dry_run:
        cfg.safety.dry_run = True

    if args.mode == "mouse_parity":
        return run_mouse_parity(
            config=cfg,
            show_hud=not args.no_hud,
            max_frames=args.max_frames,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
