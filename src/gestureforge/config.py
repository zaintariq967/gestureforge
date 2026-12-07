"""Configuration dataclasses, YAML loader, and logging initialization."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("config.yaml")


@dataclass(slots=True)
class LoggingConfig:
    """Logging formatting and verbosity settings."""

    level: str = "INFO"
    format: str = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


@dataclass(slots=True)
class SafetyConfig:
    """Global safety controls, kill switches, and execution guards."""

    dry_run: bool = False
    kill_switch_key: str = "esc"
    hud_quit_key: str = "q"
    hud_pause_key: str = "p"
    stop_gesture_hold_seconds: float = 2.0
    allow_shell_commands: bool = False


@dataclass(slots=True)
class CaptureConfig:
    """Camera capture thread parameters."""

    camera_index: int = 0
    width: int = 640
    height: int = 480
    target_fps: int = 30
    flip_horizontal: bool = True
    reconnect_delay_seconds: float = 0.5
    max_read_failures: int = 15


@dataclass(slots=True)
class HandTrackerConfig:
    """MediaPipe HandLandmarker settings."""

    model_path: str = "models/hand_landmarker.task"
    model_url: str = (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task"
    )
    num_hands: int = 1
    min_hand_detection_confidence: float = 0.5
    min_hand_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5


@dataclass(slots=True)
class PoseTrackerConfig:
    """MediaPipe PoseLandmarker settings."""

    model_path: str = "models/pose_landmarker_lite.task"
    model_url: str = (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
    )
    num_poses: int = 2
    min_pose_detection_confidence: float = 0.5
    min_pose_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5


@dataclass(slots=True)
class TrackersConfig:
    """Container for vision tracker settings."""

    models_dir: str = "models"
    auto_download_models: bool = True
    hands: HandTrackerConfig = field(default_factory=HandTrackerConfig)
    pose: PoseTrackerConfig = field(default_factory=PoseTrackerConfig)


@dataclass(slots=True)
class MouseParityConfig:
    """Phase 1 mouse-parity mode thresholds (all loaded from YAML)."""

    frame_reduction_ratio: float = 0.15
    ema_smoothing: float = 5.0
    click_pinch_ratio_enter: float = 0.25
    click_pinch_ratio_exit: float = 0.35
    click_debounce_frames: int = 2
    click_cooldown_seconds: float = 0.30
    finger_extension_cos_threshold: float = 0.35


@dataclass(slots=True)
class HudConfig:
    """OpenCV heads-up display parameters."""

    window_name: str = "GestureForge HUD"
    show_landmarks: bool = True
    show_active_region: bool = True
    metrics_window_size: int = 30
    fps_font_scale: float = 0.65
    overlay_margin_px: int = 16


@dataclass(slots=True)
class AppConfig:
    """Root GestureForge application configuration."""

    logging: LoggingConfig = field(default_factory=LoggingConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    trackers: TrackersConfig = field(default_factory=TrackersConfig)
    mouse_parity: MouseParityConfig = field(default_factory=MouseParityConfig)
    hud: HudConfig = field(default_factory=HudConfig)


def _merge_dataclass(cls: type[Any], data: dict[str, Any] | None) -> Any:
    """Instantiate a dataclass from a partial dict, preserving defaults."""
    if not data:
        return cls()
    valid_fields = cls.__dataclass_fields__
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        if key not in valid_fields:
            continue
        field_type = valid_fields[key].type
        if isinstance(value, dict) and hasattr(cls(), key):
            current = getattr(cls(), key)
            if hasattr(current, "__dataclass_fields__"):
                kwargs[key] = _merge_dataclass(type(current), value)
                continue
        kwargs[key] = value
    return cls(**kwargs)


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load GestureForge configuration from a YAML file.

    Args:
        path: Optional path to YAML config. Defaults to ``config.yaml`` if it exists.

    Returns:
        Populated ``AppConfig`` instance.
    """
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        if path is not None:
            raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
        return AppConfig()

    raw: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    trackers_raw = raw.get("trackers") or {}
    hands_cfg = _merge_dataclass(HandTrackerConfig, trackers_raw.get("hands"))
    pose_cfg = _merge_dataclass(PoseTrackerConfig, trackers_raw.get("pose"))
    trackers_cfg = TrackersConfig(
        models_dir=str(trackers_raw.get("models_dir", "models")),
        auto_download_models=bool(trackers_raw.get("auto_download_models", True)),
        hands=hands_cfg,
        pose=pose_cfg,
    )
    return AppConfig(
        logging=_merge_dataclass(LoggingConfig, raw.get("logging")),
        safety=_merge_dataclass(SafetyConfig, raw.get("safety")),
        capture=_merge_dataclass(CaptureConfig, raw.get("capture")),
        trackers=trackers_cfg,
        mouse_parity=_merge_dataclass(MouseParityConfig, raw.get("mouse_parity")),
        hud=_merge_dataclass(HudConfig, raw.get("hud")),
    )


def setup_logging(cfg: LoggingConfig) -> None:
    """Configure root logging from configuration."""
    level = getattr(logging, cfg.level.upper(), logging.INFO)
    logging.basicConfig(level=level, format=cfg.format, force=True)
