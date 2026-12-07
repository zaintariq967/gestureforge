"""Phase 1 tests for config, threaded capture, trackers, HUD, parity mouse, and metrics."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from gestureforge.actions import ActionExecutor, KillSwitchMonitor
from gestureforge.app import ParityMouseController, is_finger_extended
from gestureforge.capture import CameraCapture
from gestureforge.config import AppConfig, CaptureConfig, HudConfig, MouseParityConfig, load_config
from gestureforge.hud import HudRenderer, HudState
from gestureforge.metrics import LatencyMetrics
from gestureforge.trackers.base import HandDetection, PoseDetection, ensure_model_asset
from gestureforge.trackers.hands import HandTracker
from gestureforge.trackers.pose import PoseTracker


class _FakeVideoCapture:
    """Deterministic fake cv2.VideoCapture for webcam-free testing."""

    def __init__(self, fail_indices: set[int] | None = None, total_open: bool = True) -> None:
        self._opened = total_open
        self._fail_indices = fail_indices or set()
        self._calls = 0

    def isOpened(self) -> bool:  # noqa: N802 - matches OpenCV API
        return self._opened

    def set(self, prop_id: int, value: float) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        self._calls += 1
        if self._calls in self._fail_indices:
            return False, None
        frame = np.full((60, 80, 3), self._calls % 255, dtype=np.uint8)
        time.sleep(0.005)
        return True, frame

    def release(self) -> None:
        self._opened = False


def _make_hand(
    index_extended: bool = True,
    middle_extended: bool = False,
    pinch_distance: float = 0.08,
    rotated_90: bool = False,
) -> HandDetection:
    """Create a synthetic 21-point hand landmark array."""
    lms = np.zeros((21, 3), dtype=np.float32)
    lms[0] = [0.5, 0.8, 0.0]  # wrist
    lms[5] = [0.45, 0.6, 0.0]  # index MCP
    lms[9] = [0.50, 0.6, 0.0]  # middle MCP
    lms[17] = [0.60, 0.62, 0.0]  # pinky MCP

    if index_extended:
        lms[6] = [0.45, 0.48, 0.0]
        lms[8] = [0.45, 0.35, 0.0]
    else:
        lms[6] = [0.45, 0.48, 0.0]
        lms[8] = [0.45, 0.65, 0.0]  # curled back toward palm

    if middle_extended:
        lms[10] = [0.50, 0.48, 0.0]
        lms[12] = [lms[8, 0] + pinch_distance, lms[8, 1], 0.0]
    else:
        lms[10] = [0.50, 0.48, 0.0]
        lms[12] = [0.50, 0.68, 0.0]

    if rotated_90:
        # Rotate 90 degrees around (0.5, 0.5)
        centered = lms[:, :2] - 0.5
        rot = np.stack([-centered[:, 1], centered[:, 0]], axis=1) + 0.5
        lms[:, :2] = rot

    return HandDetection(
        landmarks=lms,
        world_landmarks=lms.copy(),
        handedness="Right",
        score=0.95,
    )


def test_load_config_reads_yaml_and_errors_on_missing() -> None:
    cfg = load_config(Path("config.yaml"))
    assert isinstance(cfg, AppConfig)
    assert cfg.capture.width == 640
    assert cfg.capture.height == 480
    assert cfg.mouse_parity.click_debounce_frames >= 1

    with pytest.raises(FileNotFoundError):
        load_config(Path("nonexistent_config_file.yaml"))


def test_camera_capture_handles_failures_and_latest_frame() -> None:
    cfg = CaptureConfig(
        camera_index=0,
        width=80,
        height=60,
        target_fps=30,
        flip_horizontal=False,
        reconnect_delay_seconds=0.05,
        max_read_failures=2,
    )
    created: list[_FakeVideoCapture] = []

    def factory(_idx: int) -> _FakeVideoCapture:
        fail_set = {1, 2} if not created else set()
        cap = _FakeVideoCapture(fail_indices=fail_set)
        created.append(cap)
        return cap

    with CameraCapture(cfg, capture_factory=factory) as cam:
        frame = cam.read_latest(timeout=1.5)
        assert frame is not None
        assert frame.image.shape == (60, 80, 3)
        assert frame.sequence_id >= 1
        assert len(created) >= 2  # reconnected after 2 consecutive read failures


def test_finger_extension_is_orientation_independent() -> None:
    upright = _make_hand(index_extended=True, middle_extended=False, rotated_90=False)
    sideways = _make_hand(index_extended=True, middle_extended=False, rotated_90=True)

    assert is_finger_extended(upright.landmarks, 5, 6, 8, 0.35) is True
    assert is_finger_extended(sideways.landmarks, 5, 6, 8, 0.35) is True
    assert is_finger_extended(sideways.landmarks, 9, 10, 12, 0.35) is False


def test_parity_mouse_prevents_click_spam(monkeypatch: pytest.MonkeyPatch) -> None:
    executor = ActionExecutor(dry_run=True)
    clicks: list[str] = []
    moves: list[tuple[int, int]] = []

    monkeypatch.setattr(executor, "click_mouse", lambda btn="left", count=1: clicks.append(btn))
    monkeypatch.setattr(executor, "move_mouse", lambda x, y: moves.append((int(x), int(y))) or (int(x), int(y)))

    ctrl = ParityMouseController(MouseParityConfig(), executor)

    # Index only -> move cursor
    status, pinch = ctrl.update(_make_hand(index_extended=True, middle_extended=False), now=1.0)
    assert status == "MOVE"
    assert pinch is False
    assert len(moves) == 1

    # Hold pinch across 6 consecutive frames -> exactly ONE click
    pinch_hand = _make_hand(index_extended=True, middle_extended=True, pinch_distance=0.01)
    for i in range(6):
        ctrl.update(pinch_hand, now=1.1 + i * 0.03)
    assert len(clicks) == 1

    # Release pinch -> then pinch again after cooldown -> second click
    open_hand = _make_hand(index_extended=True, middle_extended=True, pinch_distance=0.10)
    ctrl.update(open_hand, now=1.4)
    ctrl.update(pinch_hand, now=1.6)
    ctrl.update(pinch_hand, now=1.63)
    assert len(clicks) == 2


def test_kill_switch_and_metrics_and_hud() -> None:
    triggered: list[bool] = []
    ks = KillSwitchMonitor(trigger_key="esc", on_trigger=lambda: triggered.append(True))
    assert ks.triggered is False
    ks.trigger()
    assert ks.triggered is True
    assert triggered == [True]

    metrics = LatencyMetrics(window_size=10)
    snap = metrics.record(captured_at=1.0, track_duration_s=0.012, action_duration_s=0.002, completed_at=1.02)
    assert snap.total_latency_ms == pytest.approx(20.0, rel=1e-3)
    assert snap.track_latency_ms == pytest.approx(12.0, rel=1e-3)

    hud = HudRenderer(HudConfig())
    src = np.zeros((240, 320, 3), dtype=np.uint8)
    hand = _make_hand()
    pose = PoseDetection(
        landmarks=np.full((33, 3), 0.5, dtype=np.float32),
        world_landmarks=np.zeros((33, 3), dtype=np.float32),
        visibility=np.ones(33, dtype=np.float32),
        presence=np.ones(33, dtype=np.float32),
    )
    out = hud.render(
        src,
        snap,
        HudState(dry_run=True, active_region=(0.15, 0.15, 0.85, 0.85), cursor_norm=(0.5, 0.5)),
        hands=[hand],
        poses=[pose],
    )
    assert out.shape == src.shape
    assert np.all(src == 0)  # original frame is never mutated


def test_mediapipe_trackers_on_synthetic_frame() -> None:
    cfg = load_config(Path("config.yaml"))
    ensure_model_asset(
        cfg.trackers.hands.model_path,
        cfg.trackers.hands.model_url,
        auto_download=cfg.trackers.auto_download_models,
    )
    ensure_model_asset(
        cfg.trackers.pose.model_path,
        cfg.trackers.pose.model_url,
        auto_download=cfg.trackers.auto_download_models,
    )

    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    with HandTracker(cfg.trackers.hands, auto_download=False) as ht:
        res_h1 = ht.process(blank, timestamp_ms=10)
        res_h2 = ht.process(blank, timestamp_ms=10)  # duplicate timestamp guarded monotonically
        assert isinstance(res_h1, list)
        assert isinstance(res_h2, list)

    with PoseTracker(cfg.trackers.pose, auto_download=False) as pt:
        res_p1 = pt.process(blank, timestamp_ms=10)
        res_p2 = pt.process(blank, timestamp_ms=10)
        assert isinstance(res_p1, list)
        assert isinstance(res_p2, list)
