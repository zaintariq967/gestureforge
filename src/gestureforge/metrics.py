"""Rolling FPS and per-stage latency metrics."""

from __future__ import annotations

import statistics
import time
from collections import deque
from dataclasses import dataclass


@dataclass(slots=True)
class MetricsSnapshot:
    """Summary of current throughput and pipeline latency."""

    fps: float
    total_latency_ms: float
    track_latency_ms: float
    action_latency_ms: float
    p95_latency_ms: float


class LatencyMetrics:
    """Tracks rolling FPS and stage timings using bounded deques."""

    def __init__(self, window_size: int = 30) -> None:
        self._window_size = max(2, window_size)
        self._frame_times: deque[float] = deque(maxlen=self._window_size)
        self._total_ms: deque[float] = deque(maxlen=self._window_size)
        self._track_ms: deque[float] = deque(maxlen=self._window_size)
        self._action_ms: deque[float] = deque(maxlen=self._window_size)

    def record(
        self,
        captured_at: float,
        track_duration_s: float,
        action_duration_s: float,
        completed_at: float | None = None,
    ) -> MetricsSnapshot:
        """Record timing for one processed frame and return an updated snapshot."""
        now = completed_at if completed_at is not None else time.perf_counter()
        self._frame_times.append(now)
        self._total_ms.append(max(0.0, (now - captured_at) * 1000.0))
        self._track_ms.append(max(0.0, track_duration_s * 1000.0))
        self._action_ms.append(max(0.0, action_duration_s * 1000.0))
        return self.snapshot()

    def snapshot(self) -> MetricsSnapshot:
        """Compute rolling FPS and latency averages."""
        fps = 0.0
        if len(self._frame_times) >= 2:
            elapsed = self._frame_times[-1] - self._frame_times[0]
            if elapsed > 0.0:
                fps = (len(self._frame_times) - 1) / elapsed

        total = statistics.fmean(self._total_ms) if self._total_ms else 0.0
        track = statistics.fmean(self._track_ms) if self._track_ms else 0.0
        action = statistics.fmean(self._action_ms) if self._action_ms else 0.0
        p95 = 0.0
        if self._total_ms:
            ordered = sorted(self._total_ms)
            idx = min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))
            p95 = ordered[idx]

        return MetricsSnapshot(
            fps=fps,
            total_latency_ms=total,
            track_latency_ms=track,
            action_latency_ms=action,
            p95_latency_ms=p95,
        )
