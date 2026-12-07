<div align="center">

# 🖐️ GestureForge

**A personal, trainable hand & body gesture controller**

Turn any webcam into a real-time, distance-invariant mouse, game controller, and custom gesture automation engine — privacy-first and CPU-only.

![Python](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.21-0097A7?logo=google&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.11-5C3EE8?logo=opencv&logoColor=white)
![Tests](https://img.shields.io/badge/tests-6%20passed%20(pytest)-0A9EDC?logo=pytest&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/phase-1%20complete-blue)

</div>

> **Privacy & Safety Note:** GestureForge never saves video frames to disk. All vision processing runs locally on CPU, and OS input injection is guarded by a global `Esc` kill switch, a HUD pause toggle (`p`), and a `--dry-run` mode. See [Privacy, Safety & Limitations](#-limitations-and-safety-notes).

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Screenshots & Demo](#-screenshots--demo)
- [Privacy & Safety Design](#-privacy--safety-design)
- [Architecture](#-architecture)
- [Getting Started](#-getting-started)
- [Gestures & Controls](#-gestures--controls)
- [Testing & Measured Baseline](#-testing--measured-baseline)
- [Accessibility & Use Cases](#-accessibility--use-cases)
- [Limitations and Safety Notes](#-limitations-and-safety-notes)
- [Roadmap](#-roadmap)
- [License](#-license)

---

## 🎯 Overview

Most webcam gesture prototypes fail outside ideal desk setups: they rely on raw pixel thresholds that break when you lean closer or farther from the camera, assume a fixed upright right hand, spam clicks on every frame of a pinch, and crash when a camera drops a frame.

**GestureForge** replaces fragile prototype scripts with a modular, config-driven computer vision pipeline:

- **Single unified pipeline:** `Capture` → `MediaPipe Tasks Landmarker` → `Invariant Normalization` → `Smoothing & State Machine` → `Action Executor` + `HUD`.
- **No magic numbers:** Every threshold, confidence cutoff, debounce window, and safety limit lives in [`config.yaml`](config.yaml).
- **Orientation & scale invariance:** Finger extension uses 3D bone-angle cosines instead of screen `y`-coordinates, and pinch thresholds are normalized by palm size rather than pixels.
- **Built for reliability:** Threaded latest-frame camera capture eliminates queue lag and reconnects automatically on read failures.

---

## ✨ Features

| Module / Capability | Status | What It Does |
| :--- | :--- | :--- |
| **Threaded Camera Capture** (`capture.py`) | ✅ Live | Background reader keeping only the freshest frame (`maxsize=1` semantics), with automatic reconnect on frame-read failures. |
| **MediaPipe Tasks Trackers** (`trackers/`) | ✅ Live | `HandTracker` (21 3D landmarks + handedness) and `PoseTracker` (33 3D landmarks) using `RunningMode.VIDEO` with strictly monotonic timestamps and automatic `.task` model asset caching. |
| **Mouse Parity Mode** (`--mode mouse_parity`) | ✅ Live | Orientation-independent index-finger cursor movement, normalized-ratio pinch clicking with hysteresis/debounce (`1 pinch = 1 click`), active-region clamping, and `pynput` OS injection. |
| **Live Telemetry HUD** (`hud.py`, `metrics.py`) | ✅ Live | Non-destructive OpenCV overlay showing rolling FPS, capture-to-action latency, per-stage timings, landmark skeletons, active region, and `ACTIVE` / `PAUSED` / `DRY-RUN` / `KILLED` badges. |
| **Safety Guardrails** (`actions.py`) | ✅ Live | Global `Esc` kill switch (works even when the HUD window is unfocused), `q` quit, `p` pause toggle, `--dry-run` logger, and automatic release of held mouse buttons on exit. |
| **Full Mouse Mode** (One Euro + Drag/Scroll) | 🗓️ Phase 2 | Invariant feature normalizer, One Euro cursor filter, click-on-pinch-release with cursor freeze, double-click, drag-hold, right-click, two-finger scroll, and saved profile calibration. |
| **Body / Game Mode & Runner Demo** | 🗓️ Phase 3 | Neutral-pose calibration, lean/jump/crouch/punch detection with cooldowns, `2.0 s` `"stop"` gesture kill switch, and built-in Pygame runner demo. |
| **Event Bus, Action Mapper & Profiles** | 🗓️ Phase 4 | Tap/hold/toggle gesture bindings, strict action allow-list, and per-user profile storage. |
| **Gesture Studio & ONNX Runtime** | 🗓️ Phase 5 | Landmark-only custom gesture recording, <60 s CPU training (static MLP/SVM + dynamic 1D-CNN/GRU), ONNX export, and `"that was wrong"` hard-negative active learning. |
| **PySide6 Control Panel & Optional LLM Mapper** | 🗓️ Phases 6–7 | Desktop UI for mode switching, Studio metrics/plots, mapping editor, and offline-safe natural-language mapping with JSON schema validation. |

---

## 🖼️ Screenshots & Demo

Drop your screenshots into `docs/screenshots/` using the filenames below (or update the paths to match your image filenames):

| Live HUD & Hand Tracking | Mouse Control / Active Region |
| :---: | :---: |
| ![GestureForge Live HUD](docs/screenshots/hud_live.png) | ![Active Region Mapping](docs/screenshots/mouse_mode.png) |

| Gesture Architecture / Pipeline | Demo GIF (Coming in Phase 9) |
| :---: | :---: |
| ![Pipeline Overview](docs/screenshots/pipeline.png) | ![Demo Recording](docs/screenshots/demo.gif) |

> See [docs/gestures_and_working.md](docs/gestures_and_working.md) for a complete gesture-to-action reference.

---

## 🔒 Privacy & Safety Design

| Area | Implementation |
| :--- | :--- |
| **Zero Frame Storage** | Camera frames exist only in memory for inference and HUD display; no images or videos are ever written to disk. |
| **Global Kill Switch** | Pressing `Esc` anywhere on the system immediately halts action execution, releases held mouse buttons, and exits cleanly. |
| **Dry-Run Mode** | Passing `--dry-run` executes the full vision and gesture pipeline while logging intended actions instead of moving/clicking the OS cursor. |
| **Pause Toggle** | Pressing `p` in the HUD pauses OS control immediately without stopping camera tracking. |
| **Action Backend** | Uses `pynput` instead of legacy `autopy` for explicit button press/release, zero forced call delay, DPI-aware Windows screen bounds, and global key listening. |
| **Centralized Thresholds** | All confidence cutoffs, debounce counts, smoothing factors, and cooldowns live in [`config.yaml`](config.yaml). |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    Cam["Webcam<br/>(capture.py thread)"] --> Track["MediaPipe Tasks<br/>(HandTracker / PoseTracker)"]
    Track --> Logic["Feature Extraction &<br/>Debounced State Machine"]
    Logic --> Safety["Safety Gate<br/>(Pause / Kill Switch / Dry-Run)"]
    Safety --> Actions["OS Action Executor<br/>(pynput)"]
    Track --> HUD["HUD Renderer +<br/>Latency Metrics"]
    Logic --> HUD
```

### Repository Structure

```text
gestureforge/
├── config.yaml                  # Single source of truth for thresholds & settings
├── pyproject.toml               # Package metadata and pinned dependencies
├── requirements.txt             # Pinned runtime & test dependencies
├── LICENSE                      # MIT License
├── docs/
│   ├── gestures_and_working.md  # Working guide & gesture-to-action tables
│   └── screenshots/             # Add your HUD & demo images here
├── models/                      # Auto-downloaded MediaPipe .task models (gitignored)
├── src/gestureforge/
│   ├── __init__.py
│   ├── __main__.py              # `python -m gestureforge` entry point
│   ├── app.py                   # CLI & Phase 1 mouse-parity runtime
│   ├── config.py                # Typed config dataclasses, YAML loader, logging
│   ├── capture.py               # Threaded latest-frame camera capture
│   ├── actions.py               # pynput OS controller, DPI sizing, Esc kill switch
│   ├── hud.py                   # OpenCV telemetry & landmark skeleton overlay
│   ├── metrics.py               # Rolling FPS and stage-latency tracker
│   └── trackers/
│       ├── base.py              # BaseTracker, Landmark dataclasses, asset downloader
│       ├── hands.py             # MediaPipe HandLandmarker (VIDEO mode)
│       └── pose.py              # MediaPipe PoseLandmarker (VIDEO mode)
└── tests/
    └── test_phase1.py           # Webcam-free unit & tracker tests (pytest)
```

---

## 🚀 Getting Started

### 1. Clone & Set Up Environment

```powershell
git clone https://github.com/<your-username>/gestureforge.git
cd gestureforge
python -m venv .venv
```

Install dependencies and the package in editable mode:

**Windows (PowerShell):**
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps --no-build-isolation
```

**macOS / Linux:**
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e . --no-deps --no-build-isolation
```

> **Windows tip:** Running `python -m pip` and `python -m pytest` inside `.venv` avoids launcher `.exe` blocks on systems with Windows Application Control policies. On first run, GestureForge automatically caches the official MediaPipe `.task` assets into `models/`.

### 2. Run GestureForge

**Safe preview mode (no OS mouse events injected):**
```powershell
.\.venv\Scripts\python.exe -m gestureforge --mode mouse_parity --dry-run
```

**Live mouse control:**
```powershell
.\.venv\Scripts\python.exe -m gestureforge --mode mouse_parity
```

**Useful CLI flags:**
- `--camera 1` — select a secondary webcam (default `0`).
- `--config path/to/config.yaml` — use a custom configuration file.
- `--no-hud` — run headless without the OpenCV HUD window.
- `--max-frames 300` — stop automatically after `N` frames.

---

## 🖐️ Gestures & Controls

### Phase 1 (`--mode mouse_parity`, Live Now)

| Gesture / Key | Action | Behavior (`config.yaml`) |
| :--- | :--- | :--- |
| **Index finger up, middle down** | Move Cursor | Maps fingertip inside the active region (`0.15` margin) to screen bounds with EMA smoothing (`5.0`). |
| **Index + middle up & pinched** | Single Left Click | Fires **1 click** when palm-normalized tip distance `<= 0.25` for `2` frames (`0.30 s` cooldown; hysteresis exit `0.35`). |
| **Other poses / no hand** | Idle | Cursor stays still; no clicks fired. |
| **`p`** (HUD focused) | Pause / Resume | Pauses and resumes OS cursor injection. |
| **`Esc`** (global) or **`q`** (HUD) | Kill Switch / Quit | Releases held buttons and exits immediately. |

---

## 🧪 Testing & Measured Baseline

Run the webcam-free automated test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Current measured verification (`tests/test_phase1.py`):
- **6 / 6 tests passing** (`pytest 9.2.0` on Python `3.12.10` / Windows):
  - YAML configuration loading & missing-file handling
  - Threaded latest-frame `CameraCapture` with simulated read failures & automatic reconnect
  - Orientation-independent finger extension check (`0°` and `90°` rotated synthetic hands)
  - Pinch click debounce & hysteresis (`6` held pinch frames → `1` click)
  - Global kill switch trigger, `LatencyMetrics` calculations, and non-mutating `HudRenderer`
  - Live `HandTracker` & `PoseTracker` inference on synthetic frames with monotonic `VIDEO` timestamps
- **Worst-case empty-frame 640×480 CPU throughput** (blank frame forcing full palm/pose re-detection on every frame):
  - `HandTracker`: **20.8 FPS** (`48.11 ms/frame`)
  - `PoseTracker` (`num_poses=2`): **15.2 FPS** (`65.92 ms/frame`)
  - *(Note: tracked hands/poses in `VIDEO` mode skip full-frame re-detection; full end-to-end tracked benchmarks and Fitts-style evaluations will be added in Phase 8.)*

---

## 💡 Accessibility & Use Cases

- **Hands-free / low-mobility cursor control:** Navigate desktops using comfortable mid-air hand movements calibrated to a smaller active zone.
- **Presentation & media control:** Trigger clicks and (in upcoming phases) slide/media shortcuts from across the room without holding a clicker.
- **Custom ergonomic shortcuts:** Train personal gestures tailored to your range of motion rather than forcing everyone into fixed factory poses.
- **Touchless demos & kiosks:** Control interactive apps without physical peripherals.

---

## ⚠️ Limitations and Safety Notes

- **Phase 1 scope:** Currently only `--mode mouse_parity` is live; One Euro filtering, drag/scroll, Body/Game Mode, Gesture Studio (ONNX), PySide6 UI, and LLM mapping are scheduled in Phases 2–7.
- **Lighting & occlusion sensitivity:** MediaPipe landmark accuracy degrades in severe backlighting, motion blur, or partial hand occlusion.
- **Empty-frame search overhead:** When no hand/pose is visible in the frame, MediaPipe runs full-frame detection (~48–66 ms/frame on CPU at 640×480).
- **Windows Application Control note:** Tested and pinned on `mediapipe==0.10.21` (newer `1.3.0` wheels ship an unsigned `libmediapipe.dll` blocked by strict Windows Smart App Control policies).
- **Not a medical or safety-critical input device:** Do not rely on webcam gestures for safety-critical control; keep `Esc` accessible.

---

## 🗺️ Roadmap

- [x] **Phase 1:** Project skeleton, threaded latest-frame capture, MediaPipe Tasks `HandTracker` + `PoseTracker`, telemetry HUD, global `Esc` kill switch, `--dry-run`, mouse parity mode, and unit tests.
- [ ] **Phase 2:** Invariant normalization (`features.py`), One Euro filter (`filters.py`), profile calibration (`calibration.py`), and full Mouse Mode (`recognizers/rules.py`: pinch-release click, double-click, drag, right-click, scroll, 1.5 s palm pause).
- [ ] **Phase 3:** Body/Game Mode with 3 s neutral calibration, largest-person tracking, `2.0 s` `"stop"` kill switch, and built-in Pygame runner demo.
- [ ] **Phase 4:** Typed Event Bus (`events.py`), tap/hold/toggle Action Mapper (`mapper.py`), strict allow-list, and user profiles (`profiles.py`).
- [ ] **Phase 5:** Gesture Studio (landmark-only recorder, augmentations, <60 s CPU MLP/1D-CNN/GRU training, ONNX export, `"that was wrong"` hard-negative loop).
- [ ] **Phase 6:** PySide6 desktop control panel (`ui/`).
- [ ] **Phase 7:** Optional offline-safe LLM natural-language action mapper with schema validation.
- [ ] **Phase 8:** Fitts target-acquisition test, false-trigger idle benchmark, learning curves, and edge (Raspberry Pi 4) benchmark.
- [ ] **Phase 9:** Final documentation, threshold notes, and 90-second demo script.

---

## 📄 License

Released under the [MIT License](LICENSE).

<div align="center">

Built with **MediaPipe Tasks**, **OpenCV**, **pynput**, and **Python**

</div>
