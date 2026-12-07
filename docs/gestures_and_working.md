# GestureForge — How It Works & Gesture-to-Action Guide

## 1. End-to-End Pipeline

Every frame flows through one real-time pipeline without ever saving raw video frames to disk:

```text
Webcam (CameraCapture thread, latest frame only)
  -> MediaPipe Tasks Landmarker (21 hand or 33 body landmarks)
  -> Invariant Feature Normalization (origin, scale, orientation, handedness)
  -> Smoothing Filter (EMA in Phase 1 / One Euro Filter in Phase 2+)
  -> Gesture Recognizer / State Machine (debounce, hysteresis, cooldowns)
  -> Event Bus -> Action Mapper (tap / hold / toggle + allow-list)
  -> OS Actions via pynput (--dry-run logs without injecting events)
```

- **Privacy**: Only landmark coordinates are processed in memory; video frames are never written to disk.
- **Safety**: Global `Esc` kill switch (works even when the HUD window is unfocused), `q` to quit HUD, `p` to pause/resume, and `--dry-run` for safe testing.
- **No magic numbers**: All thresholds and timings live in `config.yaml`.

---

## 2. Live Gestures & Actions (Phase 1 — `--mode mouse_parity`)

Run with:

```powershell
.\.venv\Scripts\python.exe -m gestureforge --mode mouse_parity --dry-run
.\.venv\Scripts\python.exe -m gestureforge --mode mouse_parity
```

| Gesture / Input | Main Action Performed | Threshold / Behavior (`config.yaml`) |
| :--- | :--- | :--- |
| **Index finger up, middle finger curled** | **Move Mouse Cursor** | Maps index tip inside the center active-region box (`frame_reduction_ratio: 0.15`) to screen coordinates with EMA smoothing (`ema_smoothing: 5.0`). |
| **Index + middle fingers up & pinched together** | **Single Left Click** | Triggers **1 click** when normalized tip distance `<= 0.25` (`click_pinch_ratio_enter`) for `2` consecutive frames (`click_debounce_frames`), with a `0.30 s` cooldown. Must separate past `0.35` (`click_pinch_ratio_exit`) before clicking again. |
| **Any other pose / no hand detected** | **Idle** | Cursor stops moving and no clicks are fired. |
| **`p` key** (HUD window focused) | **Pause / Resume** | Toggles OS mouse control on/off without stopping camera capture. |
| **`Esc` key** (global) or **`q` key** (HUD) | **Kill Switch / Quit** | Immediately releases any held buttons and exits cleanly. |

### Key Fixes Over the Legacy Prototype

- Orientation-independent finger extension via 3D bone-angle cosine (`finger_extension_cos_threshold: 0.35`) instead of screen `y`-coordinate checks.
- Hand-size-normalized pinch distance instead of raw pixel distance (`length < 40`).
- Debounced state machine with hysteresis and cooldown (1 pinch = 1 click, eliminating per-frame click spam).
- Threaded latest-frame capture with camera disconnect/reconnect checks and `pynput` replacing `autopy`.

---

## 3. Planned Modes & Gestures (Phases 2–5)

### Phase 2 — Full Mouse Mode (`--mode mouse`)

| Gesture | Action | Notes |
| :--- | :--- | :--- |
| **Index finger extended** | **Move Cursor** | Uses **One Euro filter** (`min_cutoff`, `beta`), edge acceleration, and saved profile active-region calibration. |
| **Thumb–index pinch & release** | **Left Click** | Normalized pinch ratio; cursor freezes at pinch start so clicks do not drift. |
| **Two quick thumb–index pinches** | **Double Click** | Configurable double-click timing window. |
| **Thumb–index pinch & hold** | **Drag & Drop** | Holds left button until pinch release. |
| **Thumb–middle pinch** | **Right Click** | Debounced with hysteresis and cooldown. |
| **Two fingers moving vertically** | **Scroll** | Smooth vertical mouse wheel scrolling. |
| **Open palm held `1.5 s`** | **Pause / Resume Toggle** | Hands-free safety pause. |

### Phase 3 — Body / Game Mode (`--mode body`)

| Gesture | Action | Notes |
| :--- | :--- | :--- |
| **Lean Left / Lean Right** | **Steer / Move Left & Right** | Calibrated against a 3-second neutral standing baseline using the largest detected person. |
| **Jump** | **Jump Key (`Space` / Up)** | Vertical hip/shoulder delta with hysteresis and cooldown. |
| **Crouch** | **Crouch / Duck Key** | Hip/torso drop below calibrated neutral baseline. |
| **Punch Left / Punch Right** | **Attack / Action Keys** | Wrist extension velocity + distance thresholds with per-arm cooldowns. |
| **"Stop" gesture held `2.0 s`** | **Kill Switch** | Hands-free emergency stop (`stop_gesture_hold_seconds: 2.0`). |

### Phase 5 — Custom Mode (`--mode custom` / Gesture Studio)

- Record **20–30 landmark samples** of any custom static pose (MLP/SVM) or dynamic motion such as swipes, circles, or waves (1D-CNN/GRU), plus an automatic idle/background class.
- Exported to **ONNX** and executed via **ONNX Runtime** with `N`-of-`M` temporal voting, reject class, and per-gesture cooldowns.
- Map any custom gesture via `tap`, `hold`, or `toggle` mode to allow-listed OS actions (key presses/combos, mouse actions, media keys, window switching, volume/brightness, or user-approved apps/URLs).
