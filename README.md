# HandGestures

Wayland-native Linux service written in **Rust + ONNX Runtime** to control the mouse cursor, clicks, drag & drop, and 4-way scrolling using webcam hand gestures.

## Features

- **Native Wayland Support**: Emulates an absolute pointer (`ABS_X`, `ABS_Y`, `BTN_LEFT`, `BTN_RIGHT`, `REL_WHEEL_HI_RES`, `REL_HWHEEL_HI_RES`) directly at the kernel level via `/dev/uinput`.
- **Lightweight & Fast**: Single native Rust binary using ONNX Runtime (`ort`) with 2-stage palm detection + aligned hand landmark tracking.
- **Smooth Pointer Tracking**: Active-box mapping + adaptive **One-Euro filter** to eliminate jitter at rest while keeping fast movements responsive.
- **Anti-Drift Clicks**: Pre-pinch cursor freeze prevents the pointer from drifting off buttons when closing fingers to click.
- **Floating Borderless Preview**: Compact always-on-top preview window in the bottom-left corner showing the active box and hand landmarks (disable with `--no-preview`).

## Gestures

| Gesture | Action |
| --- | --- |
| **Open hand** | Move cursor inside the green active box |
| **Thumb + Index pinch** | Left click (hold to drag & drop) |
| **Thumb + Middle pinch** | Right click |
| **Index finger only** (middle, ring, pinky curled) | 4-way scroll based on position inside the green box (center = stop, top/bottom/left/right = scroll) |
| **Closed fist** | Instant clutch (stops cursor); hold `0.8s` to toggle `ACTIVE` / `PAUSED` |

## Requirements

- Linux (Wayland or X11) with `/dev/uinput`
- Rust toolchain (`cargo` / `rustc`)
- A webcam (`/dev/video*`, or an Android phone via `scrcpy` + `v4l2loopback`)

## Installation & Setup

1. Clone and build in release mode:
   ```bash
   git clone https://github.com/pieteo-wq/HandGesture-0.1.git
   cd HandGesture-0.1
   cargo build --release
   mkdir -p ~/.local/bin
   cp target/release/handgestures ~/.local/bin/handgestures
   ```

2. Place the MediaPipe ONNX models (`palm_detection.onnx` and `hand_landmark.onnx`) in `~/.local/share/handgestures/models/`.

3. Grant `/dev/uinput` permissions (one-time):
   ```bash
   handgestures setup-udev
   ```

4. Run:
   ```bash
   handgestures run
   ```

### Optional: Using an Android Phone via USB (`scrcpy` + `v4l2loopback`)

```bash
sudo modprobe v4l2loopback exclusive_caps=1
scrcpy --video-source=camera --camera-facing=front --camera-size=640x480 --v4l2-sink=/dev/video0 --no-window --no-audio
handgestures run
```

## CLI & Background Service

```bash
handgestures run [--preview | --no-preview] [--camera INDEX] [--start-paused]
handgestures toggle   # Toggle pause and release/reopen webcam
handgestures pause    # Pause and release webcam
handgestures resume   # Resume and reopen webcam
handgestures status   # Print daemon status
handgestures stop     # Stop daemon
```

To run automatically on login with `systemd --user`:
```bash
mkdir -p ~/.config/systemd/user
cp systemd/handgestures.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now handgestures.service
```

## Configuration

Create `~/.config/handgestures/config.toml` to override any defaults (see `src/config.rs` for all options):

```toml
[camera]
index = 0
flip_horizontal = true

[gestures]
left_pinch_down = 0.19
left_pinch_up = 0.27
right_pinch_down = 0.19
right_pinch_up = 0.27
scroll_center_deadzone = 0.15
scroll_edge_speed = 720.0
```

## Development

```bash
cargo test
```
## AI note

This tool was built with AI assistance
