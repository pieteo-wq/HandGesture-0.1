# HandGestures

Wayland-native Linux service to control the mouse cursor, clicks, drag & drop, and 4-way scrolling using webcam hand gestures (MediaPipe Hands + `evdev`/`uinput`).

## Features

- **Native Wayland Support**: Emulates an absolute pointer (`ABS_X`, `ABS_Y`, `BTN_LEFT`, `BTN_RIGHT`, `REL_WHEEL_HI_RES`, `REL_HWHEEL_HI_RES`) directly at the kernel level via `/dev/uinput`.
- **Smooth Pointer Tracking**: Active-box mapping + adaptive **One-Euro filter** to eliminate jitter at rest while keeping fast movements responsive.
- **Anti-Drift Clicks**: Pre-pinch cursor freeze prevents the pointer from drifting off buttons when closing fingers to click.
- **Floating Borderless Preview**: Compact always-on-top preview window in the bottom-left corner showing the active box, hand skeleton, gesture state, and FPS (can be disabled with `--no-preview`).
- **Phone-as-Webcam Friendly**: Supports both local `/dev/video*` devices (including `scrcpy` + `v4l2loopback`) and Wi-Fi MJPEG/RTSP streams (e.g. IP Webcam).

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
- [`uv`](https://docs.astral.sh/uv/) (manages Python 3.12 and dependencies automatically)
- A webcam (USB/built-in, or an Android phone via `scrcpy` + `v4l2loopback` or IP Webcam)

## Installation & Setup

1. Clone the repository and sync dependencies:
   ```bash
   git clone https://github.com/<your-username>/HandGestures.git
   cd HandGestures
   uv sync
   ```

2. Grant `/dev/uinput` permissions (one-time):
   ```bash
   uv run handgestures setup-udev
   ```

3. Run interactively (opens the floating bottom-left preview):
   ```bash
   uv run handgestures run
   ```

### Optional: Using an Android Phone as Webcam

- **Over Wi-Fi (no drivers needed)** using an MJPEG stream (e.g. *IP Webcam*):
  ```bash
  uv run handgestures run --camera http://<phone-ip>:8080/video
  ```
- **Over USB** using `scrcpy` + `v4l2loopback`:
  ```bash
  sudo modprobe v4l2loopback exclusive_caps=1
  scrcpy --video-source=camera --camera-facing=front --camera-size=640x480 --v4l2-sink=/dev/video0 --no-window --no-audio
  uv run handgestures run
  ```

## CLI & Background Service

```bash
uv run handgestures run [--preview | --no-preview] [--camera SOURCE] [--start-paused]
uv run handgestures toggle   # Toggle pause and release/reopen webcam
uv run handgestures pause    # Pause and release webcam
uv run handgestures resume   # Resume and reopen webcam
uv run handgestures status   # Print daemon status
uv run handgestures stop     # Stop daemon
```

To run automatically on login with `systemd --user`:
```bash
mkdir -p ~/.config/systemd/user
cp systemd/handgestures.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now handgestures.service
```

## Configuration

Create `~/.config/handgestures/config.toml` to override any defaults (see `src/handgestures/config.py` for all options):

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
uv run pytest -v
```
## AI note

This tool was built with AI assistance
