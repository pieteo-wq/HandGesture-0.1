"""Configuration loading and defaults for HandGestures."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class CameraConfig:
    """Webcam capture configuration."""

    index: int | str = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    flip_horizontal: bool = True


@dataclass(slots=True)
class ActiveBoxConfig:
    """Normalized active region inside the camera frame mapped to the screen."""

    left: float = 0.20
    right: float = 0.80
    top: float = 0.20
    bottom: float = 0.75

    def map_point(self, x: float, y: float) -> tuple[float, float]:
        """Map a normalized camera point into clamped [0.0, 1.0] screen coordinates."""
        width = max(self.right - self.left, 1e-4)
        height = max(self.bottom - self.top, 1e-4)
        nx = (x - self.left) / width
        ny = (y - self.top) / height
        return (min(max(nx, 0.0), 1.0), min(max(ny, 0.0), 1.0))


@dataclass(slots=True)
class OneEuroConfig:
    """One-Euro filter parameters for cursor smoothing."""

    min_cutoff: float = 1.2
    beta: float = 0.08
    d_cutoff: float = 1.0


@dataclass(slots=True)
class GestureConfig:
    """Thresholds and timings for gesture recognition."""

    left_pinch_down: float = 0.19
    left_pinch_up: float = 0.27
    right_pinch_down: float = 0.19
    right_pinch_up: float = 0.27
    pinch_freeze_ratio: float = 0.30
    pinch_freeze_seconds: float = 0.22
    drag_delay_seconds: float = 0.20
    right_click_cooldown: float = 0.35
    scroll_center_deadzone: float = 0.15
    scroll_edge_speed: float = 720.0
    fist_toggle_seconds: float = 0.8
    fist_cooldown_seconds: float = 0.6


@dataclass(slots=True)
class PreviewConfig:
    """Floating preview window configuration."""

    enabled: bool = True
    width: int = 260
    height: int = 195
    margin_x: int = 16
    margin_y: int = 48
    borderless: bool = True
    topmost: bool = True


@dataclass(slots=True)
class AppConfig:
    """Top-level application configuration."""

    camera: CameraConfig = field(default_factory=CameraConfig)
    active_box: ActiveBoxConfig = field(default_factory=ActiveBoxConfig)
    one_euro: OneEuroConfig = field(default_factory=OneEuroConfig)
    gestures: GestureConfig = field(default_factory=GestureConfig)
    preview: PreviewConfig = field(default_factory=PreviewConfig)
    start_paused: bool = False


def default_config_path() -> Path:
    """Return the XDG config file path for HandGestures."""
    config_home = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return config_home / "handgestures" / "config.toml"


def _merge_dataclass(instance: Any, data: dict[str, Any]) -> None:
    """Update dataclass fields in-place from a dictionary of known keys."""
    for key, value in data.items():
        if hasattr(instance, key):
            setattr(instance, key, value)


def load_config(path: Path | None = None) -> AppConfig:
    """Load configuration from TOML file, falling back to defaults."""
    cfg = AppConfig()
    target = path or default_config_path()
    if not target.is_file():
        return cfg

    with target.open("rb") as f:
        raw = tomllib.load(f)

    if isinstance(raw.get("start_paused"), bool):
        cfg.start_paused = raw["start_paused"]
    if isinstance(raw.get("camera"), dict):
        _merge_dataclass(cfg.camera, raw["camera"])
    if isinstance(raw.get("active_box"), dict):
        _merge_dataclass(cfg.active_box, raw["active_box"])
    if isinstance(raw.get("one_euro"), dict):
        _merge_dataclass(cfg.one_euro, raw["one_euro"])
    if isinstance(raw.get("gestures"), dict):
        _merge_dataclass(cfg.gestures, raw["gestures"])
    if isinstance(raw.get("preview"), dict):
        _merge_dataclass(cfg.preview, raw["preview"])

    return cfg
