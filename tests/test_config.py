"""Tests for TOML configuration loading and active box mapping."""

from pathlib import Path

from handgestures.config import ActiveBoxConfig, load_config


def test_load_config_defaults_when_missing(tmp_path: Path) -> None:
    cfg = load_config(tmp_path / "missing.toml")
    assert cfg.camera.index == 0
    assert cfg.camera.flip_horizontal is True
    assert cfg.start_paused is False


def test_load_config_overrides_from_toml(tmp_path: Path) -> None:
    toml_file = tmp_path / "config.toml"
    toml_file.write_text(
        """
start_paused = true

[camera]
index = 2
fps = 60

[active_box]
left = 0.1
right = 0.9
""",
        encoding="utf-8",
    )
    cfg = load_config(toml_file)
    assert cfg.start_paused is True
    assert cfg.camera.index == 2
    assert cfg.camera.fps == 60
    assert cfg.active_box.left == 0.1
    assert cfg.active_box.right == 0.9


def test_load_config_camera_url(tmp_path: Path) -> None:
    toml_file = tmp_path / "config.toml"
    toml_file.write_text(
        """
[camera]
index = "http://192.168.1.50:8080/video"
""",
        encoding="utf-8",
    )
    cfg = load_config(toml_file)
    assert cfg.camera.index == "http://192.168.1.50:8080/video"


def test_active_box_clamps_and_normalizes() -> None:
    box = ActiveBoxConfig(left=0.2, right=0.8, top=0.2, bottom=0.7)
    assert box.map_point(0.0, 0.0) == (0.0, 0.0)
    assert box.map_point(1.0, 1.0) == (1.0, 1.0)
    nx, ny = box.map_point(0.5, 0.45)
    assert abs(nx - 0.5) < 1e-6
    assert abs(ny - 0.5) < 1e-6
