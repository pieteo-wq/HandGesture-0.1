use serde::Deserialize;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub enum CameraSource {
    Index(u32),
    Auto(String),
}

impl Default for CameraSource {
    fn default() -> Self {
        Self::Auto("auto".to_string())
    }
}

impl CameraSource {
    pub fn as_explicit_index(&self) -> Option<usize> {
        match self {
            Self::Index(idx) => Some(*idx as usize),
            Self::Auto(s) => {
                if s.eq_ignore_ascii_case("auto") {
                    None
                } else {
                    s.parse::<usize>().ok()
                }
            }
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct CameraConfig {
    pub index: CameraSource,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub flip_horizontal: bool,
}

impl Default for CameraConfig {
    fn default() -> Self {
        Self {
            index: CameraSource::default(),
            width: 640,
            height: 480,
            fps: 30,
            flip_horizontal: true,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct ActiveBoxConfig {
    pub left: f32,
    pub right: f32,
    pub top: f32,
    pub bottom: f32,
    /// Invisible inward buffer inside the visible active box: cursor reaches screen edges
    /// at (border + buffer_margin), while gestures remain active up to the visible border.
    pub buffer_margin: f32,
}

impl Default for ActiveBoxConfig {
    fn default() -> Self {
        Self {
            left: 0.109375,
            right: 0.890625,
            top: 0.145833,
            bottom: 0.854167,
            buffer_margin: 0.04,
        }
    }
}

impl ActiveBoxConfig {
    /// Return true if (x, y) is inside the visible active box borders (including buffer zone).
    pub fn contains(&self, x: f32, y: f32) -> bool {
        x >= self.left && x <= self.right && y >= self.top && y <= self.bottom
    }

    /// Map a normalized camera point inside the inner buffer zone into clamped [0.0, 1.0] screen coordinates.
    pub fn map_point(&self, x: f32, y: f32) -> (f32, f32) {
        let buf = self.buffer_margin.max(0.0);
        let inner_left = self.left + buf;
        let inner_right = (self.right - buf).max(inner_left + 1e-4);
        let inner_top = self.top + buf;
        let inner_bottom = (self.bottom - buf).max(inner_top + 1e-4);

        let nx = ((x - inner_left) / (inner_right - inner_left)).clamp(0.0, 1.0);
        let ny = ((y - inner_top) / (inner_bottom - inner_top)).clamp(0.0, 1.0);
        (nx, ny)
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct OneEuroConfig {
    pub min_cutoff: f64,
    pub beta: f64,
    pub d_cutoff: f64,
}

impl Default for OneEuroConfig {
    fn default() -> Self {
        Self {
            min_cutoff: 1.2,
            beta: 0.08,
            d_cutoff: 1.0,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct GestureConfig {
    pub left_pinch_down: f32,
    pub left_pinch_up: f32,
    pub middle_pinch_down: f32,
    pub middle_pinch_up: f32,
    pub right_pinch_down: f32,
    pub right_pinch_up: f32,
    pub pinch_confirm_seconds: f64,
    pub pinch_freeze_ratio: f32,
    pub pinch_freeze_seconds: f64,
    pub click_cooldown: f64,
    pub left_hand_cooldown: f64,
    pub workspace_swipe_threshold: f32,
    pub zoom_sensitivity: f64,
    pub scroll_center_deadzone: f32,
    pub scroll_edge_speed: f64,
    pub fist_toggle_seconds: f64,
    pub left_fist_seconds: f64,
    pub fist_cooldown_seconds: f64,
}

impl Default for GestureConfig {
    fn default() -> Self {
        Self {
            left_pinch_down: 0.19,
            left_pinch_up: 0.27,
            middle_pinch_down: 0.22,
            middle_pinch_up: 0.30,
            right_pinch_down: 0.24,
            right_pinch_up: 0.32,
            pinch_confirm_seconds: 0.045,
            pinch_freeze_ratio: 0.32,
            pinch_freeze_seconds: 0.22,
            click_cooldown: 0.30,
            left_hand_cooldown: 0.55,
            workspace_swipe_threshold: 0.08,
            zoom_sensitivity: 1200.0,
            scroll_center_deadzone: 0.15,
            scroll_edge_speed: 720.0,
            fist_toggle_seconds: 1.0,
            left_fist_seconds: 0.5,
            fist_cooldown_seconds: 0.6,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct PreviewConfig {
    pub enabled: bool,
    pub width: u32,
    pub height: u32,
    pub margin_x: i32,
    pub margin_y: i32,
    pub borderless: bool,
    pub topmost: bool,
}

impl Default for PreviewConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            width: 260,
            height: 195,
            margin_x: 16,
            margin_y: 48,
            borderless: true,
            topmost: true,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct SnapConfig {
    pub enabled: bool,
    pub snap_radius_px: f32,
    pub release_radius_px: f32,
    pub refresh_ms: u64,
}

impl Default for SnapConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            snap_radius_px: 15.0,
            release_radius_px: 30.0,
            refresh_ms: 250,
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub camera: CameraConfig,
    pub active_box: ActiveBoxConfig,
    pub one_euro: OneEuroConfig,
    pub gestures: GestureConfig,
    pub preview: PreviewConfig,
    pub snap: SnapConfig,
    pub start_paused: bool,
}

pub fn default_config_path() -> PathBuf {
    let base = env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            env::var_os("HOME")
                .map(|h| PathBuf::from(h).join(".config"))
                .unwrap_or_else(|| PathBuf::from(".config"))
        });
    base.join("handgestures").join("config.toml")
}

pub fn load_config(path: Option<&Path>) -> AppConfig {
    let target = path
        .map(PathBuf::from)
        .unwrap_or_else(default_config_path);
    if !target.is_file() {
        return AppConfig::default();
    }
    match fs::read_to_string(&target) {
        Ok(content) => toml::from_str(&content).unwrap_or_default(),
        Err(_) => AppConfig::default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_when_missing() {
        let cfg = load_config(Some(Path::new("/nonexistent/handgestures.toml")));
        assert_eq!(cfg.camera.index.as_explicit_index(), None);
        assert!(cfg.camera.flip_horizontal);
        assert!(!cfg.start_paused);
    }

    #[test]
    fn overrides_from_toml() {
        let dir = env::temp_dir();
        let file = dir.join("hg_test_override.toml");
        fs::write(
            &file,
            "start_paused = true\n[camera]\nindex = 2\nfps = 60\n[active_box]\nleft = 0.1\nright = 0.9\n",
        )
        .unwrap();
        let cfg = load_config(Some(&file));
        let _ = fs::remove_file(&file);
        assert!(cfg.start_paused);
        assert_eq!(cfg.camera.index, CameraSource::Index(2));
        assert_eq!(cfg.camera.fps, 60);
        assert!((cfg.active_box.left - 0.1).abs() < 1e-6);
        assert!((cfg.active_box.right - 0.9).abs() < 1e-6);
    }

    #[test]
    fn active_box_clamps_and_normalizes() {
        let box_cfg = ActiveBoxConfig {
            left: 0.2,
            right: 0.8,
            top: 0.2,
            bottom: 0.7,
            buffer_margin: 0.05,
        };
        assert!(box_cfg.contains(0.22, 0.22)); // inside buffer zone
        assert_eq!(box_cfg.map_point(0.25, 0.25), (0.0, 0.0)); // inner buffer edge
        assert_eq!(box_cfg.map_point(0.22, 0.22), (0.0, 0.0)); // clamped inside buffer
        assert_eq!(box_cfg.map_point(0.75, 0.65), (1.0, 1.0));
        let (nx, ny) = box_cfg.map_point(0.5, 0.45);
        assert!((nx - 0.5).abs() < 1e-5);
        assert!((ny - 0.5).abs() < 1e-5);
    }
}
