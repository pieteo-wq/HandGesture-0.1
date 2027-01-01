use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::thread::{self, JoinHandle};
use std::time::Duration;
use zbus::blocking::{connection::Builder, Connection, Proxy};
use zbus::zvariant::OwnedObjectPath;

use crate::config::SnapConfig;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WidgetRect {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub cx: f32,
    pub cy: f32,
}

impl WidgetRect {
    pub fn from_xywh(x: i32, y: i32, w: i32, h: i32) -> Option<Self> {
        if w <= 2 || h <= 2 || w > 600 || h > 200 {
            return None;
        }
        let x1 = x as f32;
        let y1 = y as f32;
        let x2 = (x + w) as f32;
        let y2 = (y + h) as f32;
        Some(Self {
            x1,
            y1,
            x2,
            y2,
            cx: 0.5 * (x1 + x2),
            cy: 0.5 * (y1 + y2),
        })
    }

    /// Distance from point (px, py) to this rectangle (0.0 if inside).
    pub fn distance_to_point(&self, px: f32, py: f32) -> f32 {
        let dx = (self.x1 - px).max(0.0).max(px - self.x2);
        let dy = (self.y1 - py).max(0.0).max(py - self.y2);
        dx.hypot(dy)
    }
}

pub struct SnapSolver {
    cfg: SnapConfig,
    screen_w: f32,
    screen_h: f32,
    widgets: Arc<RwLock<Vec<WidgetRect>>>,
    locked: Option<WidgetRect>,
}

impl SnapSolver {
    pub fn new(cfg: SnapConfig, screen_w: f32, screen_h: f32, widgets: Arc<RwLock<Vec<WidgetRect>>>) -> Self {
        Self {
            cfg,
            screen_w: screen_w.max(1.0),
            screen_h: screen_h.max(1.0),
            widgets,
            locked: None,
        }
    }

    pub fn set_screen_size(&mut self, w: f32, h: f32) {
        if w > 0.0 && h > 0.0 {
            self.screen_w = w;
            self.screen_h = h;
        }
    }

    pub fn clear_lock(&mut self) {
        self.locked = None;
    }

    /// Snap normalized [0.0, 1.0] cursor coordinates toward nearby clickable widgets.
    pub fn apply(&mut self, cursor_xy: (f32, f32)) -> (f32, f32) {
        if !self.cfg.enabled {
            return cursor_xy;
        }

        let px = cursor_xy.0 * self.screen_w;
        let py = cursor_xy.1 * self.screen_h;

        // Hysteresis: keep locked to current target while within release_radius_px
        if let Some(target) = self.locked {
            if target.distance_to_point(px, py) <= self.cfg.release_radius_px {
                return (
                    (target.cx / self.screen_w).clamp(0.0, 1.0),
                    (target.cy / self.screen_h).clamp(0.0, 1.0),
                );
            }
            self.locked = None;
        }

        let Ok(guard) = self.widgets.read() else {
            return cursor_xy;
        };

        let mut best: Option<(f32, WidgetRect)> = None;
        for &w in guard.iter() {
            let d = w.distance_to_point(px, py);
            if d <= self.cfg.snap_radius_px {
                let center_d = (w.cx - px).hypot(w.cy - py);
                let score = d * 1000.0 + center_d;
                if best.is_none_or(|(b_score, _)| score < b_score) {
                    best = Some((score, w));
                }
            }
        }

        if let Some((_score, target)) = best {
            self.locked = Some(target);
            (
                (target.cx / self.screen_w).clamp(0.0, 1.0),
                (target.cy / self.screen_h).clamp(0.0, 1.0),
            )
        } else {
            cursor_xy
        }
    }
}

pub fn spawn_atspi_watcher(
    refresh_ms: u64,
    stop: Arc<AtomicBool>,
) -> (Arc<RwLock<Vec<WidgetRect>>>, JoinHandle<()>) {
    let widgets = Arc::new(RwLock::new(Vec::new()));
    let widgets_bg = Arc::clone(&widgets);

    let handle = thread::spawn(move || {
        let mut a11y_conn = connect_a11y().ok();
        while !stop.load(Ordering::Relaxed) {
            if a11y_conn.is_none() {
                a11y_conn = connect_a11y().ok();
            }
            if let Some(ref conn) = a11y_conn {
                match collect_active_widgets(conn) {
                    Ok(list) => {
                        if let Ok(mut guard) = widgets_bg.write() {
                            *guard = list;
                        }
                    }
                    Err(_) => {
                        a11y_conn = None;
                    }
                }
            }
            thread::sleep(Duration::from_millis(refresh_ms.max(100)));
        }
    });

    (widgets, handle)
}

fn connect_a11y() -> zbus::Result<Connection> {
    let session = Connection::session()?;
    let bus_proxy = Proxy::new(
        &session,
        "org.a11y.Bus",
        "/org/a11y/bus",
        "org.a11y.Bus",
    )?;
    let addr: String = bus_proxy.call("GetAddress", &())?;
    Builder::address(addr.as_str())?.build()
}

fn is_clickable_role(role: u32) -> bool {
    matches!(
        role,
        7   // CheckBox
        | 11 // MenuItem
        | 37 // PageTab
        | 42 // PushButton
        | 43 // RadioButton
        | 62 // ToggleButton
        | 86 // Link
    )
}

fn has_state(states: &[u32], bit: u32) -> bool {
    let word = (bit / 32) as usize;
    let offset = bit % 32;
    states
        .get(word)
        .is_some_and(|w| (w & (1u32 << offset)) != 0)
}

fn collect_active_widgets(conn: &Connection) -> zbus::Result<Vec<WidgetRect>> {
    let root = Proxy::new(
        conn,
        "org.a11y.atspi.Registry",
        "/org/a11y/atspi/accessible/root",
        "org.a11y.atspi.Accessible",
    )?;
    let apps: Vec<(String, OwnedObjectPath)> = root.call("GetChildren", &())?;
    let mut out = Vec::new();

    for (app_bus, app_path) in apps {
        let Ok(app_proxy) = Proxy::new(
            conn,
            app_bus.as_str(),
            app_path.as_str(),
            "org.a11y.atspi.Accessible",
        ) else {
            continue;
        };
        let Ok(windows) = app_proxy.call::<_, _, Vec<(String, OwnedObjectPath)>>("GetChildren", &()) else {
            continue;
        };

        for (win_bus, win_path) in windows {
            let Ok(win_acc) = Proxy::new(
                conn,
                win_bus.as_str(),
                win_path.as_str(),
                "org.a11y.atspi.Accessible",
            ) else {
                continue;
            };
            let Ok(states) = win_acc.call::<_, _, Vec<u32>>("GetState", &()) else {
                continue;
            };
            // STATE_ACTIVE = 1, STATE_SHOWING = 25
            if !has_state(&states, 1) || !has_state(&states, 25) {
                continue;
            }
            let mut visited = 0usize;
            walk_node(conn, &win_bus, win_path.as_str(), 0, &mut visited, &mut out);
            if !out.is_empty() {
                return Ok(out);
            }
        }
    }

    Ok(out)
}

fn walk_node(
    conn: &Connection,
    bus: &str,
    path: &str,
    depth: usize,
    visited: &mut usize,
    out: &mut Vec<WidgetRect>,
) {
    if depth > 10 || *visited > 350 {
        return;
    }
    *visited += 1;

    let Ok(acc) = Proxy::new(conn, bus, path, "org.a11y.atspi.Accessible") else {
        return;
    };

    if let Ok(role) = acc.call::<_, _, u32>("GetRole", &()) {
        if is_clickable_role(role) {
            if let Ok(states) = acc.call::<_, _, Vec<u32>>("GetState", &()) {
                // STATE_SENSITIVE = 23, STATE_SHOWING = 25, STATE_VISIBLE = 29
                if has_state(&states, 23) && has_state(&states, 25) && has_state(&states, 29) {
                    if let Ok(comp) = Proxy::new(conn, bus, path, "org.a11y.atspi.Component") {
                        if let Ok((x, y, w, h)) =
                            comp.call::<_, _, (i32, i32, i32, i32)>("GetExtents", &(0u32,))
                        {
                            if let Some(rect) = WidgetRect::from_xywh(x, y, w, h) {
                                out.push(rect);
                            }
                        }
                    }
                }
            }
        }
    }

    if let Ok(children) = acc.call::<_, _, Vec<(String, OwnedObjectPath)>>("GetChildren", &()) {
        for (c_bus, c_path) in children.into_iter().take(48) {
            walk_node(conn, c_bus.as_str(), c_path.as_str(), depth + 1, visited, out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snap_engages_at_15px_and_releases_beyond_30px() {
        let btn = WidgetRect::from_xywh(900, 500, 100, 40).unwrap();
        let widgets = Arc::new(RwLock::new(vec![btn]));
        let mut solver = SnapSolver::new(SnapConfig::default(), 1920.0, 1080.0, widgets);

        // Far away -> unchanged
        let far = solver.apply((100.0 / 1920.0, 100.0 / 1080.0));
        assert!((far.0 - 100.0 / 1920.0).abs() < 1e-5);

        // Within 15px of left edge (x=888, y=520 -> 12px away) -> snaps to center (950, 520)
        let snapped = solver.apply((888.0 / 1920.0, 520.0 / 1080.0));
        assert!((snapped.0 - 950.0 / 1920.0).abs() < 1e-5);
        assert!((snapped.1 - 520.0 / 1080.0).abs() < 1e-5);

        // Move to 25px away (within 30px release radius) -> stays snapped!
        let held = solver.apply((875.0 / 1920.0, 520.0 / 1080.0));
        assert!((held.0 - 950.0 / 1920.0).abs() < 1e-5);

        // Move to 35px away (beyond 30px release radius) -> releases!
        let released = solver.apply((865.0 / 1920.0, 520.0 / 1080.0));
        assert!((released.0 - 865.0 / 1920.0).abs() < 1e-5);
    }
}
