use crate::config::{ActiveBoxConfig, GestureConfig, OneEuroConfig};
use crate::filters::OneEuroFilter2D;

pub type Landmark = [f32; 3];

pub const WRIST: usize = 0;
pub const THUMB_MCP: usize = 2;
pub const THUMB_TIP: usize = 4;
pub const INDEX_PIP: usize = 6;
pub const INDEX_TIP: usize = 8;
pub const MIDDLE_MCP: usize = 9;
pub const MIDDLE_PIP: usize = 10;
pub const MIDDLE_TIP: usize = 12;
pub const RING_PIP: usize = 14;
pub const RING_TIP: usize = 16;
pub const PINKY_MCP: usize = 17;
pub const PINKY_PIP: usize = 18;
pub const PINKY_TIP: usize = 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShortcutAction {
    GnomeOverview,
    BrowserBack,
    BrowserForward,
    WorkspacePrev,
    WorkspaceNext,
    Screenshot,
}

#[derive(Debug, Clone)]
pub struct GestureAction {
    pub paused: bool,
    pub gesture_name: &'static str,
    pub cursor_xy: Option<(f32, f32)>,
    pub left_click: bool,
    pub left_drag_held: bool,
    pub right_click: bool,
    pub scroll_delta: i32,
    pub scroll_hi_res: i32,
    pub hscroll_delta: i32,
    pub hscroll_hi_res: i32,
    pub zoom_delta: i32,
    pub zoom_hi_res: i32,
    pub shortcut: Option<ShortcutAction>,
}

impl GestureAction {
    fn idle(paused: bool, name: &'static str) -> Self {
        Self {
            paused,
            gesture_name: name,
            cursor_xy: None,
            left_click: false,
            left_drag_held: false,
            right_click: false,
            scroll_delta: 0,
            scroll_hi_res: 0,
            hscroll_delta: 0,
            hscroll_hi_res: 0,
            zoom_delta: 0,
            zoom_hi_res: 0,
            shortcut: None,
        }
    }
}

fn dist2d(a: Landmark, b: Landmark) -> f32 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn is_finger_extended(lm: &[Landmark], tip_idx: usize, pip_idx: usize) -> bool {
    dist2d(lm[tip_idx], lm[WRIST]) > dist2d(lm[pip_idx], lm[WRIST]) * 1.08
}

fn is_finger_curled(lm: &[Landmark], tip_idx: usize, pip_idx: usize) -> bool {
    dist2d(lm[tip_idx], lm[WRIST]) < dist2d(lm[pip_idx], lm[WRIST]) * 1.02
}

fn is_fist(lm: &[Landmark]) -> bool {
    is_finger_curled(lm, INDEX_TIP, INDEX_PIP)
        && is_finger_curled(lm, MIDDLE_TIP, MIDDLE_PIP)
        && is_finger_curled(lm, RING_TIP, RING_PIP)
        && is_finger_curled(lm, PINKY_TIP, PINKY_PIP)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PinchFinger {
    Index,
    Middle,
    Ring,
}

#[derive(Default)]
struct HandPinchState {
    active: Option<PinchFinger>,
    pending_since: Option<f64>,
    last_trigger_t: f64,
}

impl HandPinchState {
    fn new() -> Self {
        Self {
            active: None,
            pending_since: None,
            last_trigger_t: -1e9,
        }
    }

    fn reset(&mut self) {
        self.active = None;
        self.pending_since = None;
    }

    fn is_active(&self) -> bool {
        self.active.is_some()
    }

    /// Evaluates index/middle/ring ratios with hysteresis + short settle delay so
    /// passing over middle to reach ring does not misfire middle.
    fn update(
        &mut self,
        idx_ratio: f32,
        mid_ratio: f32,
        ring_ratio: f32,
        gcfg: &GestureConfig,
        t: f64,
        cooldown: f64,
    ) -> Option<PinchFinger> {
        if let Some(finger) = self.active {
            let (ratio, up) = match finger {
                PinchFinger::Index => (idx_ratio, gcfg.left_pinch_up),
                PinchFinger::Middle => (mid_ratio, gcfg.middle_pinch_up),
                PinchFinger::Ring => (ring_ratio, gcfg.right_pinch_up),
            };
            if ratio > up {
                self.active = None;
            }
            self.pending_since = None;
            return None;
        }

        let candidates = [
            (PinchFinger::Index, idx_ratio / gcfg.left_pinch_down, idx_ratio < gcfg.left_pinch_down),
            (PinchFinger::Middle, mid_ratio / gcfg.middle_pinch_down, mid_ratio < gcfg.middle_pinch_down),
            (PinchFinger::Ring, ring_ratio / gcfg.right_pinch_down, ring_ratio < gcfg.right_pinch_down),
        ];

        let best = candidates
            .into_iter()
            .filter(|&(_, _, hit)| hit)
            .min_by(|a, b| a.1.total_cmp(&b.1));

        let Some((finger, _, _)) = best else {
            self.pending_since = None;
            return None;
        };

        let start = *self.pending_since.get_or_insert(t);
        let clear_index = finger == PinchFinger::Index
            && mid_ratio >= gcfg.middle_pinch_down
            && ring_ratio >= gcfg.right_pinch_down;
        let settled = clear_index || (t - start) >= gcfg.pinch_confirm_seconds;
        if settled && (t - self.last_trigger_t) >= cooldown {
            self.active = Some(finger);
            self.pending_since = None;
            self.last_trigger_t = t;
            return Some(finger);
        }

        None
    }
}

pub struct GestureEngine {
    gcfg: GestureConfig,
    active_box: ActiveBoxConfig,
    filter: OneEuroFilter2D,
    pub paused: bool,

    // Right hand pinch state
    r_pinch: HandPinchState,
    drag_active: bool,
    freeze_until: f64,
    in_pre_pinch: bool,

    // Left hand pinch, fist & swipe state
    l_pinch: HandPinchState,
    l_fist_start_t: Option<f64>,
    l_fist_triggered: bool,
    l_last_fist_t: f64,
    l_swipe_anchor_x: Option<f32>,
    l_last_swipe_t: f64,

    // Two-hand zoom
    zoom_prev_dist: Option<f32>,
    zoom_accum: f64,
    zoom_detent: i32,

    // Fist pause toggle (either hand)
    fist_start_t: Option<f64>,
    last_fist_toggle_t: f64,

    // Right hand 1-finger 4-way scroll
    scroll_v_accum: f64,
    scroll_v_detent: i32,
    scroll_h_accum: f64,
    scroll_h_detent: i32,
    prev_t: Option<f64>,
}

impl GestureEngine {
    pub fn new(
        gcfg: GestureConfig,
        active_box: ActiveBoxConfig,
        one_euro: OneEuroConfig,
        start_paused: bool,
    ) -> Self {
        Self {
            gcfg,
            active_box,
            filter: OneEuroFilter2D::new(one_euro.min_cutoff, one_euro.beta, one_euro.d_cutoff),
            paused: start_paused,
            r_pinch: HandPinchState::new(),
            drag_active: false,
            freeze_until: -1e9,
            in_pre_pinch: false,
            l_pinch: HandPinchState::new(),
            l_fist_start_t: None,
            l_fist_triggered: false,
            l_last_fist_t: -1e9,
            l_swipe_anchor_x: None,
            l_last_swipe_t: -1e9,
            zoom_prev_dist: None,
            zoom_accum: 0.0,
            zoom_detent: 0,
            fist_start_t: None,
            last_fist_toggle_t: -1e9,
            scroll_v_accum: 0.0,
            scroll_v_detent: 0,
            scroll_h_accum: 0.0,
            scroll_h_detent: 0,
            prev_t: None,
        }
    }

    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
        self.r_pinch.reset();
        self.l_pinch.reset();
        self.l_fist_start_t = None;
        self.l_fist_triggered = false;
        self.l_swipe_anchor_x = None;
        self.drag_active = false;
        self.freeze_until = -1e9;
        self.in_pre_pinch = false;
        self.zoom_prev_dist = None;
        self.zoom_accum = 0.0;
        self.zoom_detent = 0;
        self.scroll_v_accum = 0.0;
        self.scroll_v_detent = 0;
        self.scroll_h_accum = 0.0;
        self.scroll_h_detent = 0;
        self.fist_start_t = None;
        self.filter.reset();
    }

    pub fn process_hands(
        &mut self,
        left: Option<&[Landmark]>,
        right: Option<&[Landmark]>,
        t: f64,
    ) -> GestureAction {
        let dt = self
            .prev_t
            .map(|pt| (t - pt).clamp(1e-4, 0.25))
            .unwrap_or(1.0 / 30.0);
        self.prev_t = Some(t);

        let left_lm = left.filter(|l| {
            l.len() >= 21 && self.active_box.contains(l[MIDDLE_MCP][0], l[MIDDLE_MCP][1])
        });
        let right_lm = right.filter(|r| {
            r.len() >= 21 && self.active_box.contains(r[MIDDLE_MCP][0], r[MIDDLE_MCP][1])
        });

        if left_lm.is_none() && right_lm.is_none() {
            self.fist_start_t = None;
            self.r_pinch.reset();
            self.l_pinch.reset();
            self.l_swipe_anchor_x = None;
            self.zoom_prev_dist = None;
            return GestureAction {
                left_drag_held: self.drag_active && !self.paused,
                ..GestureAction::idle(self.paused, if self.paused { "PAUSED" } else { "IDLE" })
            };
        }

        // Right-hand-only fist clutch / 1.0s pause toggle
        let right_fist = right_lm.is_some_and(is_fist);
        if right_fist {
            self.scroll_v_accum = 0.0;
            self.scroll_v_detent = 0;
            self.scroll_h_accum = 0.0;
            self.scroll_h_detent = 0;
            self.zoom_prev_dist = None;
            self.l_swipe_anchor_x = None;

            match self.fist_start_t {
                None => self.fist_start_t = Some(t),
                Some(start)
                    if (t - start) >= self.gcfg.fist_toggle_seconds
                        && (t - self.last_fist_toggle_t) >= self.gcfg.fist_cooldown_seconds =>
                {
                    self.set_paused(!self.paused);
                    self.last_fist_toggle_t = t;
                    return GestureAction::idle(
                        self.paused,
                        if self.paused { "PAUSED" } else { "ACTIVE" },
                    );
                }
                _ => {}
            }

            return GestureAction {
                left_drag_held: self.drag_active && !self.paused,
                ..GestureAction::idle(self.paused, if self.paused { "PAUSED" } else { "CLUTCH" })
            };
        }

        self.fist_start_t = None;

        if self.paused {
            return GestureAction::idle(true, "PAUSED");
        }

        // 1. Check Both Hands Together: Double Pinch (Thumb+Index on BOTH hands) -> ZOOM
        if let (Some(l), Some(r)) = (left_lm, right_lm) {
            let l_palm = dist2d(l[WRIST], l[MIDDLE_MCP]).max(1e-4);
            let r_palm = dist2d(r[WRIST], r[MIDDLE_MCP]).max(1e-4);
            let l_ratio = dist2d(l[THUMB_TIP], l[INDEX_TIP]) / l_palm;
            let r_ratio = dist2d(r[THUMB_TIP], r[INDEX_TIP]) / r_palm;

            let l_pinching = l_ratio < self.gcfg.left_pinch_up;
            let r_pinching = r_ratio < self.gcfg.left_pinch_up;
            if l_pinching && r_pinching && (l_ratio < self.gcfg.left_pinch_down || r_ratio < self.gcfg.left_pinch_down || self.zoom_prev_dist.is_some()) {
                // Keep single-hand latches suppressed during two-hand zoom
                self.l_pinch.active = Some(PinchFinger::Index);
                self.r_pinch.active = Some(PinchFinger::Index);

                let hand_dist = dist2d(l[INDEX_TIP], r[INDEX_TIP]);
                let mut zoom_hi_res = 0;
                let mut zoom_delta = 0;
                if let Some(prev_d) = self.zoom_prev_dist {
                    let delta_d = (hand_dist - prev_d) as f64;
                    if delta_d.abs() > 0.004 {
                        self.zoom_accum += delta_d * self.gcfg.zoom_sensitivity;
                        zoom_hi_res = self.zoom_accum as i32;
                        self.zoom_accum -= zoom_hi_res as f64;
                        self.zoom_detent += zoom_hi_res;
                        zoom_delta = self.zoom_detent / 120;
                        if zoom_delta != 0 {
                            self.zoom_detent -= zoom_delta * 120;
                        }
                    }
                }
                self.zoom_prev_dist = Some(hand_dist);
                return GestureAction {
                    paused: false,
                    gesture_name: "ZOOM",
                    cursor_xy: None,
                    left_click: false,
                    left_drag_held: self.drag_active,
                    right_click: false,
                    scroll_delta: 0,
                    scroll_hi_res: 0,
                    hscroll_delta: 0,
                    hscroll_hi_res: 0,
                    zoom_delta,
                    zoom_hi_res,
                    shortcut: None,
                };
            }
        }
        self.zoom_prev_dist = None;
        self.zoom_accum = 0.0;
        self.zoom_detent = 0;

        // 2. Process Left Hand Only (GNOME & Browser shortcuts)
        let shortcut = left_lm.and_then(|l| self.process_left_hand(l, t));
        if left_lm.is_none() {
            self.l_pinch.reset();
            self.l_fist_start_t = None;
            self.l_fist_triggered = false;
            self.l_swipe_anchor_x = None;
        }

        // 3. Process Right Hand Only (Cursor, Left Click, Drag Toggle, Right Click, Scroll)
        if let Some(r) = right_lm {
            let mut act = self.process_right_hand(r, t, dt);
            act.shortcut = shortcut;
            if shortcut.is_some() && act.gesture_name == "MOVE" {
                act.gesture_name = "SHORTCUT";
            }
            return act;
        }

        self.r_pinch.reset();
        GestureAction {
            paused: false,
            gesture_name: if shortcut.is_some() { "SHORTCUT" } else { "IDLE" },
            left_drag_held: self.drag_active,
            shortcut,
            ..GestureAction::idle(false, "IDLE")
        }
    }

    fn process_left_hand(&mut self, l: &[Landmark], t: f64) -> Option<ShortcutAction> {
        // Left-hand closed fist held for left_fist_seconds (0.5s) -> open GNOME Screenshot UI
        if is_fist(l) {
            self.l_pinch.reset();
            self.l_swipe_anchor_x = None;
            let start = *self.l_fist_start_t.get_or_insert(t);
            if !self.l_fist_triggered
                && (t - start) >= self.gcfg.left_fist_seconds
                && (t - self.l_last_fist_t) >= self.gcfg.left_hand_cooldown
            {
                self.l_fist_triggered = true;
                self.l_last_fist_t = t;
                return Some(ShortcutAction::Screenshot);
            }
            return None;
        }
        self.l_fist_start_t = None;
        self.l_fist_triggered = false;

        let palm = dist2d(l[WRIST], l[MIDDLE_MCP]).max(1e-4);
        let idx_ratio = dist2d(l[THUMB_TIP], l[INDEX_TIP]) / palm;
        let mid_ratio = dist2d(l[THUMB_TIP], l[MIDDLE_TIP]) / palm;
        let ring_ratio = dist2d(l[THUMB_TIP], l[RING_TIP]) / palm;

        if let Some(finger) = self.l_pinch.update(
            idx_ratio,
            mid_ratio,
            ring_ratio,
            &self.gcfg,
            t,
            self.gcfg.left_hand_cooldown,
        ) {
            return Some(match finger {
                PinchFinger::Index => ShortcutAction::GnomeOverview,
                PinchFinger::Middle => ShortcutAction::BrowserBack,
                PinchFinger::Ring => ShortcutAction::BrowserForward,
            });
        }

        // Two-finger horizontal swipe (index + middle extended, ring + pinky not extended) -> Workspace switch
        let two_fingers = is_finger_extended(l, INDEX_TIP, INDEX_PIP)
            && is_finger_extended(l, MIDDLE_TIP, MIDDLE_PIP)
            && !is_finger_extended(l, RING_TIP, RING_PIP)
            && !is_finger_extended(l, PINKY_TIP, PINKY_PIP)
            && idx_ratio > self.gcfg.left_pinch_up
            && mid_ratio > self.gcfg.middle_pinch_up;

        if two_fingers {
            let x = 0.5 * (l[INDEX_TIP][0] + l[MIDDLE_TIP][0]);
            if let Some(anchor) = self.l_swipe_anchor_x {
                let dx = x - anchor;
                if dx.abs() >= self.gcfg.workspace_swipe_threshold
                    && (t - self.l_last_swipe_t) >= self.gcfg.left_hand_cooldown
                {
                    self.l_last_swipe_t = t;
                    self.l_swipe_anchor_x = Some(x);
                    return Some(if dx > 0.0 {
                        ShortcutAction::WorkspaceNext
                    } else {
                        ShortcutAction::WorkspacePrev
                    });
                }
            } else {
                self.l_swipe_anchor_x = Some(x);
            }
        } else {
            self.l_swipe_anchor_x = None;
        }

        None
    }

    fn process_right_hand(&mut self, r: &[Landmark], t: f64, dt: f64) -> GestureAction {
        let palm = dist2d(r[WRIST], r[MIDDLE_MCP]).max(1e-4);
        let idx_ratio = dist2d(r[THUMB_TIP], r[INDEX_TIP]) / palm;
        let mid_ratio = dist2d(r[THUMB_TIP], r[MIDDLE_TIP]) / palm;
        let ring_ratio = dist2d(r[THUMB_TIP], r[RING_TIP]) / palm;

        // Pre-pinch cursor freeze
        let min_ratio = idx_ratio.min(mid_ratio).min(ring_ratio);
        if min_ratio < self.gcfg.pinch_freeze_ratio {
            if !self.in_pre_pinch {
                self.in_pre_pinch = true;
                self.freeze_until = self.freeze_until.max(t + self.gcfg.pinch_freeze_seconds);
            }
        } else {
            self.in_pre_pinch = false;
        }

        let mut left_click = false;
        let mut right_click = false;

        if let Some(finger) = self.r_pinch.update(
            idx_ratio,
            mid_ratio,
            ring_ratio,
            &self.gcfg,
            t,
            self.gcfg.click_cooldown,
        ) {
            match finger {
                PinchFinger::Index => {
                    left_click = true;
                    self.drag_active = false;
                }
                PinchFinger::Middle => {
                    self.drag_active = !self.drag_active;
                }
                PinchFinger::Ring => {
                    right_click = true;
                }
            }
            self.freeze_until = self.freeze_until.max(t + self.gcfg.pinch_freeze_seconds);
        }

        // One-finger 4-way scroll (only index extended, no pinch/drag)
        let index_ext = is_finger_extended(r, INDEX_TIP, INDEX_PIP);
        let middle_curled = is_finger_curled(r, MIDDLE_TIP, MIDDLE_PIP);
        let ring_curled = is_finger_curled(r, RING_TIP, RING_PIP);
        let pinky_curled = is_finger_curled(r, PINKY_TIP, PINKY_PIP);

        if !self.drag_active
            && !self.r_pinch.is_active()
            && index_ext
            && middle_curled
            && ring_curled
            && pinky_curled
        {
            let (nx, ny) = self.active_box.map_point(r[INDEX_TIP][0], r[INDEX_TIP][1]);
            let dz = self.gcfg.scroll_center_deadzone;
            let span = (0.5 - dz).max(1e-4);

            let dy_off = 0.5 - ny;
            let vy = if dy_off.abs() > dz {
                let norm_y = ((dy_off.abs() - dz) / span) as f64;
                if dy_off > 0.0 {
                    norm_y * 1.6
                } else {
                    -(norm_y * 1.6)
                }
            } else {
                0.0
            };

            let dx_off = nx - 0.5;
            let vx = if dx_off.abs() > dz {
                let norm_x = ((dx_off.abs() - dz) / span) as f64;
                if dx_off > 0.0 {
                    norm_x * 1.6
                } else {
                    -(norm_x * 1.6)
                }
            } else {
                0.0
            };

            self.scroll_v_accum += vy * self.gcfg.scroll_edge_speed * dt;
            let v_hi_res = self.scroll_v_accum as i32;
            self.scroll_v_accum -= v_hi_res as f64;
            self.scroll_v_detent += v_hi_res;
            let v_detent = self.scroll_v_detent / 120;
            if v_detent != 0 {
                self.scroll_v_detent -= v_detent * 120;
            }

            self.scroll_h_accum += vx * self.gcfg.scroll_edge_speed * dt;
            let h_hi_res = self.scroll_h_accum as i32;
            self.scroll_h_accum -= h_hi_res as f64;
            self.scroll_h_detent += h_hi_res;
            let h_detent = self.scroll_h_detent / 120;
            if h_detent != 0 {
                self.scroll_h_detent -= h_detent * 120;
            }

            return GestureAction {
                paused: false,
                gesture_name: "SCROLL",
                cursor_xy: None,
                left_click: false,
                left_drag_held: false,
                right_click: false,
                scroll_delta: v_detent,
                scroll_hi_res: v_hi_res,
                hscroll_delta: h_detent,
                hscroll_hi_res: h_hi_res,
                zoom_delta: 0,
                zoom_hi_res: 0,
                shortcut: None,
            };
        }

        self.scroll_v_accum = 0.0;
        self.scroll_v_detent = 0;
        self.scroll_h_accum = 0.0;
        self.scroll_h_detent = 0;

        let cursor_xy = if t < self.freeze_until {
            None
        } else {
            let (raw_x, raw_y) = self.active_box.map_point(r[MIDDLE_MCP][0], r[MIDDLE_MCP][1]);
            let (fx, fy) = self.filter.filter(raw_x as f64, raw_y as f64, t);
            Some((fx as f32, fy as f32))
        };

        let gesture_name = if left_click {
            "LEFT_CLICK"
        } else if right_click {
            "RIGHT_CLICK"
        } else if self.drag_active {
            "LEFT_DRAG"
        } else {
            "MOVE"
        };

        GestureAction {
            paused: false,
            gesture_name,
            cursor_xy,
            left_click,
            left_drag_held: self.drag_active,
            right_click,
            scroll_delta: 0,
            scroll_hi_res: 0,
            hscroll_delta: 0,
            hscroll_hi_res: 0,
            zoom_delta: 0,
            zoom_hi_res: 0,
            shortcut: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_hand() -> Vec<Landmark> {
        let mut lm = vec![[0.5, 0.5, 0.0]; 21];
        lm[WRIST] = [0.5, 0.7, 0.0];
        lm[MIDDLE_MCP] = [0.5, 0.5, 0.0];

        lm[INDEX_PIP] = [0.45, 0.45, 0.0];
        lm[INDEX_TIP] = [0.45, 0.30, 0.0];

        lm[MIDDLE_PIP] = [0.50, 0.44, 0.0];
        lm[MIDDLE_TIP] = [0.50, 0.28, 0.0];

        lm[RING_PIP] = [0.55, 0.45, 0.0];
        lm[RING_TIP] = [0.55, 0.31, 0.0];

        lm[PINKY_PIP] = [0.60, 0.48, 0.0];
        lm[PINKY_TIP] = [0.60, 0.36, 0.0];

        lm[THUMB_TIP] = [0.32, 0.52, 0.0];
        lm
    }

    fn make_engine(start_paused: bool) -> GestureEngine {
        GestureEngine::new(
            GestureConfig::default(),
            ActiveBoxConfig {
                left: 0.2,
                right: 0.8,
                top: 0.2,
                bottom: 0.8,
                buffer_margin: 0.0,
            },
            OneEuroConfig::default(),
            start_paused,
        )
    }

    #[test]
    fn right_left_click_is_single_tap_and_middle_pinch_toggles_drag() {
        let mut eng = make_engine(false);
        let mut lm = base_hand();

        // Thumb + Index -> single left click immediately (0ms, no drag held)
        lm[THUMB_TIP] = [0.45, 0.31, 0.0];
        let act = eng.process_hands(None, Some(&lm), 1.00);
        assert!(act.left_click);
        assert!(!act.left_drag_held);
        assert_eq!(act.gesture_name, "LEFT_CLICK");

        // Release
        lm[THUMB_TIP] = [0.32, 0.52, 0.0];
        eng.process_hands(None, Some(&lm), 1.15);

        // 1st Thumb + Middle pinch -> starts drag
        lm[THUMB_TIP] = [0.50, 0.29, 0.0];
        eng.process_hands(None, Some(&lm), 1.50);
        let d1 = eng.process_hands(None, Some(&lm), 1.55);
        assert!(d1.left_drag_held);
        assert_eq!(d1.gesture_name, "LEFT_DRAG");

        // Release fingers while drag stays active
        lm[THUMB_TIP] = [0.32, 0.52, 0.0];
        let d_move = eng.process_hands(None, Some(&lm), 1.80);
        assert!(d_move.left_drag_held);
        assert!(d_move.cursor_xy.is_some());

        // 2nd Thumb + Middle pinch -> ends drag
        lm[THUMB_TIP] = [0.50, 0.29, 0.0];
        eng.process_hands(None, Some(&lm), 2.20);
        let d2 = eng.process_hands(None, Some(&lm), 2.25);
        assert!(!d2.left_drag_held);
        assert_eq!(d2.gesture_name, "MOVE");
    }

    #[test]
    fn right_ring_pinch_triggers_right_click() {
        let mut eng = make_engine(false);
        let mut lm = base_hand();

        lm[THUMB_TIP] = [0.55, 0.31, 0.0];
        eng.process_hands(None, Some(&lm), 1.00);
        let act1 = eng.process_hands(None, Some(&lm), 1.05);
        assert!(act1.right_click);
        assert_eq!(act1.gesture_name, "RIGHT_CLICK");

        let act2 = eng.process_hands(None, Some(&lm), 1.10);
        assert!(!act2.right_click);
    }

    #[test]
    fn passing_over_middle_to_ring_does_not_misfire_middle() {
        let mut eng = make_engine(false);
        let mut lm = base_hand();

        // Frame 1: thumb passes near middle on the way to ring
        lm[THUMB_TIP] = [0.50, 0.29, 0.0];
        let pass = eng.process_hands(None, Some(&lm), 1.00);
        assert!(!pass.left_drag_held);

        // Frame 2 (50ms later): thumb settles on ring
        lm[THUMB_TIP] = [0.55, 0.31, 0.0];
        let act = eng.process_hands(None, Some(&lm), 1.05);
        assert!(!act.left_drag_held);
        assert!(act.right_click);
    }

    #[test]
    fn left_hand_shortcuts_overview_back_forward_and_workspace() {
        let mut eng = make_engine(false);
        let mut left = base_hand();

        // Thumb + Index -> GNOME Overview immediately
        left[THUMB_TIP] = [0.45, 0.31, 0.0];
        let a1 = eng.process_hands(Some(&left), None, 1.00);
        assert_eq!(a1.shortcut, Some(ShortcutAction::GnomeOverview));

        // Release, then Thumb + Middle -> Browser Back
        left[THUMB_TIP] = [0.32, 0.52, 0.0];
        eng.process_hands(Some(&left), None, 1.20);
        left[THUMB_TIP] = [0.50, 0.29, 0.0];
        eng.process_hands(Some(&left), None, 2.00);
        let a2 = eng.process_hands(Some(&left), None, 2.05);
        assert_eq!(a2.shortcut, Some(ShortcutAction::BrowserBack));

        // Release, then Thumb + Ring -> Browser Forward
        left[THUMB_TIP] = [0.32, 0.52, 0.0];
        eng.process_hands(Some(&left), None, 2.20);
        left[THUMB_TIP] = [0.55, 0.31, 0.0];
        eng.process_hands(Some(&left), None, 3.00);
        let a3 = eng.process_hands(Some(&left), None, 3.05);
        assert_eq!(a3.shortcut, Some(ShortcutAction::BrowserForward));

        // Two-finger horizontal swipe -> WorkspaceNext
        left = base_hand();
        left[RING_TIP] = [0.55, 0.62, 0.0];
        left[PINKY_TIP] = [0.60, 0.64, 0.0];
        eng.process_hands(Some(&left), None, 4.0);
        left[INDEX_TIP][0] += 0.16;
        left[MIDDLE_TIP][0] += 0.16;
        let a4 = eng.process_hands(Some(&left), None, 4.1);
        assert_eq!(a4.shortcut, Some(ShortcutAction::WorkspaceNext));
    }

    #[test]
    fn double_pinch_zooms_and_suppresses_single_hand_actions() {
        let mut eng = make_engine(false);
        let mut left = base_hand();
        let mut right = base_hand();

        // Shift left hand to x ~ 0.3, right hand to x ~ 0.7, both pinching thumb+index
        for p in &mut left {
            p[0] -= 0.2;
        }
        for p in &mut right {
            p[0] += 0.2;
        }
        left[THUMB_TIP] = [left[INDEX_TIP][0], left[INDEX_TIP][1] + 0.01, 0.0];
        right[THUMB_TIP] = [right[INDEX_TIP][0], right[INDEX_TIP][1] + 0.01, 0.0];

        let z1 = eng.process_hands(Some(&left), Some(&right), 1.0);
        assert_eq!(z1.gesture_name, "ZOOM");
        assert!(!z1.left_click);
        assert_eq!(z1.shortcut, None);

        // Move hands apart -> positive zoom_hi_res
        left[INDEX_TIP][0] -= 0.08;
        left[THUMB_TIP][0] -= 0.08;
        right[INDEX_TIP][0] += 0.08;
        right[THUMB_TIP][0] += 0.08;

        let z2 = eng.process_hands(Some(&left), Some(&right), 1.05);
        assert_eq!(z2.gesture_name, "ZOOM");
        assert!(z2.zoom_hi_res > 0);
    }

    #[test]
    fn one_finger_scroll_all_directions() {
        let mut eng = make_engine(false);
        let index_at = |ix: f32, iy: f32| -> Vec<Landmark> {
            let mut lm = base_hand();
            let dx = ix - lm[INDEX_TIP][0];
            let dy = iy - lm[INDEX_TIP][1];
            for p in &mut lm {
                p[0] += dx;
                p[1] += dy;
            }
            let [wx, wy, _] = lm[WRIST];
            lm[MIDDLE_MCP][0] = lm[MIDDLE_MCP][0].clamp(0.25, 0.75);
            lm[MIDDLE_MCP][1] = lm[MIDDLE_MCP][1].clamp(0.25, 0.75);
            lm[MIDDLE_TIP] = [wx, wy - 0.08, 0.0];
            lm[RING_TIP] = [wx + 0.05, wy - 0.08, 0.0];
            lm[PINKY_TIP] = [wx + 0.10, wy - 0.06, 0.0];
            lm
        };

        let center = eng.process_hands(None, Some(&index_at(0.50, 0.50)), 0.0);
        assert_eq!(center.gesture_name, "SCROLL");
        assert_eq!(center.scroll_hi_res, 0);
        assert_eq!(center.hscroll_hi_res, 0);

        assert!(eng.process_hands(None, Some(&index_at(0.50, 0.25)), 0.05).scroll_hi_res > 0);
        assert!(eng.process_hands(None, Some(&index_at(0.50, 0.75)), 0.10).scroll_hi_res < 0);
        assert!(eng.process_hands(None, Some(&index_at(0.25, 0.50)), 0.15).hscroll_hi_res < 0);
        assert!(eng.process_hands(None, Some(&index_at(0.75, 0.50)), 0.20).hscroll_hi_res > 0);
    }

    #[test]
    fn fist_hold_toggles_pause() {
        let mut eng = make_engine(false);
        let mut lm = base_hand();
        lm[INDEX_TIP] = [0.45, 0.62, 0.0];
        lm[MIDDLE_TIP] = [0.50, 0.62, 0.0];
        lm[RING_TIP] = [0.55, 0.62, 0.0];
        lm[PINKY_TIP] = [0.60, 0.62, 0.0];

        let act1 = eng.process_hands(None, Some(&lm), 0.0);
        assert!(!act1.paused);
        assert_eq!(act1.gesture_name, "CLUTCH");

        let act2 = eng.process_hands(None, Some(&lm), 1.05);
        assert!(act2.paused);
        assert_eq!(act2.gesture_name, "PAUSED");
    }

    #[test]
    fn left_fist_opens_screenshot_and_does_not_pause() {
        let mut eng = make_engine(false);
        let mut lm = base_hand();
        lm[INDEX_TIP] = [0.45, 0.62, 0.0];
        lm[MIDDLE_TIP] = [0.50, 0.62, 0.0];
        lm[RING_TIP] = [0.55, 0.62, 0.0];
        lm[PINKY_TIP] = [0.60, 0.62, 0.0];

        let a_early = eng.process_hands(Some(&lm), None, 1.0);
        assert!(!a_early.paused);
        assert_eq!(a_early.shortcut, None);

        let a_still_early = eng.process_hands(Some(&lm), None, 1.3);
        assert_eq!(a_still_early.shortcut, None);

        let act = eng.process_hands(Some(&lm), None, 1.55);
        assert!(!act.paused);
        assert_eq!(act.shortcut, Some(ShortcutAction::Screenshot));
    }

    #[test]
    fn middle_mcp_edge_maps_to_screen_edges_and_outside_box_is_ignored() {
        let mut eng = make_engine(false);
        let mut r = base_hand();

        // MIDDLE_MCP at top-left border of active_box (0.2, 0.2) -> cursor (0.0, 0.0)
        r[MIDDLE_MCP] = [0.2, 0.2, 0.0];
        let a_tl = eng.process_hands(None, Some(&r), 0.0);
        assert_eq!(a_tl.cursor_xy, Some((0.0, 0.0)));

        // MIDDLE_MCP outside active_box (0.1, 0.5) -> IDLE, no cursor move, no click
        r[MIDDLE_MCP] = [0.1, 0.5, 0.0];
        r[THUMB_TIP] = [0.45, 0.31, 0.0];
        let a_out = eng.process_hands(None, Some(&r), 0.1);
        assert_eq!(a_out.gesture_name, "IDLE");
        assert_eq!(a_out.cursor_xy, None);
        assert!(!a_out.left_click);

        // Left hand with MIDDLE_MCP outside active_box -> no shortcut
        let mut l = base_hand();
        l[MIDDLE_MCP] = [0.1, 0.5, 0.0];
        l[THUMB_TIP] = [0.45, 0.31, 0.0];
        let a_left_out = eng.process_hands(Some(&l), None, 0.2);
        assert_eq!(a_left_out.shortcut, None);
    }

    #[test]
    fn buffer_zone_reaches_screen_edge_early_and_keeps_clicks_active() {
        let mut eng = GestureEngine::new(
            GestureConfig::default(),
            ActiveBoxConfig {
                left: 0.2,
                right: 0.8,
                top: 0.2,
                bottom: 0.8,
                buffer_margin: 0.05,
            },
            OneEuroConfig::default(),
            false,
        );
        let mut r = base_hand();

        // Shift whole hand so MIDDLE_MCP sits inside invisible buffer zone (x=0.22, y=0.22):
        // cursor is clamped at screen edge 0.0 AND click still works!
        let dx = 0.22 - r[MIDDLE_MCP][0];
        let dy = 0.22 - r[MIDDLE_MCP][1];
        for p in &mut r {
            p[0] += dx;
            p[1] += dy;
        }
        r[THUMB_TIP] = [r[INDEX_TIP][0], r[INDEX_TIP][1] + 0.01, 0.0];
        let act = eng.process_hands(None, Some(&r), 1.0);
        assert_eq!(act.cursor_xy, None); // frozen on click
        assert!(act.left_click);

        // Moving inside buffer zone keeps cursor at (0.0, 0.0)
        r[THUMB_TIP] = [r[WRIST][0] - 0.18, r[WRIST][1] - 0.18, 0.0];
        let act_move = eng.process_hands(None, Some(&r), 1.4);
        assert_eq!(act_move.cursor_xy, Some((0.0, 0.0)));
    }
}
