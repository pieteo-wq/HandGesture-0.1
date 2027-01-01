use crate::config::{ActiveBoxConfig, GestureConfig, OneEuroConfig};
use crate::filters::OneEuroFilter2D;

pub type Landmark = [f32; 3];

pub const WRIST: usize = 0;
pub const THUMB_TIP: usize = 4;
pub const INDEX_PIP: usize = 6;
pub const INDEX_TIP: usize = 8;
pub const MIDDLE_MCP: usize = 9;
pub const MIDDLE_PIP: usize = 10;
pub const MIDDLE_TIP: usize = 12;
pub const RING_PIP: usize = 14;
pub const RING_TIP: usize = 16;
pub const PINKY_PIP: usize = 18;
pub const PINKY_TIP: usize = 20;

#[derive(Debug, Clone)]
pub struct GestureAction {
    pub paused: bool,
    pub gesture_name: &'static str,
    pub cursor_xy: Option<(f32, f32)>,
    pub left_pressed: bool,
    pub right_click: bool,
    pub scroll_delta: i32,
    pub scroll_hi_res: i32,
    pub hscroll_delta: i32,
    pub hscroll_hi_res: i32,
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

pub struct GestureEngine {
    gcfg: GestureConfig,
    active_box: ActiveBoxConfig,
    filter: OneEuroFilter2D,
    pub paused: bool,

    left_pinched: bool,
    right_pinched: bool,
    last_right_click_t: f64,
    freeze_until: f64,
    in_pre_pinch: bool,

    fist_start_t: Option<f64>,
    last_fist_toggle_t: f64,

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
            left_pinched: false,
            right_pinched: false,
            last_right_click_t: -1e9,
            freeze_until: -1e9,
            in_pre_pinch: false,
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
        self.left_pinched = false;
        self.right_pinched = false;
        self.freeze_until = -1e9;
        self.in_pre_pinch = false;
        self.scroll_v_accum = 0.0;
        self.scroll_v_detent = 0;
        self.scroll_h_accum = 0.0;
        self.scroll_h_detent = 0;
        self.fist_start_t = None;
        self.filter.reset();
    }

    pub fn process(&mut self, landmarks: Option<&[Landmark]>, t: f64) -> GestureAction {
        let dt = self
            .prev_t
            .map(|pt| (t - pt).clamp(1e-4, 0.25))
            .unwrap_or(1.0 / 30.0);
        self.prev_t = Some(t);

        let Some(lm) = landmarks.filter(|l| l.len() >= 21) else {
            self.fist_start_t = None;
            self.right_pinched = false;
            self.left_pinched = false;
            return GestureAction {
                paused: self.paused,
                gesture_name: if self.paused { "PAUSED" } else { "IDLE" },
                cursor_xy: None,
                left_pressed: false,
                right_click: false,
                scroll_delta: 0,
                scroll_hi_res: 0,
                hscroll_delta: 0,
                hscroll_hi_res: 0,
            };
        };

        let is_fist = is_finger_curled(lm, INDEX_TIP, INDEX_PIP)
            && is_finger_curled(lm, MIDDLE_TIP, MIDDLE_PIP)
            && is_finger_curled(lm, RING_TIP, RING_PIP)
            && is_finger_curled(lm, PINKY_TIP, PINKY_PIP);

        if is_fist {
            self.scroll_v_accum = 0.0;
            self.scroll_v_detent = 0;
            self.scroll_h_accum = 0.0;
            self.scroll_h_detent = 0;
            self.left_pinched = false;
            self.right_pinched = false;

            match self.fist_start_t {
                None => self.fist_start_t = Some(t),
                Some(start)
                    if (t - start) >= self.gcfg.fist_toggle_seconds
                        && (t - self.last_fist_toggle_t) >= self.gcfg.fist_cooldown_seconds =>
                {
                    self.set_paused(!self.paused);
                    self.last_fist_toggle_t = t;
                    return GestureAction {
                        paused: self.paused,
                        gesture_name: if self.paused { "PAUSED" } else { "ACTIVE" },
                        cursor_xy: None,
                        left_pressed: false,
                        right_click: false,
                        scroll_delta: 0,
                        scroll_hi_res: 0,
                        hscroll_delta: 0,
                        hscroll_hi_res: 0,
                    };
                }
                _ => {}
            }

            return GestureAction {
                paused: self.paused,
                gesture_name: if self.paused { "PAUSED" } else { "CLUTCH" },
                cursor_xy: None,
                left_pressed: false,
                right_click: false,
                scroll_delta: 0,
                scroll_hi_res: 0,
                hscroll_delta: 0,
                hscroll_hi_res: 0,
            };
        }

        self.fist_start_t = None;

        if self.paused {
            return GestureAction {
                paused: true,
                gesture_name: "PAUSED",
                cursor_xy: None,
                left_pressed: false,
                right_click: false,
                scroll_delta: 0,
                scroll_hi_res: 0,
                hscroll_delta: 0,
                hscroll_hi_res: 0,
            };
        }

        let palm_size = dist2d(lm[WRIST], lm[MIDDLE_MCP]).max(1e-4);
        let left_ratio = dist2d(lm[THUMB_TIP], lm[INDEX_TIP]) / palm_size;
        let right_ratio = dist2d(lm[THUMB_TIP], lm[MIDDLE_TIP]) / palm_size;

        let mut left_want = !self.left_pinched && left_ratio < self.gcfg.left_pinch_down;
        let mut right_want = !self.right_pinched && right_ratio < self.gcfg.right_pinch_down;
        if left_want && right_want {
            if right_ratio < left_ratio {
                left_want = false;
            } else {
                right_want = false;
            }
        }

        if left_want {
            self.left_pinched = true;
            self.freeze_until = self.freeze_until.max(t + self.gcfg.drag_delay_seconds);
        } else if self.left_pinched && left_ratio > self.gcfg.left_pinch_up {
            self.left_pinched = false;
        }

        let mut right_click = false;
        if !self.left_pinched {
            if right_want {
                self.right_pinched = true;
                self.freeze_until = self.freeze_until.max(t + self.gcfg.drag_delay_seconds);
                if (t - self.last_right_click_t) >= self.gcfg.right_click_cooldown {
                    right_click = true;
                    self.last_right_click_t = t;
                }
            } else if self.right_pinched && right_ratio > self.gcfg.right_pinch_up {
                self.right_pinched = false;
            }
        } else {
            self.right_pinched = false;
        }

        let min_ratio = left_ratio.min(right_ratio);
        if !self.left_pinched && !self.right_pinched {
            if min_ratio < self.gcfg.pinch_freeze_ratio {
                if !self.in_pre_pinch {
                    self.in_pre_pinch = true;
                    self.freeze_until =
                        self.freeze_until.max(t + self.gcfg.pinch_freeze_seconds);
                }
            } else {
                self.in_pre_pinch = false;
            }
        } else {
            self.in_pre_pinch = true;
        }

        let index_ext = is_finger_extended(lm, INDEX_TIP, INDEX_PIP);
        let middle_curled = is_finger_curled(lm, MIDDLE_TIP, MIDDLE_PIP);
        let ring_curled = is_finger_curled(lm, RING_TIP, RING_PIP);
        let pinky_curled = is_finger_curled(lm, PINKY_TIP, PINKY_PIP);

        if !self.left_pinched
            && !self.right_pinched
            && index_ext
            && middle_curled
            && ring_curled
            && pinky_curled
        {
            let (nx, ny) = self.active_box.map_point(lm[INDEX_TIP][0], lm[INDEX_TIP][1]);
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
                left_pressed: false,
                right_click: false,
                scroll_delta: v_detent,
                scroll_hi_res: v_hi_res,
                hscroll_delta: h_detent,
                hscroll_hi_res: h_hi_res,
            };
        }

        self.scroll_v_accum = 0.0;
        self.scroll_v_detent = 0;
        self.scroll_h_accum = 0.0;
        self.scroll_h_detent = 0;

        let cursor_xy = if t < self.freeze_until {
            None
        } else {
            let (raw_x, raw_y) = self.active_box.map_point(lm[INDEX_TIP][0], lm[INDEX_TIP][1]);
            let (fx, fy) = self.filter.filter(raw_x as f64, raw_y as f64, t);
            Some((fx as f32, fy as f32))
        };

        let gesture_name = if right_click {
            "RIGHT_CLICK"
        } else if self.left_pinched {
            "LEFT_DRAG"
        } else {
            "MOVE"
        };

        GestureAction {
            paused: false,
            gesture_name,
            cursor_xy,
            left_pressed: self.left_pinched,
            right_click,
            scroll_delta: 0,
            scroll_hi_res: 0,
            hscroll_delta: 0,
            hscroll_hi_res: 0,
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
            },
            OneEuroConfig::default(),
            start_paused,
        )
    }

    #[test]
    fn left_pinch_hysteresis_and_drag() {
        let mut eng = make_engine(false);
        let mut lm = base_hand();

        let act = eng.process(Some(&lm), 0.0);
        assert_eq!(act.gesture_name, "MOVE");
        assert!(!act.left_pressed);
        assert!(act.cursor_xy.is_some());

        lm[THUMB_TIP] = [0.45, 0.32, 0.0];
        let act = eng.process(Some(&lm), 0.05);
        assert!(act.left_pressed);
        assert_eq!(act.gesture_name, "LEFT_DRAG");
        assert!(act.cursor_xy.is_none());

        let act_drag = eng.process(Some(&lm), 0.30);
        assert!(act_drag.left_pressed);
        assert!(act_drag.cursor_xy.is_some());

        lm[THUMB_TIP] = [0.45, 0.345, 0.0];
        let act = eng.process(Some(&lm), 0.35);
        assert!(act.left_pressed);

        lm[THUMB_TIP] = [0.45, 0.37, 0.0];
        let act = eng.process(Some(&lm), 0.40);
        assert!(!act.left_pressed);
        assert_eq!(act.gesture_name, "MOVE");
    }

    #[test]
    fn right_click_triggers_once_per_pinch() {
        let mut eng = make_engine(false);
        let mut lm = base_hand();

        lm[THUMB_TIP] = [0.50, 0.285, 0.0];
        let act1 = eng.process(Some(&lm), 1.0);
        assert!(act1.right_click);
        assert_eq!(act1.gesture_name, "RIGHT_CLICK");

        let act2 = eng.process(Some(&lm), 1.05);
        assert!(!act2.right_click);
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
            lm[MIDDLE_TIP] = [wx, wy - 0.08, 0.0];
            lm[RING_TIP] = [wx + 0.05, wy - 0.08, 0.0];
            lm[PINKY_TIP] = [wx + 0.10, wy - 0.06, 0.0];
            lm
        };

        let center = eng.process(Some(&index_at(0.50, 0.50)), 0.0);
        assert_eq!(center.gesture_name, "SCROLL");
        assert_eq!(center.scroll_hi_res, 0);
        assert_eq!(center.hscroll_hi_res, 0);

        assert!(eng.process(Some(&index_at(0.50, 0.25)), 0.05).scroll_hi_res > 0);
        assert!(eng.process(Some(&index_at(0.50, 0.75)), 0.10).scroll_hi_res < 0);
        assert!(eng.process(Some(&index_at(0.25, 0.50)), 0.15).hscroll_hi_res < 0);
        assert!(eng.process(Some(&index_at(0.75, 0.50)), 0.20).hscroll_hi_res > 0);
    }

    #[test]
    fn fist_hold_toggles_pause() {
        let mut eng = make_engine(false);
        let mut lm = base_hand();
        lm[INDEX_TIP] = [0.45, 0.62, 0.0];
        lm[MIDDLE_TIP] = [0.50, 0.62, 0.0];
        lm[RING_TIP] = [0.55, 0.62, 0.0];
        lm[PINKY_TIP] = [0.60, 0.62, 0.0];

        let act1 = eng.process(Some(&lm), 0.0);
        assert!(!act1.paused);
        assert_eq!(act1.gesture_name, "CLUTCH");

        let act2 = eng.process(Some(&lm), 0.85);
        assert!(act2.paused);
        assert_eq!(act2.gesture_name, "PAUSED");
    }
}
