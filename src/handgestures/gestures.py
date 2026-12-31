"""Deterministic hand gesture state machine for mouse control."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from handgestures.config import ActiveBoxConfig, GestureConfig, OneEuroConfig
from handgestures.filters import OneEuroFilter2D

Landmark = tuple[float, float, float]

# MediaPipe hand landmark indices
WRIST = 0
THUMB_TIP = 4
INDEX_PIP = 6
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_TIP = 12
RING_PIP = 14
RING_TIP = 16
PINKY_PIP = 18
PINKY_TIP = 20


@dataclass(slots=True)
class GestureAction:
    """Output of the gesture state machine for a single frame."""

    paused: bool
    gesture_name: str
    cursor_xy: tuple[float, float] | None = None
    left_pressed: bool = False
    right_click: bool = False
    scroll_delta: int = 0
    scroll_hi_res: int = 0
    hscroll_delta: int = 0
    hscroll_hi_res: int = 0


def _dist2d(a: Landmark, b: Landmark) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _is_finger_extended(lm: Sequence[Landmark], tip_idx: int, pip_idx: int) -> bool:
    return _dist2d(lm[tip_idx], lm[WRIST]) > _dist2d(lm[pip_idx], lm[WRIST]) * 1.08


def _is_finger_curled(lm: Sequence[Landmark], tip_idx: int, pip_idx: int) -> bool:
    return _dist2d(lm[tip_idx], lm[WRIST]) < _dist2d(lm[pip_idx], lm[WRIST]) * 1.02


class GestureEngine:
    """Translates 21 hand landmarks into smoothed cursor and click/scroll actions."""

    def __init__(
        self,
        gesture_cfg: GestureConfig,
        active_box: ActiveBoxConfig,
        one_euro_cfg: OneEuroConfig,
        start_paused: bool = False,
    ) -> None:
        self._gcfg = gesture_cfg
        self._box = active_box
        self._filter = OneEuroFilter2D(
            min_cutoff=one_euro_cfg.min_cutoff,
            beta=one_euro_cfg.beta,
            d_cutoff=one_euro_cfg.d_cutoff,
        )
        self.paused = start_paused

        self._left_pinched = False
        self._right_pinched = False
        self._last_right_click_t = -1e9
        self._freeze_until = -1e9
        self._in_pre_pinch = False

        self._fist_start_t: float | None = None
        self._last_fist_toggle_t = -1e9

        self._scroll_v_accum = 0.0
        self._scroll_v_detent = 0
        self._scroll_h_accum = 0.0
        self._scroll_h_detent = 0
        self._prev_t: float | None = None

    def set_paused(self, paused: bool) -> None:
        """Explicitly set pause state and clear transient gesture state."""
        self.paused = paused
        self._left_pinched = False
        self._right_pinched = False
        self._freeze_until = -1e9
        self._in_pre_pinch = False
        self._scroll_v_accum = 0.0
        self._scroll_v_detent = 0
        self._scroll_h_accum = 0.0
        self._scroll_h_detent = 0
        self._fist_start_t = None
        self._filter.reset()

    def process(self, landmarks: Sequence[Landmark] | None, t: float) -> GestureAction:
        """Process landmarks at timestamp t (seconds) and return mouse actions."""
        dt = max(t - self._prev_t, 1e-4) if self._prev_t is not None else (1.0 / 30.0)
        dt = min(dt, 0.25)
        self._prev_t = t

        if landmarks is None or len(landmarks) < 21:
            self._fist_start_t = None
            self._right_pinched = False
            if self._left_pinched:
                self._left_pinched = False
            return GestureAction(
                paused=self.paused,
                gesture_name="PAUSED" if self.paused else "IDLE",
                left_pressed=False,
            )

        # Check fist gesture for clutch & pause/resume toggle
        is_fist = (
            _is_finger_curled(landmarks, INDEX_TIP, INDEX_PIP)
            and _is_finger_curled(landmarks, MIDDLE_TIP, MIDDLE_PIP)
            and _is_finger_curled(landmarks, RING_TIP, RING_PIP)
            and _is_finger_curled(landmarks, PINKY_TIP, PINKY_PIP)
        )

        if is_fist:
            self._scroll_v_accum = 0.0
            self._scroll_v_detent = 0
            self._scroll_h_accum = 0.0
            self._scroll_h_detent = 0
            self._left_pinched = False
            self._right_pinched = False
            if self._fist_start_t is None:
                self._fist_start_t = t
            elif (
                (t - self._fist_start_t) >= self._gcfg.fist_toggle_seconds
                and (t - self._last_fist_toggle_t) >= self._gcfg.fist_cooldown_seconds
            ):
                self.set_paused(not self.paused)
                self._last_fist_toggle_t = t
                return GestureAction(
                    paused=self.paused,
                    gesture_name="PAUSED" if self.paused else "ACTIVE",
                )
            return GestureAction(
                paused=self.paused,
                gesture_name="PAUSED" if self.paused else "CLUTCH",
            )

        self._fist_start_t = None

        if self.paused:
            return GestureAction(paused=True, gesture_name="PAUSED")

        palm_size = max(_dist2d(landmarks[WRIST], landmarks[MIDDLE_MCP]), 1e-4)
        left_ratio = _dist2d(landmarks[THUMB_TIP], landmarks[INDEX_TIP]) / palm_size
        right_ratio = _dist2d(landmarks[THUMB_TIP], landmarks[MIDDLE_TIP]) / palm_size

        # Left & right pinch with hysteresis; if both trigger simultaneously, pick closer finger
        left_want = not self._left_pinched and left_ratio < self._gcfg.left_pinch_down
        right_want = not self._right_pinched and right_ratio < self._gcfg.right_pinch_down
        if left_want and right_want:
            if right_ratio < left_ratio:
                left_want = False
            else:
                right_want = False

        if left_want:
            self._left_pinched = True
            self._freeze_until = max(self._freeze_until, t + self._gcfg.drag_delay_seconds)
        elif self._left_pinched and left_ratio > self._gcfg.left_pinch_up:
            self._left_pinched = False

        right_click = False
        if not self._left_pinched:
            if right_want:
                self._right_pinched = True
                self._freeze_until = max(self._freeze_until, t + self._gcfg.drag_delay_seconds)
                if (t - self._last_right_click_t) >= self._gcfg.right_click_cooldown:
                    right_click = True
                    self._last_right_click_t = t
            elif self._right_pinched and right_ratio > self._gcfg.right_pinch_up:
                self._right_pinched = False
        else:
            self._right_pinched = False

        # Pre-pinch cursor freeze: lock pointer briefly when fingers start closing to click
        min_ratio = min(left_ratio, right_ratio)
        if not self._left_pinched and not self._right_pinched:
            if min_ratio < self._gcfg.pinch_freeze_ratio:
                if not self._in_pre_pinch:
                    self._in_pre_pinch = True
                    self._freeze_until = max(self._freeze_until, t + self._gcfg.pinch_freeze_seconds)
            else:
                self._in_pre_pinch = False
        else:
            self._in_pre_pinch = True

        # One-finger scroll: only index extended (middle, ring, pinky curled, no pinch)
        index_ext = _is_finger_extended(landmarks, INDEX_TIP, INDEX_PIP)
        middle_curled = _is_finger_curled(landmarks, MIDDLE_TIP, MIDDLE_PIP)
        ring_curled = _is_finger_curled(landmarks, RING_TIP, RING_PIP)
        pinky_curled = _is_finger_curled(landmarks, PINKY_TIP, PINKY_PIP)

        if (
            not self._left_pinched
            and not self._right_pinched
            and index_ext
            and middle_curled
            and ring_curled
            and pinky_curled
        ):
            # Map index tip into [0, 1] inside the green active_box so the hand
            # stays comfortably inside the camera frame.
            nx, ny = self._box.map_point(landmarks[INDEX_TIP][0], landmarks[INDEX_TIP][1])
            dz = self._gcfg.scroll_center_deadzone
            span = max(0.5 - dz, 1e-4)

            # Vertical: top half (ny < 0.5 - dz) -> UP (+), bottom half (ny > 0.5 + dz) -> DOWN (-)
            dy_off = 0.5 - ny
            if abs(dy_off) > dz:
                norm_y = (abs(dy_off) - dz) / span
                vy = (norm_y * 1.6) if dy_off > 0 else -(norm_y * 1.6)
            else:
                vy = 0.0

            # Horizontal: left half (nx < 0.5 - dz) -> LEFT (-), right half (nx > 0.5 + dz) -> RIGHT (+)
            dx_off = nx - 0.5
            if abs(dx_off) > dz:
                norm_x = (abs(dx_off) - dz) / span
                vx = (norm_x * 1.6) if dx_off > 0 else -(norm_x * 1.6)
            else:
                vx = 0.0

            self._scroll_v_accum += vy * self._gcfg.scroll_edge_speed * dt
            v_hi_res = int(self._scroll_v_accum)
            self._scroll_v_accum -= v_hi_res
            self._scroll_v_detent += v_hi_res
            v_detent = int(self._scroll_v_detent / 120)
            if v_detent != 0:
                self._scroll_v_detent -= v_detent * 120

            self._scroll_h_accum += vx * self._gcfg.scroll_edge_speed * dt
            h_hi_res = int(self._scroll_h_accum)
            self._scroll_h_accum -= h_hi_res
            self._scroll_h_detent += h_hi_res
            h_detent = int(self._scroll_h_detent / 120)
            if h_detent != 0:
                self._scroll_h_detent -= h_detent * 120

            return GestureAction(
                paused=False,
                gesture_name="SCROLL",
                cursor_xy=None,
                left_pressed=False,
                right_click=False,
                scroll_delta=v_detent,
                scroll_hi_res=v_hi_res,
                hscroll_delta=h_detent,
                hscroll_hi_res=h_hi_res,
            )

        self._scroll_v_accum = 0.0
        self._scroll_v_detent = 0
        self._scroll_h_accum = 0.0
        self._scroll_h_detent = 0

        # Cursor movement from index fingertip inside active box + One-Euro filter
        # Freeze cursor during pre-pinch / click grace window to prevent click drift
        cursor_xy: tuple[float, float] | None
        if t < self._freeze_until:
            cursor_xy = None
        else:
            raw_x, raw_y = self._box.map_point(landmarks[INDEX_TIP][0], landmarks[INDEX_TIP][1])
            cursor_xy = self._filter(raw_x, raw_y, t)

        if right_click:
            gesture_name = "RIGHT_CLICK"
        elif self._left_pinched:
            gesture_name = "LEFT_DRAG"
        else:
            gesture_name = "MOVE"

        return GestureAction(
            paused=False,
            gesture_name=gesture_name,
            cursor_xy=cursor_xy,
            left_pressed=self._left_pinched,
            right_click=right_click,
        )
