"""Tests for the deterministic hand gesture state machine."""

from handgestures.config import ActiveBoxConfig, GestureConfig, OneEuroConfig
from handgestures.gestures import (
    INDEX_PIP,
    INDEX_TIP,
    MIDDLE_MCP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    PINKY_PIP,
    PINKY_TIP,
    RING_PIP,
    RING_TIP,
    THUMB_TIP,
    WRIST,
    GestureEngine,
)


def _base_hand() -> list[tuple[float, float, float]]:
    """Return an open neutral hand with palm size 0.2 (wrist=(0.5,0.7), middle_mcp=(0.5,0.5))."""
    lm = [(0.5, 0.5, 0.0)] * 21
    lm[WRIST] = (0.5, 0.7, 0.0)
    lm[MIDDLE_MCP] = (0.5, 0.5, 0.0)

    # Extended fingers (tip farther from wrist than pip)
    lm[INDEX_PIP] = (0.45, 0.45, 0.0)
    lm[INDEX_TIP] = (0.45, 0.30, 0.0)

    lm[MIDDLE_PIP] = (0.50, 0.44, 0.0)
    lm[MIDDLE_TIP] = (0.50, 0.28, 0.0)

    lm[RING_PIP] = (0.55, 0.45, 0.0)
    lm[RING_TIP] = (0.55, 0.31, 0.0)

    lm[PINKY_PIP] = (0.60, 0.48, 0.0)
    lm[PINKY_TIP] = (0.60, 0.36, 0.0)

    # Thumb far from index & middle
    lm[THUMB_TIP] = (0.32, 0.52, 0.0)
    return lm


def _make_engine(start_paused: bool = False) -> GestureEngine:
    return GestureEngine(
        gesture_cfg=GestureConfig(),
        active_box=ActiveBoxConfig(left=0.2, right=0.8, top=0.2, bottom=0.8),
        one_euro_cfg=OneEuroConfig(),
        start_paused=start_paused,
    )


def test_left_pinch_hysteresis_and_drag() -> None:
    eng = _make_engine()
    lm = _base_hand()

    # Normal move
    act = eng.process(lm, t=0.0)
    assert act.gesture_name == "MOVE"
    assert act.left_pressed is False
    assert act.cursor_xy is not None

    # Pinch thumb & index (distance 0.02 / palm 0.2 = 0.10 < 0.16)
    # Cursor is frozen briefly during click grace window to prevent drift
    lm[THUMB_TIP] = (0.45, 0.32, 0.0)
    act = eng.process(lm, t=0.05)
    assert act.left_pressed is True
    assert act.gesture_name == "LEFT_DRAG"
    assert act.cursor_xy is None

    # Holding pinch past drag_delay_seconds (0.20s) resumes cursor movement for drag
    act_drag = eng.process(lm, t=0.30)
    assert act_drag.left_pressed is True
    assert act_drag.cursor_xy is not None

    # Slightly relax into hysteresis band (distance 0.045 / 0.2 = 0.225, between 0.19 and 0.27)
    lm[THUMB_TIP] = (0.45, 0.345, 0.0)
    act = eng.process(lm, t=0.35)
    assert act.left_pressed is True

    # Release past up threshold (distance 0.07 / 0.2 = 0.35 > 0.27)
    lm[THUMB_TIP] = (0.45, 0.37, 0.0)
    act = eng.process(lm, t=0.40)
    assert act.left_pressed is False
    assert act.gesture_name == "MOVE"


def test_right_click_triggers_once_per_pinch() -> None:
    eng = _make_engine()
    lm = _base_hand()

    # Pinch thumb & middle
    lm[THUMB_TIP] = (0.50, 0.285, 0.0)
    act1 = eng.process(lm, t=1.0)
    assert act1.right_click is True
    assert act1.gesture_name == "RIGHT_CLICK"

    # Holding pinch does not re-trigger
    act2 = eng.process(lm, t=1.05)
    assert act2.right_click is False


def _index_only_hand_at(ix: float, iy: float) -> list[tuple[float, float, float]]:
    """Return a hand with only the index finger extended, tip at (ix, iy)."""
    lm = _base_hand()
    dx = ix - lm[INDEX_TIP][0]
    dy = iy - lm[INDEX_TIP][1]
    lm = [(p[0] + dx, p[1] + dy, p[2]) for p in lm]
    # Curl middle, ring, pinky relative to shifted wrist
    wx, wy, _ = lm[WRIST]
    lm[MIDDLE_TIP] = (wx, wy - 0.08, 0.0)
    lm[RING_TIP] = (wx + 0.05, wy - 0.08, 0.0)
    lm[PINKY_TIP] = (wx + 0.10, wy - 0.06, 0.0)
    return lm


def test_one_finger_edge_scroll_all_directions() -> None:
    eng = _make_engine()

    # Center of active box (0.50, 0.50) -> no scroll
    act_center = eng.process(_index_only_hand_at(0.50, 0.50), t=0.0)
    assert act_center.gesture_name == "SCROLL"
    assert act_center.scroll_hi_res == 0
    assert act_center.hscroll_hi_res == 0

    # Upper zone inside active box (y=0.25, still well inside frame) -> scrolls UP (positive)
    act_up = eng.process(_index_only_hand_at(0.50, 0.25), t=0.05)
    assert act_up.scroll_hi_res > 0

    # Lower zone inside active box (y=0.75, still well inside frame) -> scrolls DOWN (negative)
    act_down = eng.process(_index_only_hand_at(0.50, 0.75), t=0.10)
    assert act_down.scroll_hi_res < 0

    # Left zone inside active box (x=0.25) -> scrolls LEFT (negative horizontal)
    act_left = eng.process(_index_only_hand_at(0.25, 0.50), t=0.15)
    assert act_left.hscroll_hi_res < 0

    # Right zone inside active box (x=0.75) -> scrolls RIGHT (positive horizontal)
    act_right = eng.process(_index_only_hand_at(0.75, 0.50), t=0.20)
    assert act_right.hscroll_hi_res > 0


def test_fist_hold_toggles_pause() -> None:
    eng = _make_engine(start_paused=False)
    lm = _base_hand()
    # Curl all four fingers
    lm[INDEX_TIP] = (0.45, 0.62, 0.0)
    lm[MIDDLE_TIP] = (0.50, 0.62, 0.0)
    lm[RING_TIP] = (0.55, 0.62, 0.0)
    lm[PINKY_TIP] = (0.60, 0.62, 0.0)

    act1 = eng.process(lm, t=0.0)
    assert act1.paused is False
    assert act1.gesture_name == "CLUTCH"

    # Hold >= 0.8s -> toggles to PAUSED
    act2 = eng.process(lm, t=0.85)
    assert act2.paused is True
    assert act2.gesture_name == "PAUSED"
