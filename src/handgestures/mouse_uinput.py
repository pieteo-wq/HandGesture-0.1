"""Virtual pointer device using Linux uinput (Wayland-compatible)."""

from __future__ import annotations

from evdev import AbsInfo, UInput, ecodes as e

from handgestures.gestures import GestureAction

ABS_MAX = 65535


class UInputMouse:
    """Emulates an absolute pointer with left/right buttons and scroll wheel."""

    def __init__(self, name: str = "HandGestures Virtual Mouse") -> None:
        capabilities = {
            e.EV_ABS: [
                (e.ABS_X, AbsInfo(value=0, min=0, max=ABS_MAX, fuzz=0, flat=0, resolution=0)),
                (e.ABS_Y, AbsInfo(value=0, min=0, max=ABS_MAX, fuzz=0, flat=0, resolution=0)),
            ],
            e.EV_KEY: [e.BTN_LEFT, e.BTN_RIGHT],
            e.EV_REL: [
                e.REL_WHEEL,
                e.REL_WHEEL_HI_RES,
                e.REL_HWHEEL,
                e.REL_HWHEEL_HI_RES,
            ],
        }
        try:
            self._ui = UInput(capabilities, name=name)
        except PermissionError as exc:
            raise PermissionError(
                "Permission denied opening /dev/uinput. Run 'handgestures setup-udev' for instructions."
            ) from exc
        self._left_down = False

    def apply(self, action: GestureAction) -> None:
        """Emit uinput events corresponding to a GestureAction."""
        dirty = False

        if action.cursor_xy is not None:
            x_val = int(round(min(max(action.cursor_xy[0], 0.0), 1.0) * ABS_MAX))
            y_val = int(round(min(max(action.cursor_xy[1], 0.0), 1.0) * ABS_MAX))
            self._ui.write(e.EV_ABS, e.ABS_X, x_val)
            self._ui.write(e.EV_ABS, e.ABS_Y, y_val)
            dirty = True

        if action.left_pressed != self._left_down:
            self._ui.write(e.EV_KEY, e.BTN_LEFT, 1 if action.left_pressed else 0)
            self._left_down = action.left_pressed
            dirty = True

        if action.right_click:
            self._ui.write(e.EV_KEY, e.BTN_RIGHT, 1)
            self._ui.write(e.EV_KEY, e.BTN_RIGHT, 0)
            dirty = True

        if action.scroll_hi_res != 0:
            self._ui.write(e.EV_REL, e.REL_WHEEL_HI_RES, action.scroll_hi_res)
            dirty = True

        if action.scroll_delta != 0:
            self._ui.write(e.EV_REL, e.REL_WHEEL, action.scroll_delta)
            dirty = True

        if action.hscroll_hi_res != 0:
            self._ui.write(e.EV_REL, e.REL_HWHEEL_HI_RES, action.hscroll_hi_res)
            dirty = True

        if action.hscroll_delta != 0:
            self._ui.write(e.EV_REL, e.REL_HWHEEL, action.hscroll_delta)
            dirty = True

        if dirty:
            self._ui.syn()

    def release_buttons(self) -> None:
        """Ensure any held mouse button is released."""
        if self._left_down:
            self._ui.write(e.EV_KEY, e.BTN_LEFT, 0)
            self._ui.syn()
            self._left_down = False

    def close(self) -> None:
        """Release held buttons and close the uinput device."""
        try:
            self.release_buttons()
        finally:
            self._ui.close()

    def __enter__(self) -> UInputMouse:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
