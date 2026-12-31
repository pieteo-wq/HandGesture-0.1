"""Floating borderless preview window positioned at the bottom-left."""

from __future__ import annotations

import tkinter as tk
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageTk

from handgestures.config import ActiveBoxConfig, PreviewConfig
from handgestures.gestures import GestureAction

WINDOW_TITLE = "HandGestures"


class PreviewWindow:
    """Renders a compact, borderless webcam preview in the bottom-left corner."""

    def __init__(
        self,
        active_box: ActiveBoxConfig,
        preview_cfg: PreviewConfig | None = None,
    ) -> None:
        self._box = active_box
        self._cfg = preview_cfg or PreviewConfig()
        self._mp_draw = mp.solutions.drawing_utils
        self._mp_hands = mp.solutions.hands

        self._closed = False
        self._photo: ImageTk.PhotoImage | None = None

        self._root = tk.Tk()
        self._root.title(WINDOW_TITLE)
        if self._cfg.borderless:
            # EWMH "splash" type creates a borderless window that GNOME Wayland/Mutter maps reliably
            try:
                self._root.attributes("-type", "splash")
            except tk.TclError:
                self._root.overrideredirect(True)
        if self._cfg.topmost:
            self._root.attributes("-topmost", True)

        self._root.update_idletasks()
        screen_h = self._root.winfo_screenheight()
        x = self._cfg.margin_x
        y = max(0, screen_h - self._cfg.height - self._cfg.margin_y)
        self._root.geometry(f"{self._cfg.width}x{self._cfg.height}+{x}+{y}")
        self._root.deiconify()
        self._root.lift()

        self._label = tk.Label(self._root, borderwidth=0, highlightthickness=0, bg="#141414")
        self._label.pack(fill=tk.BOTH, expand=True)

        self._root.bind("<Escape>", lambda _e: self._request_close())
        self._root.bind("q", lambda _e: self._request_close())
        self._root.protocol("WM_DELETE_WINDOW", self._request_close)

    def _request_close(self) -> None:
        self._closed = True

    def render(
        self,
        frame_bgr: np.ndarray,
        raw_hand_landmarks: Any | None,
        action: GestureAction,
        fps: float,
    ) -> bool:
        """Draw overlay and update the floating window. Returns False if closed."""
        if self._closed:
            return False

        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]

        # Draw active box
        x1 = int(self._box.left * w)
        y1 = int(self._box.top * h)
        x2 = int(self._box.right * w)
        y2 = int(self._box.bottom * h)
        box_color = (0, 165, 255) if action.paused else (0, 220, 120)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2)

        # Draw hand skeleton
        if raw_hand_landmarks is not None:
            self._mp_draw.draw_landmarks(
                canvas,
                raw_hand_landmarks,
                self._mp_hands.HAND_CONNECTIONS,
            )

        # Draw compact HUD banner
        status_text = f"{'PAUSED' if action.paused else 'ACTIVE'} | {action.gesture_name} | {fps:.0f}fps"
        cv2.rectangle(canvas, (0, 0), (w, 34), (20, 20, 20), -1)
        cv2.putText(
            canvas,
            status_text,
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # Resize to compact floating window size and display via Tk
        resized = cv2.resize(
            canvas,
            (self._cfg.width, self._cfg.height),
            interpolation=cv2.INTER_AREA,
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        self._photo = ImageTk.PhotoImage(image=img)
        self._label.configure(image=self._photo)

        try:
            self._root.update_idletasks()
            self._root.update()
        except tk.TclError:
            self._closed = True
            return False

        return not self._closed

    def close(self) -> None:
        """Destroy the preview window."""
        if not self._closed:
            self._closed = True
        try:
            self._root.destroy()
        except tk.TclError:
            pass
