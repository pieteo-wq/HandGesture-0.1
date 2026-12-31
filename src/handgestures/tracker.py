"""Webcam capture and MediaPipe hand landmark tracking."""

from __future__ import annotations

import glob
from dataclasses import dataclass
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from handgestures.config import CameraConfig

Landmark = tuple[float, float, float]


@dataclass(slots=True)
class FrameResult:
    """Result of processing a single webcam frame."""

    frame_bgr: np.ndarray
    landmarks: list[Landmark] | None
    raw_hand_landmarks: Any | None = None


class HandTracker:
    """Manages webcam capture and MediaPipe Hands inference."""

    def __init__(self, config: CameraConfig) -> None:
        self._cfg = config
        self._cap: cv2.VideoCapture | None = None
        self._hands: Any | None = None

    @property
    def is_open(self) -> bool:
        """Return True if the webcam is currently open."""
        return self._cap is not None and self._cap.isOpened()

    def open(self) -> None:
        """Open the webcam and initialize MediaPipe Hands."""
        if self.is_open:
            return

        source: int | str = self._cfg.index
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            cap.release()
            devices = sorted(glob.glob("/dev/video*"))
            hint = f"Available video devices: {', '.join(devices)}" if devices else "No /dev/video* devices found"
            raise RuntimeError(
                f"Unable to open camera source {source!r}. {hint}. "
                "Try '--camera N' or '--camera http://<phone-ip>:8080/video'."
            )

        if isinstance(source, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._cfg.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._cfg.height)
            cap.set(cv2.CAP_PROP_FPS, self._cfg.fps)

        self._cap = cap
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=0,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )

    def close(self) -> None:
        """Release the webcam and MediaPipe resources."""
        if self._hands is not None:
            self._hands.close()
            self._hands = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def read(self) -> FrameResult | None:
        """Capture one frame and extract primary hand landmarks."""
        if not self.is_open or self._hands is None or self._cap is None:
            return None

        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None

        if self._cfg.flip_horizontal:
            frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._hands.process(rgb)

        landmarks: list[Landmark] | None = None
        raw_hand: Any | None = None
        if results.multi_hand_landmarks:
            raw_hand = results.multi_hand_landmarks[0]
            landmarks = [(lm.x, lm.y, lm.z) for lm in raw_hand.landmark]

        return FrameResult(
            frame_bgr=frame,
            landmarks=landmarks,
            raw_hand_landmarks=raw_hand,
        )

    def __enter__(self) -> HandTracker:
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
