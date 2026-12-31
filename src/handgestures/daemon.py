"""Background daemon loop and UNIX socket IPC for HandGestures."""

from __future__ import annotations

import json
import os
import signal
import socket
import threading
import time
from pathlib import Path
from typing import Any

from handgestures.config import AppConfig
from handgestures.gestures import GestureAction, GestureEngine
from handgestures.mouse_uinput import UInputMouse
from handgestures.preview import PreviewWindow
from handgestures.tracker import HandTracker


def default_socket_path() -> Path:
    """Return the UNIX control socket path."""
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR")
    if runtime_dir:
        return Path(runtime_dir) / "handgestures.sock"
    return Path(f"/tmp/handgestures-{os.getuid()}.sock")


class GestureDaemon:
    """Runs webcam tracking, gesture recognition, uinput output, and IPC."""

    def __init__(
        self,
        config: AppConfig,
        preview: bool = False,
        socket_path: Path | None = None,
    ) -> None:
        self._cfg = config
        self._preview_enabled = preview
        self._socket_path = socket_path or default_socket_path()

        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._camera_paused = config.start_paused
        self._last_gesture = "PAUSED" if config.start_paused else "IDLE"

        self._engine = GestureEngine(
            gesture_cfg=config.gestures,
            active_box=config.active_box,
            one_euro_cfg=config.one_euro,
            start_paused=config.start_paused,
        )

    def _handle_command(self, cmd: str) -> dict[str, Any]:
        cmd = cmd.strip().lower()
        with self._lock:
            if cmd == "pause":
                self._camera_paused = True
                self._engine.set_paused(True)
                self._last_gesture = "PAUSED"
            elif cmd == "resume":
                self._camera_paused = False
                self._engine.set_paused(False)
                self._last_gesture = "ACTIVE"
            elif cmd == "toggle":
                self._camera_paused = not self._camera_paused
                self._engine.set_paused(self._camera_paused)
                self._last_gesture = "PAUSED" if self._camera_paused else "ACTIVE"
            elif cmd == "stop":
                self._stop_event.set()
            elif cmd == "status":
                pass
            else:
                return {"ok": False, "error": f"Unknown command: {cmd}"}

            return {
                "ok": True,
                "camera_paused": self._camera_paused,
                "gesture_paused": self._engine.paused,
                "last_gesture": self._last_gesture,
                "preview": self._preview_enabled,
            }

    def _ipc_server(self) -> None:
        if self._socket_path.exists():
            self._socket_path.unlink()

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
            srv.bind(str(self._socket_path))
            srv.listen(4)
            srv.settimeout(0.25)
            while not self._stop_event.is_set():
                try:
                    conn, _ = srv.accept()
                except TimeoutError:
                    continue
                with conn:
                    data = conn.recv(256).decode("utf-8", errors="replace")
                    resp = self._handle_command(data)
                    conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))

        if self._socket_path.exists():
            self._socket_path.unlink()

    def run(self) -> None:
        """Run the daemon until stopped via signal, IPC, or preview exit."""
        def _on_signal(_signum: int, _frame: object) -> None:
            self._stop_event.set()

        signal.signal(signal.SIGINT, _on_signal)
        signal.signal(signal.SIGTERM, _on_signal)

        ipc_thread = threading.Thread(target=self._ipc_server, daemon=True)
        ipc_thread.start()

        tracker = HandTracker(self._cfg.camera)
        preview = (
            PreviewWindow(self._cfg.active_box, self._cfg.preview)
            if self._preview_enabled
            else None
        )
        prev_t = time.monotonic()
        fps = 0.0

        try:
            with UInputMouse() as mouse:
                while not self._stop_event.is_set():
                    with self._lock:
                        cam_paused = self._camera_paused

                    if cam_paused:
                        if tracker.is_open:
                            mouse.release_buttons()
                            tracker.close()
                        time.sleep(0.1)
                        continue

                    if not tracker.is_open:
                        tracker.open()

                    frame_res = tracker.read()
                    now = time.monotonic()
                    dt = max(now - prev_t, 1e-4)
                    fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)
                    prev_t = now

                    if frame_res is None:
                        time.sleep(0.02)
                        continue

                    with self._lock:
                        action: GestureAction = self._engine.process(frame_res.landmarks, now)
                        self._last_gesture = action.gesture_name

                    mouse.apply(action)

                    if preview is not None:
                        keep_open = preview.render(
                            frame_res.frame_bgr,
                            frame_res.raw_hand_landmarks,
                            action,
                            fps,
                        )
                        if not keep_open:
                            self._stop_event.set()
        finally:
            self._stop_event.set()
            tracker.close()
            if preview is not None:
                preview.close()
            ipc_thread.join(timeout=1.0)


def send_ipc_command(cmd: str, socket_path: Path | None = None) -> dict[str, Any]:
    """Send a control command to the running daemon over its UNIX socket."""
    target = socket_path or default_socket_path()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as cli:
        cli.settimeout(2.0)
        cli.connect(str(target))
        cli.sendall(cmd.encode("utf-8"))
        data = cli.recv(1024).decode("utf-8", errors="replace")
    return json.loads(data)
