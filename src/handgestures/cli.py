"""CLI entry point for HandGestures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from handgestures.config import load_config
from handgestures.daemon import GestureDaemon, default_socket_path, send_ipc_command

UDEV_INSTRUCTIONS = """\
Per permettere al servizio utente di creare un mouse virtuale via /dev/uinput senza root:

1. Crea la regola udev:
   echo 'KERNEL=="uinput", GROUP="input", MODE="0660", OPTIONS+="static_node=uinput"' | sudo tee /etc/udev/rules.d/99-uinput.rules

2. Aggiungi il tuo utente al gruppo 'input' (se non lo sei già):
   sudo usermod -aG input "$USER"

3. Ricarica le regole udev (poi fai logout/login se hai appena aggiunto il gruppo):
   sudo udevadm control --reload-rules && sudo udevadm trigger /dev/uinput
"""


def _parse_camera_source(value: str) -> int | str:
    """Parse --camera as an integer index if numeric, otherwise as a URL/path."""
    return int(value) if value.isdigit() else value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="handgestures",
        description="Control the mouse via webcam hand gestures on Linux Wayland.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run the gesture mouse service.")
    preview_grp = run_p.add_mutually_exclusive_group()
    preview_grp.add_argument(
        "--preview",
        dest="preview",
        action="store_true",
        default=None,
        help="Show floating borderless preview window (default).",
    )
    preview_grp.add_argument(
        "--no-preview",
        dest="preview",
        action="store_false",
        help="Run headless without preview window.",
    )
    run_p.add_argument(
        "--camera",
        type=_parse_camera_source,
        default=None,
        help="Camera index (e.g. 0) or stream URL (e.g. http://192.168.1.50:8080/video).",
    )
    run_p.add_argument("--config", type=Path, default=None, help="Path to TOML config file.")
    run_p.add_argument("--start-paused", action="store_true", help="Start with camera paused.")

    sub.add_parser("list-cameras", help="List available /dev/video* devices.")

    for name, help_text in (
        ("toggle", "Toggle pause/resume on the running service."),
        ("pause", "Pause tracking and release the webcam."),
        ("resume", "Resume tracking and reopen the webcam."),
        ("status", "Print the status of the running service."),
        ("stop", "Stop the running service."),
    ):
        sub.add_parser(name, help=help_text)

    sub.add_parser("setup-udev", help="Print instructions to configure /dev/uinput permissions.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI main entry point."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "setup-udev":
        print(UDEV_INSTRUCTIONS)
        return 0

    if args.command == "list-cameras":
        import glob
        devices = sorted(glob.glob("/dev/video*"))
        if not devices:
            print("Nessun dispositivo /dev/video* trovato.")
            return 1
        for dev in devices:
            print(dev)
        return 0

    if args.command == "run":
        cfg = load_config(args.config)
        if args.camera is not None:
            cfg.camera.index = args.camera
        if args.start_paused:
            cfg.start_paused = True
        show_preview = cfg.preview.enabled if args.preview is None else args.preview
        daemon = GestureDaemon(cfg, preview=show_preview)
        daemon.run()
        return 0

    try:
        resp = send_ipc_command(args.command)
    except (FileNotFoundError, ConnectionRefusedError, OSError) as exc:
        print(
            f"HandGestures service not running ({default_socket_path()}): {exc}",
            file=sys.stderr,
        )
        return 1

    print(json.dumps(resp, indent=2))
    return 0 if resp.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
