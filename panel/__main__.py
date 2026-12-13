"""Entry point: start the tray first, then the window."""

from __future__ import annotations

import ctypes
import sys
import traceback

WINDOW_TITLE = "PascalPanda"


def focus_existing() -> bool:
    """Bring an already running panel forward. Returns True when one exists."""
    try:
        user32 = ctypes.windll.user32
        handle = user32.FindWindowW(None, WINDOW_TITLE)
        if not handle:
            return False
        user32.ShowWindow(handle, 9)
        user32.SetForegroundWindow(handle)
        return True
    except Exception:
        return False


def main() -> int:
    if focus_existing():
        return 0

    from .app import Panel

    try:
        panel = Panel()
    except Exception:
        traceback.print_exc()
        return 1

    try:
        from .tray import Tray

        panel.tray = Tray(panel)
        panel.tray.start()
    except Exception:
        # The window still works without a tray icon.
        traceback.print_exc()

    try:
        panel.run()
    finally:
        if panel.tray is not None:
            panel.tray.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
