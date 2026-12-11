"""Entry point: start the tray first, then the window."""

from __future__ import annotations

import sys
import traceback

from .app import Panel


def main() -> int:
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
