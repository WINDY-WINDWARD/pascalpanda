"""Colour tokens, DPI scale and font resolution for the panel.

The palette is warm graphite with a single sodium-lamp amber for live state.
Numbers use a monospace face so digits do not jitter as they change.
"""

from __future__ import annotations

import ctypes
import tkinter.font as tkfont

# Surfaces
SURFACE = "#17181A"
RECESSED = "#1F2124"
RECESSED_HI = "#242721"
RULE = "#2C2F33"
RULE_SOFT = "#232629"

# Text
TEXT = "#E8E6E1"
MUTED = "#8B8F96"
DIM = "#5F646B"

# State
LIVE = "#E8A33D"
LIVE_SOFT = "#7A5722"
FAULT = "#D9584B"
OK = "#6E8F6A"

# Radii
R_OUTER = 16
R_ROW = 12
R_CHIP = 8
R_BUTTON = 8

ROW_HEIGHT = 62
PAD = 18


def enable_dpi_awareness() -> None:
    """Call before Tk is created, or text renders blurry on scaled displays."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def scale_factor(root) -> float:
    try:
        return max(1.0, root.winfo_fpixels("1i") / 96.0)
    except Exception:
        return 1.0


class Type:
    """Resolved fonts. Built once the root window exists."""

    def __init__(self, root, scale: float):
        self.scale = scale
        families = set(tkfont.families(root))

        def pick(*names: str) -> str:
            for name in names:
                if name in families:
                    return name
            return "TkDefaultFont"

        ui = pick("Segoe UI Variable Display", "Segoe UI", "Helvetica")
        mono = pick("Cascadia Mono", "Consolas", "Courier New")

        def s(px: float) -> int:
            return max(8, int(round(px * scale)))

        self.ui = ui
        self.mono = mono
        self.title = (ui, s(15), "bold")
        self.label = (ui, s(9))
        self.row_title = (ui, s(11), "bold")
        self.row_meta = (ui, s(9))
        self.button = (ui, s(9), "bold")
        self.readout = (mono, s(20), "bold")
        self.readout_label = (ui, s(8))
        self.small_mono = (mono, s(9))
        self.log = (mono, s(9))
