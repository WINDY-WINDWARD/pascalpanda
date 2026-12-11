"""System tray icon.

pystray owns its own Win32 message loop in a thread, so it never touches Tk
directly. Every menu action posts a message to the panel queue, which the Tk
thread drains.
"""

from __future__ import annotations

import threading

import pystray
from PIL import Image, ImageDraw

from .control import startup_enabled
from .draw import LOGO_FILE


def logo_image(size: int = 64) -> Image.Image:
    try:
        image = Image.open(LOGO_FILE).convert("RGBA")
        return image.resize((size, size), Image.LANCZOS)
    except Exception:
        return lamp_image(size)


def lamp_image(size: int = 64, colour: str = "#E8A33D") -> Image.Image:
    image = Image.new("RGBA", (size * 4, size * 4), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    pad = int(size * 4 * 0.22)
    draw.ellipse([pad, pad, size * 4 - pad, size * 4 - pad], fill=colour)
    return image.resize((size, size), Image.LANCZOS)


class Tray:
    def __init__(self, panel):
        self.panel = panel
        self.icon = None
        self._notified = False

    def start(self) -> None:
        menu = pystray.Menu(
            pystray.MenuItem("Open panel", self._show, default=True),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Models", self._models_menu()),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Unload model", self._unload),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                "Start with Windows",
                self._startup,
                checked=lambda _item: startup_enabled(),
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit", self._quit),
        )
        self.icon = pystray.Icon("llama-panel", logo_image(64), "llama panel", menu)
        threading.Thread(target=self.icon.run, daemon=True).start()

    def _models_menu(self):
        def builder():
            state = self.panel.state or {}
            current = state.get("model")
            items = []
            for profile in state.get("profiles") or []:
                model_id = profile.get("id")
                title = profile.get("name", model_id)
                checked = model_id == current
                items.append(
                    pystray.MenuItem(
                        title,
                        self._loader(model_id),
                        checked=lambda _item, c=checked: c,
                        radio=True,
                    )
                )
            if not items:
                items.append(pystray.MenuItem("proxy not running", None, enabled=False))
            return items

        return pystray.Menu(builder)

    def _loader(self, model_id: str):
        def handler(_icon, _item):
            self.panel.queue.put(("tray_load", model_id))

        return handler

    def _show(self, _icon=None, _item=None) -> None:
        self.panel.queue.put(("tray_show",))

    def _unload(self, _icon=None, _item=None) -> None:
        self.panel.queue.put(("tray_unload",))

    def _startup(self, _icon=None, _item=None) -> None:
        self.panel.queue.put(("tray_startup",))

    def _quit(self, _icon=None, _item=None) -> None:
        self.panel.queue.put(("tray_quit",))

    def notify_hidden_once(self) -> None:
        if self._notified or self.icon is None:
            return
        self._notified = True
        try:
            self.icon.notify(" llama panel is still running. Open it from this tray icon. ", "llama panel")
        except Exception:
            pass

    def stop(self) -> None:
        if self.icon is not None:
            try:
                self.icon.stop()
            except Exception:
                pass
            self.icon = None
