"""Model panel: a Tkinter rack for the local llama.cpp proxy.

Close hides the window to the tray. Quit unloads the model and stops the proxy.
"""

from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
from collections import deque
from tkinter import messagebox

from . import theme
from .control import (
    ProxyClient,
    find_llama_pids,
    runtime_info,
    set_startup,
    startup_enabled,
)
from .draw import Assets

POLL_MS = 2000
REVEAL_MS = 120


class Panel:
    def __init__(self, client: ProxyClient | None = None):
        theme.enable_dpi_awareness()
        self.root = tk.Tk()
        self.root.title("PascalPanda")
        self.root.configure(bg=theme.SURFACE)
        self.scale = theme.scale_factor(self.root)
        self.type = theme.Type(self.root, self.scale)
        self.assets = Assets(self.root)
        self.client = client or ProxyClient()

        self.state: dict = {}
        self.rinfo: dict = {}
        self.proxy_error: str | None = None
        self.busy_action: str | None = None
        self.status_note: str | None = None
        self.status_note_until: float = 0.0
        self.decode_history: deque[float] = deque(maxlen=180)
        self.queue: queue.Queue = queue.Queue()
        self.hits: list[tuple[float, float, float, float, str, str | None]] = []
        self._row_width = 0
        self._last_render = 0.0
        self._dirty = True
        self._log_cache = ""
        self.logo_image = None
        self.tray = None

        self._build_window()
        self._build_widgets()
        self._apply_icon()
        self.root.after(120, self._drain)
        self.root.after(200, self._kick_poll)
        self.root.protocol("WM_DELETE_WINDOW", self.hide_to_tray)
        self._poll_now()

    # -- window ----------------------------------------------------------

    def _build_window(self) -> None:
        width = int(880 * self.scale)
        height = int(760 * self.scale)
        self.root.geometry(f"{width}x{height}")
        self.root.minsize(int(560 * self.scale), int(560 * self.scale))

    def _apply_icon(self) -> None:
        try:
            self.logo_image = self.assets.logo(max(32, int(64 * self.scale)))
            self.root.iconphoto(True, self.logo_image)
        except Exception:
            self.logo_image = None

    def _build_widgets(self) -> None:
        self.head = tk.Canvas(
            self.root, bg=theme.SURFACE, highlightthickness=0, bd=0, height=int(216 * self.scale)
        )
        self.head.pack(side="top", fill="x")

        self.body_wrap = tk.Frame(self.root, bg=theme.SURFACE)
        self.body_wrap.pack(side="top", fill="both", expand=True)
        self.body = tk.Canvas(
            self.body_wrap, bg=theme.SURFACE, highlightthickness=0, bd=0, yscrollincrement=30
        )
        self.body.configure(yscrollcommand=self._on_scroll)
        self.body.pack(side="left", fill="both", expand=True)

        self.scroll_ind = tk.Canvas(
            self.body_wrap, width=int(6 * self.scale), bg=theme.SURFACE, highlightthickness=0, bd=0
        )
        self.scroll_ind.place(relx=1.0, y=0, anchor="ne", relheight=1.0)

        self.log_label = tk.Label(
            self.root,
            text="log",
            bg=theme.SURFACE,
            fg=theme.DIM,
            font=self.type.label,
            anchor="w",
            padx=int(theme.PAD * self.scale),
            pady=int(4 * self.scale),
        )
        self.log_label.pack(side="top", fill="x")
        self.log = tk.Text(
            self.root,
            height=7,
            bg=theme.RECESSED,
            fg=theme.MUTED,
            insertbackground=theme.TEXT,
            relief="flat",
            bd=0,
            font=self.type.log,
            wrap="none",
            padx=int(10 * self.scale),
            pady=int(8 * self.scale),
            state="disabled",
        )
        self.log.pack(side="bottom", fill="x", padx=int(theme.PAD * self.scale), pady=(0, int(12 * self.scale)))

        for widget in (self.head, self.body):
            widget.bind("<Button-1>", self._on_click)
            widget.bind("<Motion>", self._on_motion)
            widget.bind("<Configure>", self._on_resize)
        self.body.bind("<MouseWheel>", self._on_wheel)
        self.root.bind("<MouseWheel>", self._on_wheel)
        self.root.bind("<Key-r>", lambda _event: self._kick_poll())
        self.root.bind("<Key-u>", lambda _event: self._unload())
        self.root.bind("<Key-q>", lambda _event: self.quit())

    # -- data ------------------------------------------------------------

    def _kick_poll(self) -> None:
        threading.Thread(target=self._poll_worker, daemon=True).start()

    def _poll_worker(self) -> None:
        if not self.client.healthy():
            started = self.client.start()
            if not started.ok:
                self.queue.put(("error", started.error or "proxy did not start"))
                return
        result = self.client.state()
        info = runtime_info(result.data if result.ok else None)
        self.queue.put(("state", result, info))
        if result.ok:
            self.queue.put(("log", self.client.log(160)))

    def _poll_now(self) -> None:
        self._kick_poll()
        self.root.after(POLL_MS, self._poll_now)

    def _drain(self) -> None:
        try:
            while True:
                kind, *payload = self.queue.get_nowait()
                if kind == "state":
                    result, info = payload
                    if result.ok:
                        self.state = result.data or {}
                        self.rinfo = info
                        self.proxy_error = None
                    else:
                        self.proxy_error = result.error
                    self._update_history()
                elif kind == "error":
                    self.proxy_error = payload[0]
                    self._dirty = True
                elif kind == "ask_load":
                    self._ask_load(payload[0])
                elif kind == "ask_unload":
                    self._dirty = True
                    self._ask_unload(payload[0])
                elif kind == "tray_load":
                    threading.Thread(target=self._run_row_action, args=("load", payload[0]), daemon=True).start()
                elif kind == "tray_unload":
                    self._unload()
                elif kind == "tray_show":
                    self.show_window()
                elif kind == "tray_quit":
                    self.quit()
                elif kind == "tray_startup":
                    self._toggle_startup()
                elif kind == "log":
                    self._set_log(payload[0])
                elif kind == "action":
                    self.busy_action = None
                    ok, message = payload
                    if not ok and message:
                        self._note(message)
                    self._dirty = True
                if kind == "state":
                    self._dirty = True
        except queue.Empty:
            pass
        if self._dirty:
            self._render()
            self._dirty = False
        self.root.after(REVEAL_MS, self._drain)

    def _update_history(self) -> None:
        metrics = self.state.get("metrics") or {}
        value = metrics.get("decodeTps") or 0
        if self.state.get("state") == "ready" and value > 0:
            self.decode_history.append(float(value))

    def _note(self, message: str) -> None:
        self.status_note = message
        self.status_note_until = time.monotonic() + 6
        self._dirty = True

    def _set_log(self, text: str) -> None:
        if not text:
            text = (
                "No model loaded.\nPick one above and press Load. "
                "The first load reads the weights from disk, so give it a minute."
            )
        if text == self._log_cache:
            return
        self._log_cache = text
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.insert("1.0", text)
        self.log.see("end")
        self.log.configure(state="disabled")

    def _ask_unload(self, in_flight: int) -> None:
        answer = messagebox.askyesno(
            "Unload model",
            f"{in_flight} request(s) are still running.\n\nUnload anyway? The reply will be lost.",
            parent=self.root,
        )
        if answer:
            threading.Thread(target=self._do_unload, kwargs={"force": True}, daemon=True).start()

    # -- rendering -------------------------------------------------------

    def _on_resize(self, event) -> None:
        width = event.width
        if abs(width - self._row_width) < 8 and event.widget is self.body:
            return
        if event.widget is self.body:
            self._row_width = width
            self.root.after(60, self._render)
        else:
            self._dirty = True

    def _render(self) -> None:
        now = time.monotonic()
        if now - self._last_render < 0.05:
            return
        self._last_render = now
        self._render_head()
        self._render_rows()

    def _render_head(self) -> None:
        canvas = self.head
        canvas.delete("all")
        self.head_hits: list[tuple[float, float, float, float, str, str | None]] = []
        width = max(canvas.winfo_width(), int(560 * self.scale))
        pad = int(theme.PAD * self.scale)
        s = self.scale

        # Title
        logo_size = int(23 * s)
        canvas.create_image(
            pad, int(26 * s), image=self.assets.logo(logo_size), anchor="w"
        )
        canvas.create_text(
            pad + logo_size + int(9 * s),
            int(26 * s),
            text="PascalPanda",
            anchor="w",
            fill=theme.TEXT,
            font=self.type.title,
        )

        # Runtime toggle: cuda | vulkan
        backends = self.state.get("backends") or []
        active_backend = self.state.get("backend")
        if backends:
            title_w = self._text_width(canvas, "PascalPanda", self.type.title)
            toggle_x = pad + logo_size + int(9 * s) + title_w + int(20 * s)
            button_h = int(22 * s)
            button_y = int(26 * s) - button_h // 2
            for name in backends:
                label = name.upper()
                button_w = max(
                    int(54 * s),
                    self._text_width(canvas, label, self.type.button) + int(20 * s),
                )
                self._button(
                    canvas,
                    toggle_x,
                    button_y,
                    button_w,
                    button_h,
                    label,
                    f"backend:{name}",
                    primary=(name == active_backend),
                )
                toggle_x += button_w + int(6 * s)
        state_name = self.state.get("state") or ("offline" if self.proxy_error else "idle")
        lamp_colour = {
            "ready": theme.LIVE,
            "loading": theme.LIVE,
            "stopping": theme.FAULT,
            "idle": theme.DIM,
        }.get(state_name, theme.DIM)
        if self.proxy_error:
            lamp_colour = theme.FAULT
        status_text = self._status_text(state_name)
        available = width - pad * 2 - int(150 * s)
        if self._text_width(canvas, status_text, self.type.label) > available:
            while status_text and self._text_width(canvas, status_text + "…", self.type.label) > available:
                status_text = status_text[:-1]
            status_text = status_text.rstrip() + "…"
        text_id = canvas.create_text(
            width - pad,
            int(26 * s),
            text=status_text,
            anchor="e",
            fill=theme.TEXT if self.proxy_error is None else theme.FAULT,
            font=self.type.label,
        )
        box = canvas.bbox(text_id)
        lamp_x = (box[0] - int(12 * s)) if box else (width - pad - int(20 * s))
        canvas.create_image(
            lamp_x, int(26 * s), image=self.assets.lamp(int(10 * s), lamp_colour), anchor="e"
        )

        # Readouts
        metrics = self.state.get("metrics") or {}
        readout_y = int(64 * s)
        columns = [
            ("decode", metrics.get("decodeTps"), metrics.get("decodeTpsLast"), "tok/s"),
            ("prefill", metrics.get("prefillTps"), metrics.get("prefillTpsLast"), "tok/s"),
            ("cache hit", metrics.get("cacheHitPct"), None, "%"),
        ]
        column_width = max(int(150 * s), int((width - pad * 2) / 3) - int(10 * s))
        for index, (label, value, fallback, unit) in enumerate(columns):
            x = pad + index * column_width
            canvas.create_text(x, readout_y, text=label, anchor="nw", fill=theme.DIM, font=self.type.readout_label)
            live = bool(value) or (label == "cache hit" and value is not None)
            shown = value if live else (fallback or None)
            text = format_number(shown)
            canvas.create_text(
                x,
                readout_y + int(16 * s),
                text=text,
                anchor="nw",
                fill=theme.TEXT if live else theme.DIM,
                font=self.type.readout,
            )
            if text:
                offset = self._text_width(canvas, text, self.type.readout)
                canvas.create_text(
                    x + offset + int(6 * s),
                    readout_y + int(30 * s),
                    text=unit,
                    anchor="nw",
                    fill=theme.MUTED,
                    font=self.type.readout_label,
                )

        if len(self.decode_history) >= 2:
            spark_w = max(int(60 * s), column_width - int(24 * s))
            photo = self.assets.sparkline(
                list(self.decode_history), spark_w, int(18 * s), theme.LIVE
            )
            self._spark_ref = photo
            canvas.create_image(pad, readout_y + int(40 * s), image=photo, anchor="nw")

        # Memory bars
        bar_top = int(128 * s)
        bar_width = max(int(120 * s), width - pad * 2 - int(300 * s))
        gpu = self.state.get("gpu") or {}
        self._bar(
            canvas,
            pad,
            bar_top,
            bar_width,
            "VRAM",
            gpu.get("usedMiB"),
            gpu.get("totalMiB"),
            f"{gpu.get('utilPct', 0):.0f}% util   {gpu.get('tempC', 0):.0f} C" if gpu else "",
        )
        total = self.rinfo.get("systemTotalGiB")
        available = self.rinfo.get("systemAvailableGiB")
        used = (total - available) if (total and available) else None
        child = self.rinfo.get("childRssGiB")
        self._bar(
            canvas,
            pad,
            bar_top + int(26 * s),
            bar_width,
            "RAM",
            used * 1024 if used else None,
            total * 1024 if total else None,
            f"model {child:.1f} GiB" if child else "",
        )

        # Toolbar
        toolbar_y = int(184 * s)
        x = pad
        proxy_running = self.proxy_error is None and bool(self.state)
        x = self._button(
            canvas,
            x,
            toolbar_y,
            int(112 * s),
            int(24 * s),
            "Stop proxy" if proxy_running else "Start proxy",
            "proxy",
            primary=not proxy_running,
        )
        x = self._button(
            canvas,
            x + int(8 * s),
            toolbar_y,
            int(116 * s),
            int(20 * s) + int(4 * s),
            "Unload model",
            "unload",
            enabled=bool(self.state.get("model")),
        )
        x = self._button(
            canvas,
            x + int(8 * s),
            toolbar_y,
            int(84 * s),
            int(20 * s) + int(4 * s),
            "Copy key",
            "key",
        )
        x = self._button(
            canvas,
            x + int(8 * s),
            toolbar_y,
            int(72 * s),
            int(20 * s) + int(4 * s),
            "Refresh",
            "refresh",
        )

        note = None
        if self.status_note and time.monotonic() < self.status_note_until:
            note = (self.status_note, theme.LIVE)
        elif self.state.get("activeRequests"):
            count = self.state["activeRequests"]
            note = (f"{count} request running", theme.MUTED)
        if note:
            canvas.create_text(
                width - pad,
                toolbar_y + int(12 * s),
                text=note[0],
                anchor="e",
                fill=note[1],
                font=self.type.row_meta,
            )

        canvas.configure(scrollregion=(0, 0, width, int(216 * s)))

    def _status_text(self, state_name: str) -> str:
        if self.proxy_error:
            return self.proxy_error
        model = self.state.get("modelName")
        if not model:
            return "no model loaded"
        short = model.split("(")[0].strip()
        if state_name == "loading":
            return f"loading {short}"
        if state_name == "ready":
            used = self.state.get("metrics") or {}
            context = used.get("maxSequence") or 0
            if context > 0:
                return f"{short} · {context:,} ctx".replace(",", " ")
            return short
        return f"{short} · {state_name}"

    def _bar(self, canvas, x, y, width, label, used, total, right_text) -> None:
        s = self.scale
        canvas.create_text(x, y + int(5 * s), text=label, anchor="w", fill=theme.DIM, font=self.type.readout_label)
        track_x = x + int(46 * s)
        track_w = max(int(80 * s), width - int(46 * s))
        canvas.create_image(
            track_x,
            y,
            image=self.assets.rounded(track_w, int(10 * s), 5, fill=theme.RECESSED),
            anchor="nw",
        )
        ratio = 0.0
        if used and total:
            ratio = max(0.0, min(1.0, used / total))
        if ratio > 0:
            canvas.create_image(
                track_x,
                y,
                image=self.assets.rounded(
                    max(int(10 * s), track_w * ratio), int(10 * s), 5, fill=theme.LIVE
                ),
                anchor="nw",
            )
        text = ""
        if used and total:
            text = f"{used / 1024:.1f} / {total / 1024:.1f} GiB"
        canvas.create_text(
            track_x + track_w + int(10 * s),
            y + int(5 * s),
            text=text,
            anchor="w",
            fill=theme.MUTED,
            font=self.type.small_mono,
        )
        if right_text:
            canvas.create_text(
                track_x + track_w + int(150 * s),
                y + int(5 * s),
                text=right_text,
                anchor="w",
                fill=theme.DIM,
                font=self.type.row_meta,
            )

    def _render_rows(self) -> None:
        canvas = self.body
        canvas.delete("all")
        self.hits = []
        width = max(canvas.winfo_width(), int(500 * self.scale))
        s = self.scale
        pad = int(theme.PAD * s)
        row_w = width - pad * 2
        row_h = int(theme.ROW_HEIGHT * s)
        profiles = self.state.get("profiles") or []
        y = int(6 * s)

        if not profiles:
            canvas.create_text(
                pad,
                y + int(20 * s),
                text="The proxy is not running. Start it with the button above.",
                anchor="nw",
                fill=theme.MUTED,
                font=self.type.row_meta,
            )
            canvas.configure(scrollregion=(0, 0, width, y + int(60 * s)))
            return

        current = self.state.get("model")
        state_name = self.state.get("state")

        for profile in profiles:
            active = profile.get("id") == current
            fill = theme.RECESSED_HI if active else theme.RECESSED
            canvas.create_image(
                pad, y, image=self.assets.rounded(row_w, row_h, theme.R_ROW, fill=fill), anchor="nw"
            )
            if active:
                canvas.create_image(
                    pad,
                    y,
                    image=self.assets.rounded(
                        row_w, row_h, theme.R_ROW, outline=theme.LIVE_SOFT, width=1
                    ),
                    anchor="nw",
                )

            lamp = theme.LIVE if active else (theme.FAULT if not profile.get("present") else theme.DIM)
            canvas.create_image(
                pad + int(16 * s),
                y + row_h // 2,
                image=self.assets.lamp(int(11 * s), lamp, glow=0.65 if active else 0.0),
            )
            canvas.create_text(
                pad + int(30 * s),
                y + int(14 * s),
                text=profile.get("name", profile.get("id")),
                anchor="nw",
                fill=theme.TEXT if active else theme.TEXT,
                font=self.type.row_title,
            )
            meta_bits = []
            if profile.get("context"):
                meta_bits.append(f"{profile['context'] // 1000}k ctx")
            if profile.get("vramMiB"):
                meta_bits.append(f"~{profile['vramMiB'] / 1024:.1f} GiB")
            if not profile.get("present"):
                meta_bits.append("file missing")
            meta_bits.append(profile.get("id", ""))
            canvas.create_text(
                pad + int(30 * s),
                y + int(34 * s),
                text="   ".join(meta_bits),
                anchor="nw",
                fill=theme.DIM if profile.get("present") else theme.FAULT,
                font=self.type.row_meta,
            )

            if active and state_name == "ready":
                label = "Unload"
                action = "unload"
            elif state_name == "loading":
                label = "Loading…" if profile.get("id") == self.state.get("loadingModel") else "Wait"
                action = None
            else:
                label = "Load"
                action = "load"
            button_w = int(84 * s)
            button_x = pad + row_w - button_w - int(14 * s)
            self._draw_row_button(
                canvas, button_x, y + row_h // 2 - int(11 * s), button_w, int(22 * s), label, action,
                profile.get("id"), enabled=bool(action) and profile.get("present", False),
            )
            y += row_h + int(8 * s)

        canvas.configure(scrollregion=(0, 0, width, y + int(6 * s)))
        self._draw_scroll_indicator()

    def _draw_row_button(self, canvas, x, y, w, h, label, action, model_id, enabled=True) -> None:
        s = self.scale
        if not enabled:
            fill = theme.RULE_SOFT
            colour = theme.DIM
        elif action == "unload":
            fill = theme.RULE
            colour = theme.TEXT
        else:
            fill = theme.LIVE
            colour = "#1A1508"
        canvas.create_image(x, y, image=self.assets.rounded(w, h, theme.R_BUTTON, fill=fill), anchor="nw")
        canvas.create_text(
            x + w // 2,
            y + h // 2,
            text=label,
            fill=colour,
            font=self.type.button,
        )
        if enabled and action:
            self.hits.append((x, y, x + w, y + h, action, model_id))

    def _button(self, canvas, x, y, w, h, label, action, primary=False, enabled=True) -> float:
        s = self.scale
        if not enabled:
            fill, colour = theme.RULE_SOFT, theme.DIM
        elif primary:
            fill, colour = theme.LIVE, "#1A1508"
        else:
            fill, colour = theme.RULE, theme.TEXT
        canvas.create_image(x, y, image=self.assets.rounded(w, h, theme.R_BUTTON, fill=fill), anchor="nw")
        canvas.create_text(
            x + w // 2, y + h // 2, text=label, fill=colour, font=self.type.button
        )
        if enabled:
            self.head_hits.append((x, y, x + w, y + h, action, None))
        return x + w

    def _text_width(self, canvas, text, font) -> int:
        if not text:
            return 0
        import tkinter.font as tkfont

        return tkfont.Font(root=self.root, font=font).measure(text)

    # -- interaction -----------------------------------------------------

    def _hit_at(self, canvas, event_x, event_y):
        y = canvas.canvasy(event_y)
        source = self.hits if canvas is self.body else getattr(self, "head_hits", [])
        for x0, y0, x1, y1, action, model_id in source:
            if x0 <= event_x <= x1 and y0 <= y <= y1:
                return action, model_id
        return None, None

    def _on_motion(self, event) -> None:
        action, _ = self._hit_at(event.widget, event.x, event.y)
        event.widget.configure(cursor="hand2" if action else "")

    def _on_click(self, event) -> None:
        action, model_id = self._hit_at(event.widget, event.x, event.y)
        if not action:
            return
        if action in ("load", "unload"):
            threading.Thread(target=self._run_row_action, args=(action, model_id), daemon=True).start()
        elif action.startswith("backend:"):
            threading.Thread(target=self._run_row_action, args=(action, model_id), daemon=True).start()
        elif action == "proxy":
            self._toggle_proxy()
        elif action == "key":
            self._show_key()
        elif action == "refresh":
            self._kick_poll()
        elif action == "unload":
            self._unload()

    def _on_wheel(self, event) -> None:
        self.body.yview_scroll(-1 * int(event.delta / 60), "units")
        self._draw_scroll_indicator()

    def _on_scroll(self, first, last) -> None:
        self._draw_scroll_indicator()

    def _draw_scroll_indicator(self) -> None:
        canvas = self.scroll_ind
        canvas.delete("all")
        height = max(canvas.winfo_height(), 10)
        width = max(canvas.winfo_width(), 4)
        try:
            first, last = self.body.yview()
        except Exception:
            return
        if last - first >= 0.999:
            return
        s = self.scale
        canvas.create_rectangle(0, 0, width, height, fill=theme.SURFACE, outline="")
        top = int(first * height)
        bottom = max(top + int(24 * s), int(last * height))
        canvas.create_image(
            1,
            top,
            image=self.assets.rounded(max(3, width - 2), bottom - top, 3, fill=theme.DIM),
            anchor="nw",
        )

    def _run_row_action(self, action: str, model_id: str) -> None:
        if action.startswith("backend:"):
            name = action.split(":", 1)[1]
            result = self.client.set_backend(name)
            if not result.ok:
                self._note(result.error or "runtime switch failed")
            else:
                self.state["backend"] = name
                note = f"runtime {name}"
                if (result.data or {}).get("reloadRequired"):
                    note += ", reload the model to apply"
                self._note(note)
                self._kick_poll()
            self._dirty = True
            return
        if action == "load":
            result = self.client.load(model_id)
            if result.ok:
                self._note(f"{model_id} ready")
                self._kick_poll()
            elif result.code == "busy" and "still loading" in (result.error or ""):
                self._note(result.error or "another model is loading")
            elif result.code == "busy":
                self.queue.put(("ask_load", model_id))
            else:
                self._note(result.error or "load failed")
        else:
            self._do_unload(force=False)

    def _ask_load(self, model_id: str) -> None:
        answer = messagebox.askyesno(
            "Model is busy",
            "A request is still running.\n\nStop it and load the model? The reply will be lost.",
            parent=self.root,
        )
        if answer:
            threading.Thread(target=self._force_load, args=(model_id,), daemon=True).start()

    def _force_load(self, model_id: str) -> None:
        result = self.client.load(model_id, force=True)
        if not result.ok:
            self._note(result.error or "load failed")
        else:
            self._note(f"{model_id} ready")
        self._kick_poll()

    def _unload(self) -> None:
        threading.Thread(target=self._do_unload, kwargs={"force": False}, daemon=True).start()

    def _do_unload(self, force: bool) -> None:
        state = self.state
        if state.get("activeRequests") and not force:
            self.queue.put(("ask_unload", state.get("activeRequests")))
            return
        result = self.client.unload(force=force)
        if not result.ok:
            self._note(result.error or "unload failed")
        else:
            self._note("model unloaded")
            self._kick_poll()

    def _toggle_proxy(self) -> None:
        threading.Thread(target=self._toggle_proxy_worker, daemon=True).start()

    def _toggle_proxy_worker(self) -> None:
        if self.proxy_error is None and self.state:
            result = self.client.stop()
            if not result.ok:
                self.queue.put(("error", result.error or "stop failed"))
            orphans = find_llama_pids()
            self.queue.put(("action", True, "" if not orphans else "a model process is still running"))
        else:
            result = self.client.start()
            self.queue.put(("action", result.ok, result.error or ""))
        self._kick_poll()

    def _toggle_startup(self) -> None:
        result = set_startup(not startup_enabled())
        self._note("starts with Windows" if startup_enabled() else "Windows startup off")
        if not result.ok:
            self._note(result.error or "could not change startup")

    def _show_key(self) -> None:
        info = self.client.key()
        key = info.get("key") or "(no key configured)"
        window = tk.Toplevel(self.root)
        window.title("API key for other devices")
        window.configure(bg=theme.SURFACE)
        window.geometry(f"{int(560 * self.scale)}x{int(220 * self.scale)}")
        tk.Label(
            window,
            text="Use this URL and key on another device",
            bg=theme.SURFACE,
            fg=theme.TEXT,
            font=self.type.row_title,
            anchor="w",
        ).pack(fill="x", padx=16, pady=(16, 4))
        url = (self.state.get("lanUrl") or "").strip()
        for label, value in (("endpoint", url), ("key", key)):
            row = tk.Frame(window, bg=theme.SURFACE)
            row.pack(fill="x", padx=16, pady=4)
            tk.Label(row, text=label, width=9, anchor="w", bg=theme.SURFACE, fg=theme.DIM, font=self.type.label).pack(
                side="left"
            )
            entry = tk.Entry(
                row, bg=theme.RECESSED, fg=theme.TEXT, relief="flat", font=self.type.small_mono, insertbackground=theme.TEXT
            )
            entry.insert(0, value)
            entry.configure(state="readonly")
            entry.pack(side="left", fill="x", expand=True, ipady=4)
            tk.Button(
                row,
                text="Copy",
                command=lambda v=value: self._copy(v),
                bg=theme.RULE,
                fg=theme.TEXT,
                relief="flat",
                bd=0,
                font=self.type.button,
                activebackground=theme.RULE,
                activeforeground=theme.TEXT,
            ).pack(side="left", padx=(6, 0), ipadx=8, ipady=3)
        tk.Button(
            window,
            text="Close",
            command=window.destroy,
            bg=theme.RULE,
            fg=theme.TEXT,
            relief="flat",
            bd=0,
            font=self.type.button,
        ).pack(pady=12)

    def _copy(self, value: str) -> None:
        self.root.clipboard_clear()
        self.root.clipboard_append(value)
        self._note("copied")

    # -- lifecycle -------------------------------------------------------

    def hide_to_tray(self) -> None:
        self.root.withdraw()
        if self.tray is not None:
            self.tray.notify_hidden_once()

    def show_window(self) -> None:
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()

    def quit(self) -> None:
        try:
            if self.client.healthy():
                self.client.unload(force=True)
                self.client.stop()
        except Exception:
            pass
        if self.tray is not None:
            try:
                self.tray.stop()
            except Exception:
                pass
        try:
            self.root.destroy()
        except Exception:
            pass

    def run(self) -> None:
        self.root.mainloop()


def format_number(value) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if abs(number) >= 1000:
        return f"{number:,.0f}".replace(",", " ")
    if abs(number) >= 100:
        return f"{number:.0f}"
    return f"{number:.1f}"
