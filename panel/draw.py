"""Pillow-rendered assets.

Tk draws aliased corners, so every rounded surface is rendered at 4x and
downsampled with LANCZOS. Results are cached by geometry and colour, which
keeps the cache to a few hundred kilobytes.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageTk

SS = 4
CACHE_LIMIT = 400
ASSET_DIR = Path(__file__).resolve().parent / "assets"
LOGO_FILE = ASSET_DIR / "panda.png"


class Assets:
    def __init__(self, master):
        self.master = master
        self._cache: dict[tuple, ImageTk.PhotoImage] = {}
        self._logo_source: Image.Image | None = None

    def _store(self, key, photo):
        if len(self._cache) > CACHE_LIMIT:
            self._cache.clear()
        self._cache[key] = photo
        return photo

    def logo(self, size):
        size = max(8, int(size))
        key = ("logo", size)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        if self._logo_source is None:
            self._logo_source = Image.open(LOGO_FILE).convert("RGBA")
        image = self._logo_source.resize((size, size), Image.LANCZOS)
        return self._store(key, ImageTk.PhotoImage(image, master=self.master))

    def rounded(self, w, h, radius, fill=None, outline=None, width=1):
        w = max(1, int(round(w)))
        h = max(1, int(round(h)))
        key = ("rounded", w, h, radius, fill, outline, width)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        image = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle(
            [0, 0, w * SS - 1, h * SS - 1],
            radius=max(0, radius * SS),
            fill=fill,
            outline=outline,
            width=max(1, width * SS) if outline else 0,
        )
        image = image.resize((w, h), Image.LANCZOS)
        return self._store(key, ImageTk.PhotoImage(image, master=self.master))

    def lamp(self, size, colour, glow=0.35):
        key = ("lamp", size, colour, glow)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        box = size * SS
        image = Image.new("RGBA", (box, box), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        pad = int(box * 0.18)
        if glow > 0:
            soft = Image.new("RGBA", (box, box), (0, 0, 0, 0))
            glow_draw = ImageDraw.Draw(soft)
            glow_draw.ellipse(
                [pad // 2, pad // 2, box - pad // 2, box - pad // 2],
                fill=_rgba(colour, int(255 * glow)),
            )
            from PIL import ImageFilter

            soft = soft.filter(ImageFilter.GaussianBlur(box * 0.09))
            image = Image.alpha_composite(image, soft)
            draw = ImageDraw.Draw(image)
        draw.ellipse([pad, pad, box - pad, box - pad], fill=colour)
        image = image.resize((size, size), Image.LANCZOS)
        return self._store(key, ImageTk.PhotoImage(image, master=self.master))

    def sparkline(self, values, width, height, colour, fill_under=None):
        width = max(2, int(width))
        height = max(2, int(height))
        image = Image.new("RGBA", (width * SS, height * SS), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        if len(values) >= 2:
            low = min(values)
            high = max(values)
            span = high - low
            if span <= 0:
                span = max(0.001, abs(high) or 1.0)
                low = high - span / 2
            pad = 2 * SS
            usable_w = width * SS - pad * 2
            usable_h = height * SS - pad * 2
            step = usable_w / (len(values) - 1)
            points = []
            for index, value in enumerate(values):
                x = pad + index * step
                ratio = (value - low) / span
                y = pad + usable_h * (1.0 - ratio)
                points.append((x, y))
            if fill_under:
                area = points + [(points[-1][0], height * SS - pad), (points[0][0], height * SS - pad)]
                draw.polygon(area, fill=fill_under)
            draw.line(points, fill=colour, width=max(1, int(1.6 * SS)), joint="curve")
        image = image.resize((width, height), Image.LANCZOS)
        return ImageTk.PhotoImage(image, master=self.master)


def _rgba(colour: str, alpha: int):
    colour = colour.lstrip("#")
    red, green, blue = (int(colour[i : i + 2], 16) for i in (0, 2, 4))
    return (red, green, blue, max(0, min(255, alpha)))
