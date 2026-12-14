"""Draw the app logo: an eight-point star with a clean speech bubble.

Run from the project root:  python -m tools.make_logo
Writes web/logo.png (512) and web/favicon.png (64).
"""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent.parent / "web"
SIZE = 512
SCALE = 4  # supersample, then shrink for smooth edges

SAND = (246, 241, 232)
EMERALD = (20, 107, 82)


def star_points(cx: float, cy: float, outer: float, inner: float) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for index in range(16):
        radius = outer if index % 2 == 0 else inner
        angle = math.radians(-90 + index * 22.5)
        points.append((cx + radius * math.cos(angle), cy + radius * math.sin(angle)))
    return points


def build() -> Image.Image:
    size = SIZE * SCALE
    image = Image.new("RGB", (size, size), SAND)
    draw = ImageDraw.Draw(image)

    cx = cy = size / 2

    # Emerald eight-point star, chunky so the bubble fits inside it.
    outer = 236 * SCALE
    inner = outer * 0.72
    draw.polygon(star_points(cx, cy, outer, inner), fill=EMERALD)

    # Sand speech bubble with a tail, fully inside the star.
    body_w, body_h = 196 * SCALE, 128 * SCALE
    left = cx - body_w / 2
    top = cy - body_h / 2 - 8 * SCALE
    right = left + body_w
    bottom = top + body_h
    radius = 40 * SCALE
    draw.rounded_rectangle((left, top, right, bottom), radius=radius, fill=SAND)
    draw.polygon(
        [
            (left + body_w * 0.60, bottom - 26 * SCALE),
            (left + body_w * 0.78, bottom - 26 * SCALE),
            (left + body_w * 0.60, bottom + 26 * SCALE),
        ],
        fill=SAND,
    )

    # Three emerald dots inside the bubble.
    dot_r = 10 * SCALE
    gap = 34 * SCALE
    dot_y = top + body_h / 2
    for offset in (-gap, 0, gap):
        x = cx + offset
        draw.ellipse((x - dot_r, dot_y - dot_r, x + dot_r, dot_y + dot_r), fill=EMERALD)

    return image.resize((SIZE, SIZE), Image.LANCZOS)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    logo = build()
    logo.save(OUT / "logo.png", optimize=True)
    logo.resize((64, 64), Image.LANCZOS).save(OUT / "favicon.png", optimize=True)
    print("wrote", OUT / "logo.png", logo.size)
    print("wrote", OUT / "favicon.png", (64, 64))


if __name__ == "__main__":
    main()
