"""
find_city_bars.py
-----------------
Locates the population bars under each city in a Battle of Polytopia screenshot.

A city's population bar is a horizontal row of small rounded-rectangle SEGMENTS.
Generalised across boards, a segment can be:

  * grey  (RGB ~229,229,229)  -- an empty / unworked slot
  * blue  (RGB ~7,153,254)    -- a filled / worked slot

and it may or may not contain a centre dot (black on grey, white on blue). So the
old "must be grey with a dark dot" rule is wrong on two counts: segments come in
two colours and the dot is optional. Detection therefore keys on the two fill
COLOURS and the SHAPE of a segment, never on the dot, and a bar can have any
number of segments (a level-N city shows N of them, blue + grey mixed).

Detection:
  1. Mask the two segment fills (neutral grey, and the vivid bar-blue, which is
     separated from water/UI/fish blue by a low red channel, a large B-R gap, and
     a green ceiling -- the bar-blue is one specific colour, greener cyans are not).
  2. Connected components on each mask -> individual segment blobs.
  3. Keep blobs shaped like a segment (small, solid, roughly rounded-rectangle).
  4. Group same-row, horizontally adjacent segments (of either colour) into one
     bar; the segment count is measured.
  5. Restrict to the play area to drop the top scoreboard and bottom nav bar.

Usage:
    python find_city_bars.py <image_path> [annotated_output.png]
"""

import os
import sys
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw


# ── Tuneable parameters ─────────────────────────────────────────────────────────

# Grey segment fill: neutral and light.
GREY_VALUE      = 229
GREY_TOL        = 13               # |channel - GREY_VALUE| must be within this
GREY_NEUTRAL    = 22               # max R/G/B spread (keeps it grey, not snow/tint)

# Blue segment fill (~7,153,254). The bar-blue is a single, specific colour, so it
# is separated from the other blues on screen -- cyan water (~130,218,251), the
# navy UI button (~61,177,238), and especially the cyan FISH resource (~73,193,245)
# -- by a low red channel, a large blue-red gap, and a green CEILING: the bar's
# green sits at ~150 while every cyan look-alike (fish/water) is >=179.
BLUE_R_MAX      = 95
BLUE_G_MAX      = 170             # bar-blue G ~150; rejects cyan fish/water (G >= 179)
BLUE_B_MIN      = 185
BLUE_BR_MIN     = 150              # B - R
BLUE_BG_MIN     = 35               # B - G

# One segment: a small, solid, roughly rounded-rectangle blob.
SEG_MIN_W       = 8
SEG_MIN_H       = 6
SEG_MIN_ASPECT  = 0.8             # width / height
SEG_MAX_ASPECT  = 4.5
SEG_MIN_FILL    = 0.50            # blob area / bbox area (rounded rect, dot hole)
SEG_MAX_H_FRAC  = 0.05           # max segment height as a fraction of image height

# Dot read-out (informational only; never used to accept/reject a segment).
DOT_DARK_MAX    = 95              # a black dot pixel (on a grey segment)
DOT_WHITE_MIN   = 195            # a white dot pixel (on a blue segment)

# Group segments into a bar: same row, horizontally close.
GROUP_ROW_TOL   = 0.7            # * segment height
GROUP_GAP_TOL   = 1.3            # * segment width (bridges blue<->grey joins)

# A lone segment is only accepted if it's a wide "pill" (a real level-1 bar);
# this rejects near-square blue unit/capital badges and stray grey bits. Bars
# with 2+ segments are always kept.
MIN_SOLO_ASPECT = 1.8

# Restrict to the play area (drops the top scoreboard and bottom nav bar).
GAME_Y_MIN_FRAC = 0.19
GAME_Y_MAX_FRAC = 0.84


@dataclass
class Segment:
    x0: int
    y0: int
    x1: int
    y1: int
    color: str           # "grey" or "blue"
    has_dot: bool

    @property
    def w(self) -> int:
        return self.x1 - self.x0 + 1

    @property
    def h(self) -> int:
        return self.y1 - self.y0 + 1

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2.0


@dataclass
class CityBar:
    """A population bar = a row of grey/blue segments."""
    x0: int
    y0: int
    x1: int
    y1: int
    parts: list[Segment] = field(default_factory=list)

    @property
    def segments(self) -> int:
        return len(self.parts)

    @property
    def blue(self) -> int:
        return sum(p.color == "blue" for p in self.parts)

    @property
    def grey(self) -> int:
        return sum(p.color == "grey" for p in self.parts)

    @property
    def width(self) -> int:
        return self.x1 - self.x0 + 1

    @property
    def height(self) -> int:
        return self.y1 - self.y0 + 1

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0)


def _components(mask: np.ndarray):
    """Yield (minx, miny, maxx, maxy, area) for each 4-connected True blob."""
    h, w = mask.shape
    seen = np.zeros_like(mask, bool)
    ys, xs = np.where(mask)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if seen[sy, sx]:
            continue
        q = deque([(sy, sx)])
        seen[sy, sx] = True
        minx = maxx = sx
        miny = maxy = sy
        area = 0
        while q:
            y, x = q.popleft()
            area += 1
            minx, maxx = min(minx, x), max(maxx, x)
            miny, maxy = min(miny, y), max(maxy, y)
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    q.append((ny, nx))
        yield minx, miny, maxx, maxy, area


def _grey_mask(rgb: np.ndarray) -> np.ndarray:
    near = np.abs(rgb - GREY_VALUE).max(2) <= GREY_TOL
    neutral = (rgb.max(2) - rgb.min(2)) <= GREY_NEUTRAL
    return near & neutral


def _blue_mask(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return ((r < BLUE_R_MAX) & (g < BLUE_G_MAX) & (b > BLUE_B_MIN)
            & (b - r > BLUE_BR_MIN) & (b - g > BLUE_BG_MIN))


def _segments(rgb: np.ndarray) -> list[Segment]:
    h_img = rgb.shape[0]
    max_h = SEG_MAX_H_FRAC * h_img
    dark = rgb.max(2) < DOT_DARK_MAX
    white = rgb.min(2) > DOT_WHITE_MIN

    segs: list[Segment] = []
    for color, mask, dot_mask in (("grey", _grey_mask(rgb), dark),
                                  ("blue", _blue_mask(rgb), white)):
        for (x0, y0, x1, y1, area) in _components(mask):
            w, h = x1 - x0 + 1, y1 - y0 + 1
            if w < SEG_MIN_W or h < SEG_MIN_H or h > max_h:
                continue
            if not (SEG_MIN_ASPECT <= w / h <= SEG_MAX_ASPECT):
                continue
            if area < SEG_MIN_FILL * w * h:
                continue
            ix0, ix1 = x0 + int(0.3 * w), x1 - int(0.3 * w)
            iy0, iy1 = y0 + int(0.25 * h), y1 - int(0.25 * h)
            has_dot = dot_mask[iy0:iy1 + 1, ix0:ix1 + 1].sum() >= max(2, 0.02 * w * h)
            segs.append(Segment(x0, y0, x1, y1, color, has_dot))
    return segs


def _group(segments: list[Segment]) -> list[CityBar]:
    bars: list[CityBar] = []
    for s in sorted(segments, key=lambda s: s.x0):
        host = None
        for b in bars:
            same_row = abs(s.cy - b.center[1]) <= GROUP_ROW_TOL * s.h
            gap = max(0, b.x0 - s.x1, s.x0 - b.x1)   # horizontal gap, either side
            if same_row and gap <= GROUP_GAP_TOL * s.w:
                host = b
                break
        if host is None:
            bars.append(CityBar(s.x0, s.y0, s.x1, s.y1, [s]))
        else:
            host.x0, host.y0 = min(host.x0, s.x0), min(host.y0, s.y0)
            host.x1, host.y1 = max(host.x1, s.x1), max(host.y1, s.y1)
            host.parts.append(s)
    return bars


def find_city_bars(image_path: str, restrict_to_game_area: bool = True,
                   overlay_path: str | None = None) -> list[CityBar]:
    """Detect every city population bar (grey and/or blue segments), top-to-bottom.

    Also writes an intermediate overlay image with every detected bar drawn on
    it, to ``overlay_path`` (default: ``<image>_citybars.png``).
    """
    rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.int16)
    h = rgb.shape[0]

    bars = _group(_segments(rgb))

    # A single segment must be a wide pill (real level-1 bar), not a stray badge.
    bars = [b for b in bars if b.segments >= 2 or b.width >= MIN_SOLO_ASPECT * b.height]

    if restrict_to_game_area:
        lo, hi = GAME_Y_MIN_FRAC * h, GAME_Y_MAX_FRAC * h
        bars = [b for b in bars if lo <= b.center[1] <= hi]

    bars.sort(key=lambda b: (b.y0, b.x0))

    # Always emit the intermediate, bar-annotated overlay image.
    out = overlay_path or (os.path.splitext(image_path)[0] + "_citybars.png")
    parent = os.path.dirname(out)
    if parent:
        os.makedirs(parent, exist_ok=True)
    annotate(image_path, bars).save(out)

    return bars


def annotate(image_path: str, bars: list[CityBar],
             highlight: CityBar | None = None) -> Image.Image:
    """Return a copy of the image with each bar boxed and labelled.

    If ``highlight`` is one of the bars, it is drawn in green and labelled
    "USED" to show which bar the slicer anchored on.
    """
    im = Image.open(image_path).convert("RGB")
    d = ImageDraw.Draw(im)
    for b in bars:
        # draw individual segments (blue/grey) then the bar box
        for p in b.parts:
            d.rectangle([p.x0, p.y0, p.x1, p.y1],
                        outline=(0, 80, 255) if p.color == "blue" else (180, 180, 180))
        used = b is highlight
        color = (0, 220, 0) if used else (255, 0, 0)
        width = 6 if used else 3
        d.rectangle([b.x0 - 4, b.y0 - 4, b.x1 + 4, b.y1 + 4], outline=color, width=width)
        label = f"{b.segments} ({b.blue}b/{b.grey}g)" + (" USED" if used else "")
        d.text((b.x0, b.y0 - 22), label, fill=color)
    return im


def main():
    if len(sys.argv) < 2:
        print("Usage: python find_city_bars.py <image_path> [annotated_output.png]")
        sys.exit(1)
    image_path = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(image_path)[0] + "_citybars.png"

    bars = find_city_bars(image_path, overlay_path=out_path)
    print(f"{image_path}: found {len(bars)} city bar(s)")
    for i, b in enumerate(bars, 1):
        cx, cy = b.center
        print(f"  {i}. center=({cx:.0f},{cy:.0f})  {b.width}x{b.height}px  "
              f"segments={b.segments} (blue={b.blue}, grey={b.grey})")
    print(f"  overlay -> {out_path}")


if __name__ == "__main__":
    main()
