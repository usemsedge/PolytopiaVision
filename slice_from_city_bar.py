"""
slice_from_city_bar.py
----------------------
End-to-end pipeline:

    1. find a city population bar (find_city_bars)
    2. derive an isometric-grid anchor from that bar's centre and height
    3. slice the whole board into isometric tiles (slice_isometric_board)

A city sits on one tile, and its grey bar is drawn at a fixed offset below the
tile, scaling with zoom. So the bar's CENTRE gives the horizontal/vertical
position and its HEIGHT gives the on-screen scale -- enough to place a tile-centre
anchor and to size the tiles, at any zoom level.

Usage:
    python slice_from_city_bar.py [image_path] [output_dir]
"""

import os
import sys

from find_city_bars import annotate, find_city_bars
from slice_board import slice_isometric_board


# ── Tuneable mapping from bar geometry to grid geometry ─────────────────────────
# Offsets/size are expressed in units of the bar's height so the whole pipeline is
# scale-invariant across zoom levels. Calibrated by measuring the farm-tile lattice
# (each farm = one game tile) against the bar height across zoom1/3/5:
#   * tile side length L ~= 48.5 px when the bar is 41 px tall -> ratio ~= 1.18
#   * the bar centre already lands on a game-tile centre (measured vertical offset
#     ~0 px, horizontal ~0 px), so no anchor shift is needed.
# Polytopia's camera has slight perspective, so a single rhombus grid can't tile
# the whole board perfectly; alignment is best near the anchored city and is very
# good at the more zoomed-out levels. Tune against the iso_grid.png overlay.
ACUTE_ANGLE_DEGREES        = 62.0   # rhombus acute angle (fixed by iso projection)
SQUARE_WIDTH_IN_BAR_HEIGHTS = 5.55  # tile side length  = this * bar height
ANCHOR_DX_IN_BAR_HEIGHTS    = 0.0   # anchor x = bar centre x + this * bar height
ANCHOR_DY_IN_BAR_HEIGHTS    = 3.2   # anchor y = bar centre y + this * bar height
                                    # (negative = above the bar, positive = below)


def slice_from_city_bar(image_path, output_directory=None):
    """Find a city bar, build an anchor from it, and slice the board.

    Returns (tile_paths, bar, anchor, square_width).
    """
    # Keep all intermediates (bar overlay + grid overlay + tiles) together.
    out_dir = output_directory or (os.path.splitext(image_path)[0] + "_iso_tiles")

    overlay_path = os.path.join(out_dir, "city_bars.png")
    bars = find_city_bars(image_path, overlay_path=overlay_path)
    if not bars:
        raise RuntimeError(f"No city bars found in {image_path}")

    # Always anchor off the largest bar (by bounding-box area). A bar that runs
    # off the edge of the screen is clipped and therefore smaller, so picking the
    # largest one avoids deriving the anchor from a half-cut-off bar whose centre
    # and height are unreliable.
    bar = max(bars, key=lambda b: b.width * b.height)

    # Re-emit the overlay with the chosen bar highlighted (green "USED" box).
    annotate(image_path, bars, highlight=bar).save(overlay_path)
    cx, cy = bar.center
    h = bar.height

    anchor = (cx + ANCHOR_DX_IN_BAR_HEIGHTS * h,
              cy + ANCHOR_DY_IN_BAR_HEIGHTS * h)
    square_width = SQUARE_WIDTH_IN_BAR_HEIGHTS * h

    paths = slice_isometric_board(
        board_image_path=image_path,
        square_width=square_width,
        anchor=anchor,
        acute_angle_degrees=ACUTE_ANGLE_DEGREES,
        output_directory=out_dir,
    )
    return paths, bar, anchor, square_width


def main():
    image_path = sys.argv[1] if len(sys.argv) > 1 else "images/zoom4.png"
    output_directory = sys.argv[2] if len(sys.argv) > 2 else "output/zoom4"

    paths, bar, anchor, square_width = slice_from_city_bar(image_path, output_directory)

    bx, by = bar.center
    ax, ay = anchor
    print(f"Reference bar: center=({bx:.0f},{by:.0f}) height={bar.height} segments={bar.segments}")
    print(f"Derived anchor=({ax:.0f},{ay:.0f})  square_width={square_width:.0f}  acute={ACUTE_ANGLE_DEGREES}")
    print(f"Sliced {len(paths)} isometric tiles")


if __name__ == "__main__":
    main()
