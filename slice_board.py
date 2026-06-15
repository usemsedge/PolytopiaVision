import os
import math

from PIL import Image, ImageDraw


# A tile whose PNG is at least this fraction transparent is treated as blank
# and is not saved.
MAX_BLANK = 0.9


def slice_isometric_board(board_image_path, square_width, anchor,
                          acute_angle_degrees, output_directory=None) -> list[str]:
    '''
    Slices an isometric board image into rhombus (diamond) tiles, working
    directly in the isometric view -- no reshaping to squares.

    The tile is a rhombus whose four sides all have length ``square_width`` and
    whose acute interior angle is ``acute_angle_degrees`` (the obtuse angle is
    therefore ``180 - acute_angle_degrees``). It is laid out "diamond" oriented:
    long diagonal horizontal, acute corners pointing left/right, exactly like a
    standard isometric tile.

    Args:
        board_image_path: Path to the board image.
        square_width: Side length of each rhombus tile, in pixels.
        anchor: (x, y) point that is the CENTER of one tile. The grid is built
            outward from here in all four directions.
        acute_angle_degrees: The acute interior angle of each rhombus.
        output_directory: Where to save the tile PNGs and grid overlay. Defaults
            to "<image path without extension>_iso_tiles".

    The four inputs fully define an isometric grid; that grid is drawn over the
    board and every cell is cut out into its own transparent PNG.

    Returns:
        A list of paths to the saved isometric tile PNGs.
    '''
    if square_width <= 0:
        raise ValueError("square_width must be positive")
    if not 0 < acute_angle_degrees < 90:
        raise ValueError("acute_angle_degrees must be between 0 and 90 (exclusive)")

    board = Image.open(board_image_path).convert("RGBA")
    W, H = board.size
    anchor_x, anchor_y = anchor

    L = float(square_width)
    half = math.radians(acute_angle_degrees) / 2.0
    p = L * math.cos(half)   # half of the long (horizontal) diagonal
    q = L * math.sin(half)   # half of the short (vertical) diagonal

    # Rhombus tiling: a tile center sits at anchor + i*e1 + j*e2, where the tile
    # edges (and the steps to edge-adjacent tiles) are e1 = (p, q), e2 = (-p, q).
    def center(i, j):
        return (anchor_x + (i - j) * p, anchor_y + (i + j) * q)

    # Invert that lattice to find the (i, j) range spanning the whole image.
    #   i =  rx/(2p) + ry/(2q),   j = -rx/(2p) + ry/(2q)   (r = point - anchor)
    def ij_of(x, y):
        rx, ry = x - anchor_x, y - anchor_y
        return (rx / (2 * p) + ry / (2 * q), -rx / (2 * p) + ry / (2 * q))

    corners = [ij_of(0, 0), ij_of(W, 0), ij_of(0, H), ij_of(W, H)]
    i_min = math.floor(min(c[0] for c in corners)) - 1
    i_max = math.ceil(max(c[0] for c in corners)) + 1
    j_min = math.floor(min(c[1] for c in corners)) - 1
    j_max = math.ceil(max(c[1] for c in corners)) + 1

    # Every tile has the same bounding box and the same rhombus mask.
    tile_w = max(1, int(round(2 * p)))
    tile_h = max(1, int(round(2 * q)))
    mask = Image.new("L", (tile_w, tile_h), 0)
    ImageDraw.Draw(mask).polygon(
        [(tile_w / 2, 0), (tile_w, tile_h / 2), (tile_w / 2, tile_h), (0, tile_h / 2)],
        fill=255,
    )

    if output_directory is None:
        output_directory = os.path.splitext(board_image_path)[0] + "_iso_tiles"
    os.makedirs(output_directory, exist_ok=True)

    # Grid overlay drawn on a copy of the board.
    grid_vis = board.copy()
    gdraw = ImageDraw.Draw(grid_vis)

    paths = []
    for i in range(i_min, i_max + 1):
        for j in range(j_min, j_max + 1):
            cx, cy = center(i, j)
            x0, y0, x1, y1 = cx - p, cy - q, cx + p, cy + q
            # Skip tiles whose bounding box never touches the image.
            if x1 < 0 or y1 < 0 or x0 > W or y0 > H:
                continue

            # Cut the rhombus out of the board onto a transparent canvas.
            ox, oy = int(round(x0)), int(round(y0))
            region = board.crop((ox, oy, ox + tile_w, oy + tile_h))
            tile = Image.new("RGBA", (tile_w, tile_h), (0, 0, 0, 0))
            tile.paste(region, (0, 0), mask)

            # Safeguard: skip tiles that are mostly empty, i.e. at least
            # MAX_BLANK of the PNG's pixels are fully transparent.
            blank_fraction = tile.getchannel("A").histogram()[0] / (tile_w * tile_h)
            if blank_fraction >= MAX_BLANK:
                continue

            # Draw the kept tile's rhombus into the grid overlay, then save it.
            verts = [(cx, cy - q), (cx + p, cy), (cx, cy + q), (cx - p, cy)]
            gdraw.polygon(verts, outline=(255, 0, 0, 255), width=2)
            tile_path = os.path.join(
                output_directory, f"tile_{i - i_min:02d}_{j - j_min:02d}.png"
            )
            tile.save(tile_path)
            paths.append(tile_path)

    _mark_anchor(gdraw, anchor_x, anchor_y, L)
    grid_vis.save(os.path.join(output_directory, "iso_grid.png"))

    return paths


def _mark_anchor(draw, x, y, scale):
    '''Draw a clear crosshair + target ring (white casing + blue) at (x, y).'''
    arm = max(14, int(scale / 2))
    ring_r = max(8, int(scale / 4))
    for color, w in (((255, 255, 255, 255), 7), ((0, 140, 255, 255), 3)):
        draw.line([(x - arm, y), (x + arm, y)], fill=color, width=w)
        draw.line([(x, y - arm), (x, y + arm)], fill=color, width=w)
        draw.ellipse([x - ring_r, y - ring_r, x + ring_r, y + ring_r], outline=color, width=w)
    dot = max(4, int(scale / 25))
    draw.ellipse([x - dot, y - dot, x + dot, y + dot],
                 fill=(0, 140, 255, 255), outline=(255, 255, 255, 255), width=2)


def main():
    # Try slicing zoom1.png directly in the isometric view.
    output_directory = "iso_tiles/zoom1"
    paths = slice_isometric_board(
        board_image_path="images/zoom1.png",
        square_width=228,
        anchor=(896, 774),
        acute_angle_degrees=62,
        output_directory=output_directory,
    )
    print(f"Sliced {len(paths)} isometric tiles -> {output_directory}")


if __name__ == "__main__":
    main()
