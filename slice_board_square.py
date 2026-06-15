import os
import math

from PIL import Image, ImageDraw


def square_and_slice_board(board_image_path, output_directory, 
                horizontal_shrink_factor, rotate_degrees,
                anchor_x, anchor_y, square_size) -> list[str]:
    '''
    Slices an isometric board image into a grid of square images.

    Args:
        board_image_path: The path to the board image.
        output_directory: The directory to save the sliced images.
        horizontal_shrink_factor: The factor to shrink the board horizontally.
        rotate_degrees: The number of degrees to rotate the board AFTER shrinking.
        anchor_x: The x-coordinate of the anchor point in original image.
        anchor_y: The y-coordinate of the anchor point in original image.
        square_size: The side length of the square images in the rotated board.
            Caller is responsible for ensuring this is the correct size.

    1. Board is shrunk and rotated to make the tiles square
        The anchor point is also transformed to the new anchor point
    2. Board is sliced into a grid of square images of size square_size
        starting from the new anchor point
    Returns:
        A list of paths to the sliced images.
    '''
    board = Image.open(board_image_path).convert("RGBA")
    src_w, src_h = board.size

    # 1. Shrink horizontally then rotate, expressed as one linear (affine) map.
    s = float(horizontal_shrink_factor)
    theta = math.radians(rotate_degrees)
    cos, sin = math.cos(theta), math.sin(theta)

    # Forward map (source -> squared): scale x by s, then rotate by theta.
    #   u = s*cos*x - sin*y
    #   v = s*sin*x + cos*y
    def forward(x, y):
        return (s * cos * x - sin * y, s * sin * x + cos * y)

    # Grow the canvas to the bounding box of the transformed corners so that
    # no board content falls outside the image.
    corners = [forward(0, 0), forward(src_w, 0), forward(0, src_h), forward(src_w, src_h)]
    us = [u for u, _ in corners]
    vs = [v for _, v in corners]
    min_u, max_u = min(us), max(us)
    min_v, max_v = min(vs), max(vs)
    out_w = max(1, math.ceil(max_u - min_u))
    out_h = max(1, math.ceil(max_v - min_v))

    # PIL.Image.transform maps every output pixel back to a source pixel, so it
    # needs the inverse map, with the translation that shifts the bounding box
    # to the origin folded in:
    #   x = (cos/s)*(U + min_u) + (sin/s)*(V + min_v)
    #   y =   (-sin)*(U + min_u) +   (cos)*(V + min_v)
    a, b = cos / s, sin / s
    d, e = -sin, cos
    c = a * min_u + b * min_v
    f = d * min_u + e * min_v
    squared = board.transform(
        (out_w, out_h), Image.AFFINE, (a, b, c, d, e, f), resample=Image.BICUBIC
    )

    # The anchor moves through the same forward map (plus the bounding-box shift).
    au, av = forward(anchor_x, anchor_y)
    new_anchor_x = au - min_u
    new_anchor_y = av - min_v

    os.makedirs(output_directory, exist_ok=True)

    # 2. Slice an axis-aligned grid of square_size tiles. The anchor is the
    #    CENTER of a tile, so the cut lines fall half a tile away from it
    #    (anchor +/- step/2 +/- k*step). Begin at the left/top-most cut line so
    #    the grid extends in all four directions around the anchor.
    step = int(square_size)
    start_x = (int(round(new_anchor_x)) - step // 2) % step
    start_y = (int(round(new_anchor_y)) - step // 2) % step

    paths = []
    n_cols = 0
    row = 0
    y = start_y
    while y + step <= out_h:
        col = 0
        x = start_x
        while x + step <= out_w:
            tile = squared.crop((x, y, x + step, y + step))
            tile_path = os.path.join(output_directory, f"tile_r{row:02d}_c{col:02d}.png")
            tile.save(tile_path)
            paths.append(tile_path)
            x += step
            col += 1
        n_cols = col
        y += step
        row += 1
    n_rows = row

    # Save the intermediate squared board with the cut lines drawn on top.
    grid_vis = squared.copy()
    draw = ImageDraw.Draw(grid_vis)
    grid_right = start_x + n_cols * step
    grid_bottom = start_y + n_rows * step
    for k in range(n_cols + 1):
        gx = start_x + k * step
        draw.line([(gx, start_y), (gx, grid_bottom)], fill=(255, 0, 0, 255), width=3)
    for k in range(n_rows + 1):
        gy = start_y + k * step
        draw.line([(start_x, gy), (grid_right, gy)], fill=(255, 0, 0, 255), width=3)
    # Mark the anchor (a tile center) clearly: a crosshair + target ring, drawn
    # with a white casing underneath so it stands out on any background.
    ax_f, ay_f = new_anchor_x, new_anchor_y
    arm = max(14, step // 3)
    ring_r = max(8, step // 6)
    white = (255, 255, 255, 255)
    blue = (0, 140, 255, 255)
    for color, w in ((white, 7), (blue, 3)):
        draw.line([(ax_f - arm, ay_f), (ax_f + arm, ay_f)], fill=color, width=w)
        draw.line([(ax_f, ay_f - arm), (ax_f, ay_f + arm)], fill=color, width=w)
        draw.ellipse(
            [ax_f - ring_r, ay_f - ring_r, ax_f + ring_r, ay_f + ring_r],
            outline=color, width=w,
        )
    dot = max(4, step // 25)
    draw.ellipse(
        [ax_f - dot, ay_f - dot, ax_f + dot, ay_f + dot], fill=blue, outline=white, width=2
    )
    grid_vis.save(os.path.join(output_directory, "squared_board.png"))

    return paths


def main():
    # Try slicing on board zoom1.png
    board_path = "images/zoom1.png"
    with Image.open(board_path) as im:
        w, h = im.size

    paths = square_and_slice_board(
        board_image_path=board_path,
        output_directory="square_tiles/zoom1",
        horizontal_shrink_factor=0.60,
        rotate_degrees=45,
        anchor_x=w // 2,
        anchor_y=h // 2,
        square_size=200,
    )
    print(f"Sliced {len(paths)} tiles -> sliced/zoom1")


if __name__ == "__main__":
    main()
