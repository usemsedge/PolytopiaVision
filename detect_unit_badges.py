"""
detect_unit_badges.py
---------------------
Detects the white-ringed unit badge circles in a Battle of Polytopia screenshot.

Each badge is a ~24px-diameter circle consisting of:
  - A vivid green fill (the badge background)
  - A white ring border
  - A small white icon in the center

Detection strategy:
  1. Build a bright-pixel mask (grayscale > 190)
  2. Use HoughCircles to find candidate circles of the right radius (~11-13px)
  3. For each candidate, scan inward at multiple radii and check how much
     vivid green is present — real badges always have green inside the ring.
     This single filter cleanly separates badges from all other white circles
     (text labels, UI elements, terrain highlights, etc.)

Usage:
    python detect_unit_badges.py <image_path> [output_path]

Requirements:
    pip install opencv-python-headless numpy
"""

import sys
import cv2
import numpy as np


# ── Tuneable parameters ────────────────────────────────────────────────────────

# Hough circle detection
HOUGH_MIN_DIST   = 22    # minimum pixel distance between detected circle centres
HOUGH_PARAM1     = 30    # Canny upper threshold inside Hough
HOUGH_PARAM2     = 9     # accumulator threshold — lower = more circles found
HOUGH_MIN_RADIUS = 10    # badge outer radius is ~12px, allow ±2
HOUGH_MAX_RADIUS = 14

# Game-area vertical crop (skip HUD/scoreboard at top and bottom nav bar)
GAME_Y_MIN_FRAC = 0.19   # fraction of image height — top of game map
GAME_Y_MAX_FRAC = 0.84   # fraction of image height — bottom of game map

# Badge-green HSV ranges (vivid bright green of the badge background)
GREEN_H_MIN, GREEN_H_MAX = 50,  90
GREEN_S_MIN              = 55
GREEN_V_MIN              = 80

# Key filter: at least this fraction of sampled interior pixels must be green
GREEN_FRACTION_THRESHOLD = 0.25

# Draw style
CIRCLE_COLOR    = (0, 255, 0)   # green outline
CIRCLE_THICK    = 2
CENTER_COLOR    = (0, 0, 255)   # red dot
LABEL_COLOR     = (0, 255, 255) # cyan number
LABEL_SCALE     = 0.45
LABEL_THICK     = 1


# ── Core detection functions ───────────────────────────────────────────────────

def build_bright_mask(gray: np.ndarray, threshold: int = 190) -> np.ndarray:
    """Return a binary mask of pixels brighter than threshold."""
    return (gray > threshold).astype(np.uint8) * 255


def hough_candidates(bright_mask: np.ndarray, h: int) -> list[tuple[int, int, int]]:
    """Run HoughCircles on the bright mask and return (cx, cy, r) in game area."""
    blurred = cv2.GaussianBlur(bright_mask, (3, 3), 0.5)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=HOUGH_MIN_DIST,
        param1=HOUGH_PARAM1,
        param2=HOUGH_PARAM2,
        minRadius=HOUGH_MIN_RADIUS,
        maxRadius=HOUGH_MAX_RADIUS,
    )
    if circles is None:
        return []
    circles = np.round(circles[0]).astype(int)
    y_min = int(h * GAME_Y_MIN_FRAC)
    y_max = int(h * GAME_Y_MAX_FRAC)
    return [(x, y, r) for x, y, r in circles if y_min < y < y_max]


def max_green_fraction(hsv: np.ndarray, cx: int, cy: int,
                       r_max: int, n_angles: int = 32) -> float:
    """
    Scan inward from r_max toward centre at discrete radii.
    At each radius sample n_angles points and compute the fraction
    that fall within the badge-green HSV range.
    Returns the MAXIMUM fraction seen at any single radius.
    """
    img_h, img_w = hsv.shape[:2]
    best = 0.0
    for r in range(2, r_max + 1):
        hits = 0
        total = 0
        for i in range(n_angles):
            angle = 2 * np.pi * i / n_angles
            px = int(cx + r * np.cos(angle))
            py = int(cy + r * np.sin(angle))
            if 0 <= py < img_h and 0 <= px < img_w:
                hv = int(hsv[py, px, 0])
                sv = int(hsv[py, px, 1])
                vv = int(hsv[py, px, 2])
                is_green = (GREEN_H_MIN <= hv <= GREEN_H_MAX
                            and sv >= GREEN_S_MIN
                            and vv >= GREEN_V_MIN)
                hits  += 1 if is_green else 0
                total += 1
        if total > 0:
            best = max(best, hits / total)
    return best


def detect_badges(image_bgr: np.ndarray) -> list[tuple[int, int, int]]:
    """
    Main detection pipeline.
    Returns a list of (cx, cy, radius) for each confirmed badge circle,
    sorted top-to-bottom then left-to-right.
    """
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    hsv  = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    # Step 1 – find bright-circle candidates via Hough
    bright_mask = build_bright_mask(gray)
    candidates  = hough_candidates(bright_mask, h)
    print(f"  Hough candidates in game area: {len(candidates)}")

    # Step 2 – filter by badge-green interior
    confirmed = []
    for cx, cy, r in candidates:
        green_frac = max_green_fraction(hsv, cx, cy, r_max=r + 2)
        if green_frac >= GREEN_FRACTION_THRESHOLD:
            confirmed.append((cx, cy, r))

    # Sort: top-to-bottom, left-to-right
    confirmed.sort(key=lambda c: (c[1], c[0]))
    return confirmed


# ── Drawing ────────────────────────────────────────────────────────────────────

def draw_results(image_bgr: np.ndarray,
                 badges: list[tuple[int, int, int]]) -> np.ndarray:
    """Return a copy of image with each detected badge annotated."""
    out = image_bgr.copy()
    for i, (cx, cy, r) in enumerate(badges, start=1):
        draw_r = r + 2
        cv2.circle(out, (cx, cy), draw_r, CIRCLE_COLOR, CIRCLE_THICK)
        cv2.circle(out, (cx, cy), 3,      CENTER_COLOR, -1)
        cv2.putText(out, str(i),
                    (cx + draw_r + 3, cy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    LABEL_SCALE, LABEL_COLOR, LABEL_THICK,
                    cv2.LINE_AA)
    return out


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print("Usage: python detect_unit_badges.py <input_image> [output_image]")
        sys.exit(1)

    input_path  = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "badges_detected.png"

    img = cv2.imread(input_path)
    if img is None:
        print(f"ERROR: could not read '{input_path}'")
        sys.exit(1)

    print(f"Image: {img.shape[1]}x{img.shape[0]}  →  detecting unit badges...")
    badges = detect_badges(img)
    print(f"  Confirmed badges: {len(badges)}")

    for i, (cx, cy, r) in enumerate(badges, start=1):
        print(f"    {i:2d}.  centre=({cx:4d}, {cy:4d})  radius={r}px")

    annotated = draw_results(img, badges)
    cv2.imwrite(output_path, annotated)
    print(f"  Saved annotated image → {output_path}")


if __name__ == "__main__":
    main()
