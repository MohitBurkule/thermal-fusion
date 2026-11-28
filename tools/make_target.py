#!/usr/bin/env python3
"""Printable checkerboard for thermal+visible stereo calibration (A4, print at 100% / "actual size").

    python make_target.py [--cols 9 --rows 6 --square 25] [--out target.pdf]

Default: 10x7 squares = 9x6 INNER corners, 25 mm squares (250x175 mm, fits A4 landscape).
Making it visible in thermal: print with plenty of black (laser printers work best), then warm it for
~20 s with a hair dryer or a desk lamp / sunlight and capture within the next minute — black ink absorbs
more and stays warmer than white paper. Tape it flat to cardboard; a curled board ruins calibration.
"""
import argparse
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument('--cols', type=int, default=9); ap.add_argument('--rows', type=int, default=6)
ap.add_argument('--square', type=float, default=25.0); ap.add_argument('--out', default='target.pdf')
a = ap.parse_args()
dpi = 300; px = round(a.square / 25.4 * dpi)
W, H = round(297 / 25.4 * dpi), round(210 / 25.4 * dpi)            # A4 landscape
nx, ny = a.cols + 1, a.rows + 1
img = np.full((H, W), 255, np.uint8)
ox, oy = (W - nx * px) // 2, (H - ny * px) // 2
for y in range(ny):
    for x in range(nx):
        if (x + y) % 2 == 0: img[oy + y * px:oy + (y + 1) * px, ox + x * px:ox + (x + 1) * px] = 0
Image.fromarray(img).save(a.out, resolution=dpi)
print(f'{a.out}: {nx}x{ny} squares of {a.square} mm ({a.cols}x{a.rows} inner corners). Print at 100% scale; '
      f'measure one square after printing and pass --square <mm> to calibrate_stereo.py.')
