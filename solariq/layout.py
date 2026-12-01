"""Panel layout: pack real-size solar modules into the usable roof area.

The usable mask is rotated so the grid lines up with the roof's long edge,
then modules (with inter-row spacing for tilted racking) are placed on a grid.
Both portrait and landscape orientations and several grid offsets are tried,
and the layout with the most modules wins. A module is only placed if every
pixel under it is usable.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Layout:
    count: int
    polygons: list          # list of (4, 2) float arrays in image pixels
    orientation: str        # "portrait" / "landscape"
    panel_w_m: float
    panel_h_m: float


def _rotation(shape, angle_deg):
    h, w = shape
    c = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(c, angle_deg, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos) + 2, int(h * cos + w * sin) + 2
    M[0, 2] += nw / 2.0 - c[0]
    M[1, 2] += nh / 2.0 - c[1]
    return M, (nw, nh)


def _place(integral, pw, ph, gap_x, gap_y, ox, oy):
    """Rows at a fixed pitch; inside each row modules are placed greedily
    left-to-right wherever they fit, so irregular roofs fill much better than
    with one rigid global grid."""
    H, W = integral.shape[0] - 1, integral.shape[1] - 1
    need = pw * ph
    rects = []
    y = oy
    while y + ph <= H:
        # fits[x] is True when a module with top-left (x, y) is fully usable
        xs = np.arange(0, W - pw + 1)
        s = (integral[y + ph, xs + pw] - integral[y, xs + pw]
             - integral[y + ph, xs] + integral[y, xs])
        fits = s >= need
        x = 0
        while x < len(fits):
            if fits[x]:
                rects.append((x, y))
                x += pw + gap_x
            else:
                x += 1
        y += ph + gap_y
    return rects


def pack_panels(usable: np.ndarray, gsd: float, angle_deg: float,
                panel_long_m: float = 2.278, panel_short_m: float = 1.134,
                row_gap_m: float = 0.6, col_gap_m: float = 0.02,
                orientations=("portrait", "landscape")) -> Layout:
    """Pack modules into the usable (bool) mask. gsd in metres/pixel.

    Rows run along the roof's long edge; row_gap_m is the walkway / anti-shading
    spacing between rows, col_gap_m the clamp gap between neighbouring modules.
    """
    if usable.sum() == 0 or gsd <= 0:
        return Layout(0, [], orientations[0], panel_short_m, panel_long_m)

    M, (nw, nh) = _rotation(usable.shape, angle_deg)
    rot = cv2.warpAffine(usable.astype(np.uint8), M, (nw, nh), flags=cv2.INTER_NEAREST)
    integral = cv2.integral(rot)
    Minv = cv2.invertAffineTransform(M)

    best = None
    for orient in orientations:
        # portrait: long side runs across the row (down-slope), short side along it
        w_m, h_m = (panel_short_m, panel_long_m) if orient == "portrait" else (panel_long_m, panel_short_m)
        pw, ph = int(np.ceil(w_m / gsd)), int(np.ceil(h_m / gsd))
        if pw < 1 or ph < 1:
            continue
        gx, gy = int(round(col_gap_m / gsd)), int(round(row_gap_m / gsd))
        steps_y = max(1, min(8, ph + gy))
        for j in range(steps_y):
            oy = int(j * (ph + gy) / steps_y)
            rects = _place(integral, pw, ph, gx, gy, 0, oy)
            if best is None or len(rects) > best[0]:
                best = (len(rects), rects, orient, pw, ph, w_m, h_m)

    if best is None:
        return Layout(0, [], orientations[0], panel_short_m, panel_long_m)
    n, rects, orient, pw, ph, w_m, h_m = best
    polys = []
    for x, y in rects:
        pts = np.array([[x, y], [x + pw, y], [x + pw, y + ph], [x, y + ph]], np.float32)
        ones = np.ones((4, 1), np.float32)
        back = np.hstack([pts, ones]) @ Minv.T
        polys.append(back)
    return Layout(n, polys, orient, w_m, h_m)
