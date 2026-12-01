"""Rooftop segmentation, obstacle detection and usable-area estimation.

Pipeline
--------
1. Roof segmentation: MobileSAM (a distilled Segment Anything model) is prompted
   with a point the user clicks on the roof, so only that roof is segmented.
   If the model is unavailable, an OpenCV flood-fill region grower is used.
2. Footprint: the roof's outer contour with holes filled. Holes that the
   segmenter left out (skylights, ducts, stair rooms) count as obstacles.
3. Obstacles: pixels whose colour deviates strongly from the roof's own
   median colour (robust z-score in CIELAB), e.g. water tanks, shadows,
   equipment and vegetation, plus the holes above.
4. Usable area: footprint minus an edge setback, minus obstacles grown by a
   maintenance clearance.
All lengths are converted to pixels with the ground sampling distance (GSD,
metres per pixel), so the areas are real-world square metres.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

MODEL_URL = (
    "https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/master/weights/mobile_sam.pt"
)
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "mobile_sam.pt"
MAX_SIDE = 1024  # images are processed at most this large (SAM's native size)


# ---------------------------------------------------------------------------
# Scale helpers
# ---------------------------------------------------------------------------

def gsd_from_zoom(zoom: float, latitude: float, device_scale: float = 1.0) -> float:
    """Metres per pixel of a Web-Mercator map tile screenshot (Google/Esri/OSM)."""
    return 156543.03392 * np.cos(np.radians(latitude)) / (2 ** zoom) / device_scale


def m_to_px(metres: float, gsd: float) -> int:
    return max(0, int(round(metres / gsd)))


# ---------------------------------------------------------------------------
# Segmentation back-ends
# ---------------------------------------------------------------------------

def _download_model(path: Path = MODEL_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 30_000_000:
        return path
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".part")
    os.close(fd)
    urllib.request.urlretrieve(MODEL_URL, tmp)
    os.replace(tmp, path)
    return path


class RoofSegmenter:
    """Point-prompted roof segmenter. MobileSAM when available, else OpenCV."""

    def __init__(self, use_sam: bool = True):
        self.backend = "opencv"
        self.error: str | None = None
        self._predictor = None
        self._image_key: str | None = None
        if use_sam:
            try:
                import warnings

                import torch
                warnings.filterwarnings("ignore", category=UserWarning, module="mobile_sam")
                warnings.filterwarnings("ignore", category=FutureWarning, module="timm")
                from mobile_sam import SamPredictor, sam_model_registry

                torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
                ckpt = _download_model()
                sam = sam_model_registry["vit_t"](checkpoint=str(ckpt))
                sam.eval()
                self._predictor = SamPredictor(sam)
                self.backend = "mobilesam"
            except Exception as exc:  # pragma: no cover - depends on environment
                self.error = f"{type(exc).__name__}: {exc}"

    def segment(self, image: np.ndarray, point: tuple[int, int]) -> tuple[np.ndarray, float]:
        """Return (boolean roof mask, confidence 0-1) for the roof under the clicked point."""
        if self._predictor is not None:
            try:
                return self._segment_sam(image, point)
            except Exception as exc:  # pragma: no cover
                self.error = f"{type(exc).__name__}: {exc}"
        return segment_region_grow(image, point), 0.0

    def _segment_sam(self, image, point):
        import torch

        key = hashlib.md5(image.tobytes()).hexdigest()
        with torch.inference_mode():
            if key != self._image_key:
                self._predictor.set_image(image)
                self._image_key = key
            masks, scores, _ = self._predictor.predict(
                point_coords=np.array([point], dtype=np.float32),
                point_labels=np.array([1]),
                multimask_output=True,
            )
        total = image.shape[0] * image.shape[1]
        x, y = point
        candidates = []
        for m, s in zip(masks, scores):
            frac = m.sum() / total
            if m[y, x] and 0.002 < frac < 0.92:
                candidates.append((m, float(s), frac))
        if not candidates:
            return segment_region_grow(image, point), 0.0
        best_score = max(c[1] for c in candidates)
        # Among near-best masks prefer the largest: SAM's smaller masks are
        # usually sub-parts (a patch of the roof), the larger one the whole roof.
        good = [c for c in candidates if c[1] >= best_score - 0.03]
        m, s, _ = max(good, key=lambda c: c[2])
        return m.astype(bool), min(1.0, s)


def segment_region_grow(image: np.ndarray, point: tuple[int, int], tol: int = 14) -> np.ndarray:
    """Fallback roof segmentation: colour flood-fill from the clicked point."""
    smooth = cv2.bilateralFilter(image, 9, 40, 9)
    lab = cv2.cvtColor(smooth, cv2.COLOR_RGB2LAB)
    h, w = lab.shape[:2]
    ff = np.zeros((h + 2, w + 2), np.uint8)
    flags = 4 | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8)
    cv2.floodFill(lab, ff, tuple(int(v) for v in point), 0,
                  (tol, tol // 2 + 3, tol // 2 + 3), (tol, tol // 2 + 3, tol // 2 + 3), flags)
    mask = ff[1:-1, 1:-1] > 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0
    return mask


# ---------------------------------------------------------------------------
# Mask utilities
# ---------------------------------------------------------------------------

def component_at(mask: np.ndarray, point: tuple[int, int]) -> np.ndarray:
    n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    lab = labels[point[1], point[0]]
    if lab == 0:
        # point fell on a hole/edge: keep the largest component instead
        if n <= 1:
            return mask.astype(bool)
        counts = np.bincount(labels.ravel())
        counts[0] = 0
        lab = int(np.argmax(counts))
    return labels == lab


def fill_holes(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(out, contours, -1, 1, thickness=cv2.FILLED)
    return out > 0


def remove_small(mask: np.ndarray, min_px: int) -> np.ndarray:
    if min_px <= 1:
        return mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_px
    return keep[labels]


def _disk(radius_px: int):
    d = 2 * max(1, radius_px) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))


def roof_orientation_deg(footprint: np.ndarray) -> float:
    """Angle (deg) of the roof's long edge, used to align the panel grid."""
    contours, _ = cv2.findContours(footprint.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return 0.0
    c = max(contours, key=cv2.contourArea)
    (_, _), (w, h), angle = cv2.minAreaRect(c)
    if w < h:
        angle += 90.0
    return float(((angle + 90) % 180) - 90)


def longest_side_px(footprint: np.ndarray) -> float:
    contours, _ = cv2.findContours(footprint.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return 0.0
    c = max(contours, key=cv2.contourArea)
    (_, _), (w, h), _ = cv2.minAreaRect(c)
    return float(max(w, h))


# ---------------------------------------------------------------------------
# Obstacle detection
# ---------------------------------------------------------------------------

def detect_obstacles(image: np.ndarray, roof: np.ndarray, footprint: np.ndarray,
                     gsd: float, sensitivity: float = 4.0) -> dict:
    """Find obstacles and shade inside the roof footprint.

    Uses a robust z-score of each pixel's CIELAB colour against the roof's own
    median, so it adapts to light and dark roofs instead of a fixed threshold.
    """
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (3, 3), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    ref = roof if roof.sum() > 50 else footprint

    def robust_z(ch):
        vals = ch[ref]
        med = np.median(vals)
        mad = np.median(np.abs(vals - med)) * 1.4826
        return (ch - med) / max(mad, 3.0), med

    zL, medL = robust_z(L)
    zA, _ = robust_z(A)
    zB, _ = robust_z(B)
    chroma_z = np.sqrt(zA ** 2 + zB ** 2)

    dark = (zL < -sensitivity)                      # shadows, skylights, dark equipment
    bright = (zL > sensitivity + 0.5)               # water tanks, white equipment
    colour = (chroma_z > sensitivity + 1.0)         # vegetation, coloured objects
    # Green vegetation (excess-green index) overhanging the roof
    r, g, b = [image[..., i].astype(np.float32) for i in range(3)]
    veg = (2 * g - r - b) > 40

    raw = (dark | bright | colour | veg) & footprint
    holes = footprint & ~roof
    min_px = max(4, int(0.15 / (gsd * gsd)))  # ignore specks smaller than 0.15 m²
    k3 = np.ones((3, 3), np.uint8)
    raw = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_OPEN, k3) > 0
    raw = remove_small(raw, min_px)
    holes = remove_small(holes, min_px)
    obstacles = (raw | holes) & footprint
    shade = remove_small(dark & roof, min_px)  # shadows cast on the roof surface itself
    return {"obstacles": obstacles, "shade": shade, "holes": holes,
            "bright": remove_small(bright & footprint, min_px)}


# ---------------------------------------------------------------------------
# Full analysis
# ---------------------------------------------------------------------------

@dataclass
class RoofResult:
    image: np.ndarray            # processed RGB image
    scale: float                 # processed/original size ratio
    gsd: float                   # metres per processed pixel
    point: tuple[int, int]       # prompt in processed pixels
    roof: np.ndarray
    footprint: np.ndarray
    obstacles: np.ndarray
    keepout: np.ndarray          # obstacles grown by clearance
    setback_band: np.ndarray
    usable: np.ndarray
    orientation_deg: float
    confidence: float
    backend: str
    stats: dict = field(default_factory=dict)


def prepare_image(image: np.ndarray) -> tuple[np.ndarray, float]:
    h, w = image.shape[:2]
    s = min(1.0, MAX_SIDE / max(h, w))
    if s < 1.0:
        image = cv2.resize(image, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(image[..., :3]), s


def analyze_roof(image_rgb: np.ndarray, point_xy: tuple[float, float], gsd_m_per_px: float,
                 segmenter: RoofSegmenter, setback_m: float = 0.6, clearance_m: float = 0.3,
                 sensitivity: float = 4.0, known_length_m: float | None = None) -> RoofResult:
    """Analyse one roof.

    point_xy and gsd refer to the ORIGINAL image. If known_length_m is given,
    the GSD is calibrated from the roof's longest side instead.
    """
    img, s = prepare_image(image_rgb)
    h, w = img.shape[:2]
    px = (int(np.clip(point_xy[0] * s, 0, w - 1)), int(np.clip(point_xy[1] * s, 0, h - 1)))

    raw, conf = segmenter.segment(img, px)
    roof = component_at(raw, px)
    k = _disk(1)
    roof = cv2.morphologyEx(roof.astype(np.uint8), cv2.MORPH_OPEN, k) > 0
    roof = component_at(roof, px) if roof[px[1], px[0]] else component_at(roof | raw, px)
    footprint = fill_holes(roof)

    if known_length_m and known_length_m > 0:
        side = longest_side_px(footprint)
        gsd = known_length_m / side if side > 0 else gsd_m_per_px / s
    else:
        gsd = gsd_m_per_px / s

    obs = detect_obstacles(img, roof, footprint, gsd, sensitivity)
    obstacles = obs["obstacles"]
    keepout = cv2.dilate(obstacles.astype(np.uint8), _disk(m_to_px(clearance_m, gsd))) > 0 if clearance_m > 0 else obstacles
    inner = cv2.erode(footprint.astype(np.uint8), _disk(m_to_px(setback_m, gsd))) > 0 if setback_m > 0 else footprint
    setback_band = footprint & ~inner
    usable = inner & ~keepout
    usable = remove_small(usable, max(4, int(1.5 / (gsd * gsd))))  # drop slivers < 1.5 m²

    a = gsd * gsd
    fp_m2 = footprint.sum() * a
    stats = {
        "footprint_m2": fp_m2,
        "obstacle_m2": (obstacles & footprint).sum() * a,
        "shade_m2": obs["shade"].sum() * a,
        "setback_m2": setback_band.sum() * a,
        "keepout_m2": (inner & keepout).sum() * a,      # obstacles + clearance, inside the setback line
        "usable_m2": usable.sum() * a,
        "usable_ratio": (usable.sum() * a / fp_m2) if fp_m2 > 0 else 0.0,
        "shade_ratio": (obs["shade"].sum() * a / fp_m2) if fp_m2 > 0 else 0.0,
        "roof_length_m": longest_side_px(footprint) * gsd,
        "gsd_m_per_px": gsd,
    }
    return RoofResult(img, s, gsd, px, roof, footprint, obstacles, keepout, setback_band,
                      usable, roof_orientation_deg(footprint), conf, segmenter.backend, stats)


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def _tint(img, mask, color, alpha):
    out = img.copy()
    c = np.array(color, np.float32)
    out[mask] = (out[mask].astype(np.float32) * (1 - alpha) + c * alpha).astype(np.uint8)
    return out


def _outline(img, mask, color, thick=2):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, contours, -1, color, thick, lineType=cv2.LINE_AA)
    return img


def render_roof(res: RoofResult) -> np.ndarray:
    img = _tint(res.image, res.footprint, (56, 189, 248), 0.25)
    _outline(img, res.footprint, (56, 189, 248), 2)
    cv2.circle(img, res.point, 7, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(img, res.point, 7, (14, 165, 233), 2, cv2.LINE_AA)
    return img


def render_obstacles(res: RoofResult) -> np.ndarray:
    img = (res.image * 0.55).astype(np.uint8)
    img = _tint(img, res.footprint, (56, 189, 248), 0.15)
    img = _tint(img, res.keepout & res.footprint, (251, 113, 133), 0.35)
    img = _tint(img, res.obstacles, (244, 63, 94), 0.75)
    img = _tint(img, res.setback_band, (250, 204, 21), 0.45)
    return img


def render_usable(res: RoofResult) -> np.ndarray:
    img = (res.image * 0.5).astype(np.uint8)
    img = _tint(img, res.usable, (52, 211, 153), 0.6)
    _outline(img, res.usable, (16, 185, 129), 2)
    return img


def render_layout(res: RoofResult, panels: list[np.ndarray]) -> np.ndarray:
    img = (res.image * 0.6).astype(np.uint8)
    img = _tint(img, res.usable, (52, 211, 153), 0.18)
    overlay = img.copy()
    for poly in panels:
        p = np.round(poly).astype(np.int32)
        cv2.fillPoly(overlay, [p], (30, 64, 175), cv2.LINE_AA)
    img = cv2.addWeighted(overlay, 0.85, img, 0.15, 0)
    for poly in panels:
        p = np.round(poly).astype(np.int32)
        cv2.polylines(img, [p], True, (147, 197, 253), 1, cv2.LINE_AA)
    return img
