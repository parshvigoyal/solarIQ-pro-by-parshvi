"""Tests for SolarIQ Pro. Run with:  pytest -q"""

import math

import cv2
import numpy as np
import pytest

from solariq.energy import fallback_resource, parse_pvgis
from solariq.finance import FinanceInputs, run_finance
from solariq.layout import pack_panels
from solariq.vision import RoofSegmenter, analyze_roof, gsd_from_zoom

GSD = 0.05  # metres per pixel for the synthetic scenes


def synthetic_roof(seed=0):
    """A 20 m x 12 m flat roof on a grass background with a white water tank
    (1.2 m diameter) and a dark AC unit (1.0 m x 1.5 m). Returns the image and
    the true roof / obstacle masks."""
    rng = np.random.default_rng(seed)
    h, w = 500, 700
    img = np.zeros((h, w, 3), np.float32)
    img[:] = (70, 110, 55)                                    # grass
    img += rng.normal(0, 10, img.shape)
    roof = np.zeros((h, w), np.uint8)
    x0, y0 = 150, 130
    rw, rh = int(20 / GSD), int(12 / GSD)                      # 400 x 240 px
    cv2.rectangle(roof, (x0, y0), (x0 + rw - 1, y0 + rh - 1), 1, -1)
    img[roof > 0] = (178, 172, 165)                            # concrete
    img[roof > 0] += rng.normal(0, 5, (int(roof.sum()), 3))
    obs = np.zeros((h, w), np.uint8)
    cv2.circle(obs, (x0 + 80, y0 + 60), int(0.6 / GSD), 1, -1)
    img[obs > 0] = (245, 245, 245)                             # white tank
    ac = np.zeros((h, w), np.uint8)
    cv2.rectangle(ac, (x0 + 300, y0 + 150), (x0 + 300 + int(1.0 / GSD), y0 + 150 + int(1.5 / GSD)), 1, -1)
    img[ac > 0] = (60, 62, 66)                                 # dark AC unit
    img = np.clip(img, 0, 255).astype(np.uint8)
    return img, roof > 0, (obs | ac) > 0, (x0 + rw // 2, y0 + rh // 2 + 40)


@pytest.mark.parametrize("use_sam", [False, True])
def test_area_accuracy_on_synthetic_roof(use_sam):
    seg = RoofSegmenter(use_sam=use_sam)
    if use_sam and seg.backend != "mobilesam":
        pytest.skip("MobileSAM not installed")
    img, roof, obs, point = synthetic_roof()
    res = analyze_roof(img, point, GSD, seg, setback_m=0.0, clearance_m=0.0)
    true_fp = roof.sum() * GSD ** 2           # 240 m²
    true_obs = obs.sum() * GSD ** 2           # ~2.6 m²
    assert abs(res.stats["footprint_m2"] - true_fp) / true_fp < 0.03
    assert abs(res.stats["obstacle_m2"] - true_obs) < 1.0
    iou = (res.footprint & roof).sum() / (res.footprint | roof).sum()
    assert iou > 0.95


def test_setback_reduces_area_correctly():
    seg = RoofSegmenter(use_sam=False)
    img, roof, obs, point = synthetic_roof()
    res = analyze_roof(img, point, GSD, seg, setback_m=1.0, clearance_m=0.0)
    expected = (20 - 2) * (12 - 2) - obs.sum() * GSD ** 2       # 180 m² minus obstacles
    assert abs(res.stats["usable_m2"] - expected) / expected < 0.04


def test_known_length_calibration():
    seg = RoofSegmenter(use_sam=False)
    img, roof, _, point = synthetic_roof()
    # pass a wrong GSD but the true roof length: area must still be right
    res = analyze_roof(img, point, 0.2, seg, setback_m=0, clearance_m=0, known_length_m=20.0)
    assert abs(res.gsd - GSD) / GSD < 0.02
    assert abs(res.stats["footprint_m2"] - 240) / 240 < 0.04


def test_panel_packing_on_rectangle():
    usable = np.zeros((300, 400), bool)
    usable[50:186, 100:300] = True                             # 10 m x 6.8 m at 5 cm/px
    lay = pack_panels(usable, 0.05, 0.0, row_gap_m=0.6, col_gap_m=0.0)
    assert lay.count == 16
    for p in lay.polygons:                                     # every module inside usable area
        cx, cy = p.mean(axis=0)
        assert usable[int(cy), int(cx)]


def test_panel_packing_respects_rotation():
    usable = np.zeros((400, 400), np.uint8)
    box = cv2.boxPoints(((200, 200), (220, 140), 30)).astype(np.int32)
    cv2.fillPoly(usable, [box], 1)
    aligned = pack_panels(usable > 0, 0.05, 30.0, row_gap_m=0.0, col_gap_m=0.0)
    unaligned = pack_panels(usable > 0, 0.05, 0.0, row_gap_m=0.0, col_gap_m=0.0)
    assert aligned.count > unaligned.count


def test_gsd_from_zoom():
    # Web-Mercator zoom 20 at the equator is ~0.149 m/px
    assert math.isclose(gsd_from_zoom(20, 0.0), 0.1493, rel_tol=1e-3)


def test_finance_payback_simple_case():
    p = FinanceInputs(kwp=10, specific_yield=1500, tariff=8, cost_per_w=50,
                      tariff_escalation=0, degradation=0, om_pct=0, inverter_replacement_pct=0)
    r = run_finance(p)
    assert r.gross_capex == 500_000
    assert r.year1_energy == 15_000
    assert math.isclose(r.payback_years, 500_000 / 120_000, rel_tol=1e-9)
    assert math.isclose(r.lifetime_net_savings, 25 * 120_000 - 500_000, rel_tol=1e-9)


def test_finance_subsidy_and_irr():
    p = FinanceInputs(kwp=3, specific_yield=1450, tariff=7, cost_per_w=55, subsidy=78_000)
    r = run_finance(p)
    assert r.net_capex == 3 * 1000 * 55 - 78_000
    assert r.irr is not None and 0 < r.irr < 1
    assert r.payback_years < run_finance(FinanceInputs(kwp=3, specific_yield=1450, tariff=7, cost_per_w=55)).payback_years


def test_parse_pvgis_response():
    sample = {
        "inputs": {"meteo_data": {"radiation_db": "PVGIS-SARAH3"},
                   "mounting_system": {"fixed": {"slope": {"value": 24, "optimal": True},
                                                 "azimuth": {"value": -2, "optimal": True}}}},
        "outputs": {"monthly": {"fixed": [{"month": m, "E_m": 100 + m} for m in range(12, 0, -1)]},
                    "totals": {"fixed": {"E_y": 1478.3, "H(i)_y": 2101.5}}},
    }
    r = parse_pvgis(sample)
    assert r.specific_yield == 1478.3 and r.tilt_deg == 24 and r.azimuth_deg == -2
    assert r.monthly_yield[0] == 101 and len(r.monthly_yield) == 12


def test_fallback_resource_sums_to_yield():
    r = fallback_resource(1450, 23.2)
    assert math.isclose(sum(r.monthly_yield), 1450, rel_tol=1e-9)
