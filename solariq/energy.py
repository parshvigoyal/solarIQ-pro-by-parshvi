"""Solar yield from the EU JRC PVGIS PVcalc API (optimal tilt and azimuth).

PVGIS returns the simulated AC output of a 1 kWp system at the location,
including temperature and irradiance effects, with the given system losses.
That specific yield (kWh/kWp/year) times the installed kWp is the annual energy.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import requests

PVGIS_URLS = (
    "https://re.jrc.ec.europa.eu/api/v5_3/PVcalc",
    "https://re.jrc.ec.europa.eu/api/v5_2/PVcalc",
)
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


@dataclass
class SolarResource:
    specific_yield: float                 # kWh per kWp per year (AC)
    monthly_yield: list = field(default_factory=list)   # kWh per kWp per month
    tilt_deg: float | None = None
    azimuth_deg: float | None = None      # PVGIS convention: 0 = south, -90 = east
    irradiation: float | None = None      # kWh/m²/yr on the tilted plane
    source: str = "PVGIS"
    database: str | None = None
    note: str | None = None


def fetch_pvgis(lat: float, lon: float, loss_pct: float = 14.0, timeout: float = 20.0) -> SolarResource:
    params = {
        "lat": round(lat, 5), "lon": round(lon, 5), "peakpower": 1, "loss": loss_pct,
        "optimalangles": 1, "outputformat": "json",
    }
    last = None
    for url in PVGIS_URLS:
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code != 200:
                msg = r.text[:200]
                try:
                    msg = r.json().get("message", msg)
                except Exception:
                    pass
                last = RuntimeError(f"PVGIS {r.status_code}: {msg}")
                continue
            return parse_pvgis(r.json())
        except Exception as exc:
            last = exc
    raise last or RuntimeError("PVGIS unavailable")


def parse_pvgis(data: dict) -> SolarResource:
    out = data["outputs"]
    tot = out["totals"]["fixed"]
    monthly = sorted(out["monthly"]["fixed"], key=lambda m: m["month"])
    mount = data.get("inputs", {}).get("mounting_system", {}).get("fixed", {})
    rad = data.get("inputs", {}).get("meteo_data", {}).get("radiation_db")
    return SolarResource(
        specific_yield=float(tot["E_y"]),
        monthly_yield=[float(m["E_m"]) for m in monthly],
        tilt_deg=_val(mount.get("slope")),
        azimuth_deg=_val(mount.get("azimuth")),
        irradiation=float(tot.get("H(i)_y")) if tot.get("H(i)_y") is not None else None,
        source="PVGIS (EU JRC)",
        database=rad,
    )


def _val(x):
    if isinstance(x, dict):
        x = x.get("value")
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def fallback_resource(specific_yield: float, lat: float) -> SolarResource:
    """Used when PVGIS can't be reached: user-set yield, spread by day count."""
    monthly = [specific_yield * d / 365 for d in DAYS]
    return SolarResource(
        specific_yield=specific_yield, monthly_yield=monthly,
        tilt_deg=round(abs(lat) * 0.87 + 3.1, 1),  # common rule of thumb for optimal tilt
        azimuth_deg=0.0 if lat >= 0 else 180.0, source="Manual estimate",
        note="PVGIS could not be reached, so the yield you set in Advanced settings is used.",
    )


def facing_text(azimuth_pvgis: float | None, lat: float) -> str:
    if azimuth_pvgis is None:
        return "south" if lat >= 0 else "north"
    a = azimuth_pvgis
    if abs(a) <= 15:
        return "due south"
    if abs(abs(a) - 180) <= 15:
        return "due north"
    side = "east" if a < 0 else "west"
    base = "south" if abs(a) < 90 else "north"
    return f"{base}-{side} ({a:+.0f}° from south)"
