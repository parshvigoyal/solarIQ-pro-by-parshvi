"""Rule-based recommendations computed from this roof's own numbers."""

from __future__ import annotations

from .energy import facing_text


def inr(x: float) -> str:
    """Indian-style rupee amount: crore / lakh / plain."""
    if abs(x) >= 1e7:
        return f"₹{x/1e7:.2f} Cr"
    if abs(x) >= 1e5:
        return f"₹{x/1e5:.2f} L"
    return f"₹{x:,.0f}"


def suitability(usable_ratio: float, specific_yield: float, payback: float | None,
                shade_ratio: float) -> tuple[int, str]:
    """0-100 score and grade from roof usability, sunshine, shade and payback."""
    s_use = min(1.0, usable_ratio / 0.6)                    # 60%+ usable = full marks
    s_sun = min(1.0, max(0.0, (specific_yield - 800) / (1600 - 800)))
    s_shade = max(0.0, 1.0 - shade_ratio / 0.25)
    if payback is None:
        s_pay = 0.0
    else:
        s_pay = min(1.0, max(0.0, (15 - payback) / (15 - 4)))  # 4 yrs = 1.0, 15+ = 0
    score = round(100 * (0.30 * s_use + 0.25 * s_sun + 0.15 * s_shade + 0.30 * s_pay))
    grade = "Excellent" if score >= 80 else "Good" if score >= 65 else "Fair" if score >= 45 else "Poor"
    return score, grade


def recommendations(*, kwp: float, panels: int, panel_wp: float, usable_m2: float, footprint_m2: float,
                    shade_ratio: float, res, fin, lat: float, gsd_source: str, backend: str,
                    confidence: float) -> list[dict]:
    recs = []

    def add(kind, title, body):
        recs.append({"kind": kind, "title": title, "body": body})

    if panels == 0:
        add("warn", "No room for full-size modules",
            "After setbacks and obstacle clearances no complete module fits. Check the scale, "
            "lower the setback, or select a larger roof section.")
        return recs

    tilt = res.tilt_deg if res.tilt_deg is not None else abs(lat)
    add("info", "Mounting angle",
        f"Face the modules {facing_text(res.azimuth_deg, lat)} at about {tilt:.0f}° tilt "
        f"(the angle that gives the most yearly energy here). On a flat roof, keep rows apart "
        f"so they don't shade each other in winter mornings and evenings.")

    ac = kwp / 1.15
    add("info", "Inverter sizing",
        f"For {kwp:.1f} kWp of modules, an inverter of about {ac:.1f} kW AC "
        f"(DC/AC ratio ~1.15) fits well. "
        + ("A single-phase string inverter is typical at this size." if kwp <= 6 else
           "Use a three-phase string inverter, split into several MPPT inputs by roof section."))

    if shade_ratio > 0.12:
        add("warn", "Significant shade on the roof",
            f"About {shade_ratio*100:.0f}% of the roof is shaded or dark. Use module-level power "
            "electronics (optimisers or micro-inverters) and keep modules away from parapets "
            "and tanks, or one shaded module will drag down the whole string.")
    elif shade_ratio > 0.04:
        add("info", "Some shade present",
            f"About {shade_ratio*100:.0f}% of the roof is shaded. String modules by roof area "
            "so shaded and unshaded modules aren't on the same string.")

    if fin.payback_years is None:
        add("warn", "Doesn't pay back within 25 years",
            "At these costs and tariffs the system doesn't recover its cost. Check the tariff "
            "(commercial tariffs are usually higher) or the installed cost per watt.")
    elif fin.payback_years <= 5:
        add("good", "Strong investment case",
            f"Payback in about {fin.payback_years:.1f} years, then roughly "
            f"{inr(fin.lifetime_net_savings)} of net savings over 25 years.")
    elif fin.payback_years <= 8:
        add("good", "Reasonable investment case",
            f"Payback in about {fin.payback_years:.1f} years. Subsidies or a higher tariff "
            "would shorten it.")
    else:
        add("warn", "Long payback",
            f"Payback takes about {fin.payback_years:.1f} years. Look for capital subsidies "
            "and compare installer quotes before committing.")

    if kwp <= 10:
        add("info", "Subsidies and net metering",
            "Residential systems in India may qualify for central or state rooftop subsidies "
            "(for example PM Surya Ghar for homes). Apply for net metering with your DISCOM "
            "before installation; system size is usually capped by your sanctioned load.")
    else:
        add("info", "Net metering and approvals",
            "Commercial and institutional systems usually need DISCOM approval for net or gross "
            "metering, and the cap depends on sanctioned load and state policy.")

    add("info", "Structure and maintenance",
        f"Get a structural check before installing (ballasted racking adds roughly 15-25 kg/m²). "
        f"Clean modules every 2-4 weeks in dusty seasons; dust can cut output by 5-15%. "
        f"Plan a walkway along the {usable_m2:.0f} m² array for cleaning access.")

    if gsd_source == "sample":
        add("warn", "Scale is approximate",
            "The sample images use an estimated scale (from the size of standard water tanks). "
            "For a real quote, enter a measured roof length or the map zoom level.")
    if backend != "mobilesam":
        add("warn", "Fallback segmentation used",
            "The AI model couldn't load, so a colour-based method outlined the roof. Check the "
            "outline in the Roof analysis tab.")
    elif confidence < 0.8:
        add("warn", "Low segmentation confidence",
            f"The model was only {confidence*100:.0f}% confident about this roof outline. Click "
            "nearer the middle of the roof or check the outline.")
    return recs
