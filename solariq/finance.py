"""25-year rooftop solar cash-flow model."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class FinanceInputs:
    kwp: float
    specific_yield: float            # kWh/kWp/yr (year 1, AC)
    tariff: float                    # ₹/kWh in year 1
    cost_per_w: float                # ₹/Wp installed
    subsidy: float = 0.0             # ₹ one-off
    tariff_escalation: float = 0.03  # per year
    degradation: float = 0.005       # per year
    om_pct: float = 0.01             # annual O&M as share of gross capex
    om_escalation: float = 0.03
    inverter_replacement_pct: float = 0.10  # share of gross capex
    inverter_year: int = 12
    discount_rate: float = 0.08
    years: int = 25
    emission_factor: float = 0.71    # kg CO2 per kWh of grid electricity


@dataclass
class FinanceResult:
    gross_capex: float
    net_capex: float
    year1_energy: float
    year1_savings: float
    lifetime_energy: float
    lifetime_net_savings: float
    payback_years: float | None
    simple_payback: float | None
    npv: float
    irr: float | None
    lcoe: float | None
    co2_tonnes: float
    table: list = field(default_factory=list)


def _irr(flows, lo=-0.99, hi=1.5, tol=1e-7):
    def npv(r):
        return sum(f / (1 + r) ** t for t, f in enumerate(flows))
    f_lo, f_hi = npv(lo), npv(hi)
    if f_lo * f_hi > 0:
        return None
    for _ in range(200):
        mid = (lo + hi) / 2
        f_mid = npv(mid)
        if abs(f_mid) < tol:
            return mid
        if f_lo * f_mid < 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return (lo + hi) / 2


def run_finance(p: FinanceInputs) -> FinanceResult:
    gross = p.kwp * 1000 * p.cost_per_w
    net = max(0.0, gross - p.subsidy)
    flows = [-net]
    cumulative = -net
    payback = None
    rows = []
    pv_costs = net
    pv_energy = 0.0
    total_energy = 0.0
    for y in range(1, p.years + 1):
        energy = p.kwp * p.specific_yield * (1 - p.degradation) ** (y - 1)
        tariff = p.tariff * (1 + p.tariff_escalation) ** (y - 1)
        savings = energy * tariff
        om = gross * p.om_pct * (1 + p.om_escalation) ** (y - 1)
        replace = gross * p.inverter_replacement_pct if y == p.inverter_year else 0.0
        cash = savings - om - replace
        prev = cumulative
        cumulative += cash
        if payback is None and cumulative >= 0 and cash > 0:
            payback = (y - 1) + (-prev / cash)
        flows.append(cash)
        disc = (1 + p.discount_rate) ** y
        pv_costs += (om + replace) / disc
        pv_energy += energy / disc
        total_energy += energy
        rows.append({
            "Year": y, "Energy (kWh)": energy, "Tariff (₹/kWh)": tariff,
            "Savings (₹)": savings, "O&M + replacements (₹)": om + replace,
            "Net cash flow (₹)": cash, "Cumulative (₹)": cumulative,
        })
    npv = sum(f / (1 + p.discount_rate) ** t for t, f in enumerate(flows))
    y1_sav = rows[0]["Savings (₹)"] if rows else 0.0
    y1_net = rows[0]["Net cash flow (₹)"] if rows else 0.0
    return FinanceResult(
        gross_capex=gross, net_capex=net,
        year1_energy=rows[0]["Energy (kWh)"] if rows else 0.0,
        year1_savings=y1_sav,
        lifetime_energy=total_energy,
        lifetime_net_savings=cumulative,
        payback_years=payback,
        simple_payback=(net / y1_net) if y1_net > 0 else None,
        npv=npv, irr=_irr(flows) if net > 0 else None,
        lcoe=(pv_costs / pv_energy) if pv_energy > 0 else None,
        co2_tonnes=total_energy * p.emission_factor / 1000,
        table=rows,
    )
