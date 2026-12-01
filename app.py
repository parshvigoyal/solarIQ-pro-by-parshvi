"""SolarIQ Pro: AI rooftop solar assessment from a satellite image.

Run locally:  streamlit run app.py
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw
from streamlit_image_coordinates import streamlit_image_coordinates

from solariq.advisor import inr, recommendations, suitability
from solariq.energy import MONTHS, facing_text, fallback_resource, fetch_pvgis
from solariq.finance import FinanceInputs, run_finance
from solariq.layout import pack_panels
from solariq.report import build_pdf
from solariq.vision import (RoofSegmenter, analyze_roof, gsd_from_zoom, render_layout,
                            render_obstacles, render_roof, render_usable)

ROOT = Path(__file__).resolve().parent
SAMPLES = {
    "CV Raman building, LNCT Bhopal": ("CV Raman.png", (340, 330)),
    "IT building, LNCT Bhopal": ("IT BUILDING LNCT.png", (400, 75)),
    "Hostel block, LNCT Bhopal": ("Hostel LNCT.png", (380, 100)),
}
SAMPLE_GSD = 0.045  # m/px, calibrated from standard 1,000 L water tanks (~1.1 m across)

st.set_page_config(page_title="SolarIQ Pro · AI Rooftop Solar", page_icon="☀️", layout="wide")

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stText { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 1.6rem; max-width: 1280px; }
.hero { border: 1px solid #1F2937; border-radius: 18px; padding: 26px 30px; margin-bottom: 18px;
        background: radial-gradient(circle at 85% 0%, rgba(52,211,153,.18), transparent 45%),
                    radial-gradient(circle at 0% 100%, rgba(59,130,246,.16), transparent 45%), #0F172A; }
.hero h1 { font-size: 2.1rem; font-weight: 700; margin: 0 0 4px 0; letter-spacing: -.02em; }
.hero p  { color: #9CA3AF; font-size: 1.02rem; margin: 0; }
.chips { margin-top: 14px; display: flex; flex-wrap: wrap; gap: 8px; }
.chip { font-size: .78rem; color: #A7F3D0; border: 1px solid rgba(52,211,153,.35);
        background: rgba(52,211,153,.08); padding: 3px 10px; border-radius: 999px; }
.step { font-size: .78rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase;
        color: #34D399; margin: 6px 0 2px 0; }
.kpi { background: #111827; border: 1px solid #1F2937; border-radius: 14px; padding: 14px 16px; height: 100%; }
.kpi .l { color: #9CA3AF; font-size: .78rem; }
.kpi .v { font-size: 1.45rem; font-weight: 700; margin-top: 2px; color: #F9FAFB; }
.kpi .s { color: #6B7280; font-size: .75rem; margin-top: 2px; }
.score { border-radius: 14px; padding: 14px 16px; height: 100%;
         background: linear-gradient(135deg, rgba(52,211,153,.18), rgba(59,130,246,.12));
         border: 1px solid rgba(52,211,153,.35); }
.score .v { font-size: 2rem; font-weight: 700; color: #ECFDF5; }
.rec { border: 1px solid #1F2937; border-left: 4px solid #60A5FA; border-radius: 0 12px 12px 0;
       background: #0F172A; padding: 12px 16px; margin-bottom: 10px; }
.rec.good { border-left-color: #34D399; } .rec.warn { border-left-color: #FBBF24; }
.rec b { color: #F3F4F6; } .rec div { color: #C9CED6; font-size: .93rem; margin-top: 3px; }
.cap { color: #9CA3AF; font-size: .82rem; margin-top: -6px; }
.footer { color: #6B7280; font-size: .82rem; text-align: center; margin-top: 28px; }
.footer a { color: #9CA3AF; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the MobileSAM roof model (first run only)…")
def get_segmenter() -> RoofSegmenter:
    return RoofSegmenter()


@st.cache_data(ttl=7 * 24 * 3600, show_spinner=False)
def get_resource(lat: float, lon: float, loss: float):
    return fetch_pvgis(lat, lon, loss)


@st.cache_data(show_spinner=False, max_entries=20)
def run_analysis(img_bytes: bytes, point, gsd, setback, clearance, sensitivity, known_len):
    img = np.array(Image.open(io.BytesIO(img_bytes)).convert("RGB"))
    return analyze_roof(img, point, gsd, get_segmenter(), setback_m=setback, clearance_m=clearance,
                        sensitivity=sensitivity, known_length_m=known_len)


def kpi(col, label, value, sub=""):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div>'
                 f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


PLOT = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, sans-serif", color="#D1D5DB"), margin=dict(l=10, r=10, t=40, b=10))

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📍 Location")
    lat = st.number_input("Latitude", value=23.2599, format="%.5f", min_value=-60.0, max_value=70.0)
    lon = st.number_input("Longitude", value=77.4126, format="%.5f", min_value=-180.0, max_value=180.0)

    st.markdown("### 💰 Economics")
    tariff = st.number_input("Electricity tariff (₹/kWh)", value=8.0, min_value=0.5, step=0.25)
    cost_w = st.number_input("Installed cost (₹ per Wp)", value=50.0, min_value=10.0, step=1.0,
                             help="Typical Indian rooftop systems: ₹45-65/Wp including inverter and installation.")
    subsidy = st.number_input("Subsidy / incentive (₹)", value=0.0, min_value=0.0, step=5000.0)

    with st.expander("🔧 Module & layout"):
        panel_wp = st.number_input("Module power (Wp)", value=550, min_value=100, max_value=800, step=5)
        p_long = st.number_input("Module length (m)", value=2.278, min_value=1.0, max_value=3.0, step=0.01)
        p_short = st.number_input("Module width (m)", value=1.134, min_value=0.5, max_value=1.6, step=0.01)
        setback = st.slider("Edge setback (m)", 0.0, 2.0, 0.6, 0.1,
                            help="Clear strip kept along the roof edge for safety and access.")
        clearance = st.slider("Clearance around obstacles (m)", 0.0, 1.5, 0.3, 0.1)
        row_gap = st.slider("Gap between rows (m)", 0.0, 2.0, 0.6, 0.1,
                            help="Spacing between rows of tilted modules to limit self-shading.")
        sensitivity = st.slider("Obstacle sensitivity", 2.5, 6.0, 4.0, 0.25,
                                help="Lower = flags more small marks as obstacles. Higher = only strong contrasts.")

    with st.expander("📈 Advanced assumptions"):
        loss = st.slider("System losses (%)", 5.0, 25.0, 14.0, 0.5,
                         help="Wiring, inverter, soiling and mismatch losses used by PVGIS.")
        esc = st.slider("Tariff escalation (%/yr)", 0.0, 8.0, 3.0, 0.5) / 100
        deg = st.slider("Module degradation (%/yr)", 0.0, 1.5, 0.5, 0.1) / 100
        om = st.slider("O&M (% of capex/yr)", 0.0, 3.0, 1.0, 0.25) / 100
        inv = st.slider("Inverter replacement, year 12 (% of capex)", 0.0, 25.0, 10.0, 1.0) / 100
        disc = st.slider("Discount rate (%)", 2.0, 15.0, 8.0, 0.5) / 100
        ef = st.number_input("Grid emission factor (kg CO₂/kWh)", value=0.71, min_value=0.0, step=0.01)
        manual_yield = st.number_input("Fallback yield if PVGIS is offline (kWh/kWp/yr)",
                                       value=1450, min_value=500, max_value=2400, step=10)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown("""
<div class="hero">
  <h1>☀️ SolarIQ Pro</h1>
  <p>Click a roof in a satellite image and get its usable area, a real panel layout, energy output and a 25-year financial case.</p>
  <div class="chips">
    <span class="chip">MobileSAM segmentation</span><span class="chip">Obstacle &amp; shade detection</span>
    <span class="chip">Panel layout</span><span class="chip">PVGIS solar data</span>
    <span class="chip">25-year cash flow</span><span class="chip">PDF report</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Step 1 - image
# ---------------------------------------------------------------------------
left, right = st.columns([1, 1.55], gap="large")
with left:
    st.markdown('<div class="step">Step 1 · Choose an image</div>', unsafe_allow_html=True)
    source = st.radio("Image source", list(SAMPLES) + ["Upload my own"], label_visibility="collapsed")
    is_sample = source != "Upload my own"
    if is_sample:
        fname, default_pt = SAMPLES[source]
        img_bytes = (ROOT / fname).read_bytes()
    else:
        up = st.file_uploader("Top-down satellite or drone image", type=["png", "jpg", "jpeg", "webp"])
        if up is None:
            st.info("Upload a straight-down (nadir) image of a roof, e.g. a Google Maps satellite screenshot.")
            st.stop()
        img_bytes = up.getvalue()
        default_pt = None

    pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    W, H = pil.size
    if default_pt is None:
        default_pt = (W // 2, H // 2)

    st.markdown('<div class="step">Step 2 · Set the scale</div>', unsafe_allow_html=True)
    methods = (["Sample calibration"] if is_sample else []) + \
              ["Measured roof length", "Map zoom level", "Metres per pixel"]
    method = st.selectbox("How do you know the image scale?", methods,
                          help="Area in m² needs to know how many metres one pixel covers.")
    known_len = None
    gsd = SAMPLE_GSD
    if method == "Sample calibration":
        st.caption(f"≈ {SAMPLE_GSD} m per pixel, estimated from the 1,000 L water tanks (~1.1 m wide) on these roofs.")
    elif method == "Measured roof length":
        known_len = st.number_input("Length of the roof's longest side (m)", value=30.0, min_value=1.0, step=0.5,
                                    help="Measure it on site, from a plan, or with Google Maps' 'Measure distance' tool.")
        gsd = 0.05
    elif method == "Map zoom level":
        c1, c2 = st.columns(2)
        zoom = c1.number_input("Zoom level", value=20.0, min_value=15.0, max_value=23.0, step=1.0)
        dpr = c2.selectbox("Screen scaling", [1.0, 1.25, 1.5, 2.0], index=0,
                           help="Use 2.0 for screenshots from Retina/high-DPI screens.")
        gsd = gsd_from_zoom(zoom, lat, dpr)
        st.caption(f"≈ {gsd:.3f} m per pixel at this latitude.")
    else:
        gsd = st.number_input("Metres per pixel", value=0.05, min_value=0.005, max_value=2.0,
                              step=0.005, format="%.3f")

with right:
    st.markdown('<div class="step">Step 3 · Click on the roof to analyse</div>', unsafe_allow_html=True)
    key = f"pt::{source}::{hash(img_bytes)}"
    if key not in st.session_state:
        st.session_state[key] = default_pt
    px, py = st.session_state[key]
    disp_w = min(760, W)
    ratio = disp_w / W
    marked = pil.copy()
    d = ImageDraw.Draw(marked)
    r = max(6, int(8 / ratio))
    d.ellipse([px - r, py - r, px + r, py + r], fill=(52, 211, 153), outline=(255, 255, 255), width=max(2, int(2 / ratio)))
    click = streamlit_image_coordinates(marked, width=disp_w, key=f"click::{key}")
    if click is not None:
        new = (int(click["x"] / ratio), int(click["y"] / ratio))
        if new != st.session_state[key]:
            st.session_state[key] = new
            st.rerun()
    st.markdown('<div class="cap">The green dot marks the roof being analysed. Click anywhere on another roof to switch.</div>',
                unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
with st.spinner("Segmenting the roof and planning the panel layout…"):
    res = run_analysis(img_bytes, st.session_state[key], gsd, setback, clearance, sensitivity, known_len)
    layout = pack_panels(res.usable, res.gsd, res.orientation_deg, p_long, p_short, row_gap)

kwp = layout.count * panel_wp / 1000
pvgis_error = None
try:
    resource = get_resource(round(lat, 4), round(lon, 4), loss)
except Exception as exc:
    pvgis_error = str(exc)
    resource = fallback_resource(manual_yield, lat)

fin = run_finance(FinanceInputs(
    kwp=kwp, specific_yield=resource.specific_yield, tariff=tariff, cost_per_w=cost_w, subsidy=subsidy,
    tariff_escalation=esc, degradation=deg, om_pct=om, inverter_replacement_pct=inv,
    discount_rate=disc, emission_factor=ef))
s = res.stats
score, grade = suitability(s["usable_ratio"], resource.specific_yield, fin.payback_years, s["shade_ratio"])
recs = recommendations(kwp=kwp, panels=layout.count, panel_wp=panel_wp, usable_m2=s["usable_m2"],
                       footprint_m2=s["footprint_m2"], shade_ratio=s["shade_ratio"], res=resource, fin=fin,
                       lat=lat, gsd_source="sample" if method == "Sample calibration" else "user",
                       backend=res.backend, confidence=res.confidence)

st.markdown("")
st.markdown("## Results")
if pvgis_error:
    st.warning(f"Couldn't reach the PVGIS solar database just now, so the fallback yield of "
               f"{manual_yield} kWh/kWp/yr is used. Reload the page to try again.")
if res.backend != "mobilesam":
    st.warning("The AI model isn't available, so the roof was outlined with a colour-based fallback.")

c = st.columns([1.15, 1, 1, 1])
c[0].markdown(f'<div class="score"><div class="l" style="color:#A7F3D0;font-size:.78rem">Solar suitability</div>'
              f'<div class="v">{score}<span style="font-size:1rem;color:#9CA3AF"> / 100</span></div>'
              f'<div class="s" style="color:#D1FAE5">{grade}</div></div>', unsafe_allow_html=True)
kpi(c[1], "Usable roof area", f"{s['usable_m2']:,.0f} m²", f"of {s['footprint_m2']:,.0f} m² roof ({s['usable_ratio']*100:.0f}%)")
kpi(c[2], "System size", f"{kwp:,.1f} kWp", f"{layout.count} × {panel_wp} Wp modules")
kpi(c[3], "Year-1 generation", f"{fin.year1_energy:,.0f} kWh", f"{resource.specific_yield:,.0f} kWh per kWp")
st.markdown("")
c = st.columns(4)
kpi(c[0], "Payback", f"{fin.payback_years:.1f} yrs" if fin.payback_years else "> 25 yrs",
    f"on {inr(fin.net_capex)} net cost")
kpi(c[1], "25-year net savings", inr(fin.lifetime_net_savings), f"NPV {inr(fin.npv)} at {disc*100:.0f}%")
kpi(c[2], "Cost of solar power", f"₹{fin.lcoe:.2f}/kWh" if fin.lcoe else "-", f"vs grid ₹{tariff:.2f}/kWh today")
kpi(c[3], "CO₂ avoided", f"{fin.co2_tonnes:,.0f} t", "over 25 years")
st.markdown("")

tabs = st.tabs(["🏠 Roof analysis", "☀️ Energy", "💰 Financials", "🧭 Recommendations", "📄 Report", "ℹ️ How it works"])

img_roof = render_roof(res)
img_obs = render_obstacles(res)
img_use = render_usable(res)
img_lay = render_layout(res, layout.polygons)

with tabs[0]:
    a, b = st.columns(2)
    a.image(img_roof, use_container_width=True)
    a.markdown(f'<div class="cap">1 · Roof outline from {"MobileSAM" if res.backend == "mobilesam" else "colour fallback"}'
               f'{f" (confidence {res.confidence*100:.0f}%)" if res.backend == "mobilesam" else ""}: '
               f'{s["footprint_m2"]:,.0f} m², longest side {s["roof_length_m"]:.1f} m</div>', unsafe_allow_html=True)
    b.image(img_obs, use_container_width=True)
    b.markdown(f'<div class="cap">2 · <span style="color:#F43F5E">Obstacles</span> {s["keepout_m2"]:,.0f} m² incl. clearance, '
               f'<span style="color:#FACC15">edge setback</span> {s["setback_m2"]:,.0f} m²</div>', unsafe_allow_html=True)
    a, b = st.columns(2)
    a.image(img_use, use_container_width=True)
    a.markdown(f'<div class="cap">3 · Usable area: {s["usable_m2"]:,.0f} m² ({s["usable_ratio"]*100:.0f}% of the roof)</div>',
               unsafe_allow_html=True)
    b.image(img_lay, use_container_width=True)
    b.markdown(f'<div class="cap">4 · Layout: {layout.count} modules, {layout.orientation}, rows aligned to the roof '
               f'({res.orientation_deg:+.0f}°), {row_gap:.1f} m between rows</div>', unsafe_allow_html=True)

    fig = go.Figure(go.Bar(
        x=[s["footprint_m2"], s["setback_m2"], s["keepout_m2"], s["usable_m2"], layout.count * p_long * p_short],
        y=["Roof footprint", "Edge setback", "Obstacles + clearance", "Usable area", "Module area"],
        orientation="h", marker_color=["#38BDF8", "#FACC15", "#F43F5E", "#34D399", "#3B82F6"],
        text=[f"{v:,.0f} m²" for v in [s["footprint_m2"], s["setback_m2"], s["keepout_m2"], s["usable_m2"],
                                       layout.count * p_long * p_short]], textposition="auto"))
    fig.update_layout(**PLOT, height=260, title="Where the roof area goes", yaxis=dict(autorange="reversed"),
                      xaxis_title="m²")
    st.plotly_chart(fig, use_container_width=True)

with tabs[1]:
    a, b = st.columns([1.7, 1])
    monthly_kwh = [m * kwp for m in resource.monthly_yield]
    fig = go.Figure(go.Bar(x=MONTHS, y=monthly_kwh, marker_color="#FBBF24",
                           hovertemplate="%{x}: %{y:,.0f} kWh<extra></extra>"))
    fig.update_layout(**PLOT, height=360, title=f"Monthly generation for {kwp:.1f} kWp", yaxis_title="kWh")
    a.plotly_chart(fig, use_container_width=True)
    with b:
        st.markdown("#### Solar resource")
        st.markdown(f"""
| | |
|---|---|
| Specific yield | **{resource.specific_yield:,.0f} kWh/kWp/yr** |
| Best tilt | **{resource.tilt_deg:.0f}°** |
| Best facing | **{facing_text(resource.azimuth_deg, lat)}** |
| Irradiation on panels | **{f"{resource.irradiation:,.0f} kWh/m²/yr" if resource.irradiation else "-"}** |
| System losses | {loss:.1f}% |
| Data source | {resource.source}{f" · {resource.database}" if resource.database else ""} |
""")
        if resource.note:
            st.caption(resource.note)

with tabs[2]:
    yrs = [0] + [r["Year"] for r in fin.table]
    cum = [(-fin.net_capex) / 1e5] + [r["Cumulative (₹)"] / 1e5 for r in fin.table]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=yrs[1:], y=[r["Net cash flow (₹)"] / 1e5 for r in fin.table], name="Yearly net cash flow",
                         marker_color="rgba(52,211,153,.45)"))
    fig.add_trace(go.Scatter(x=yrs, y=cum, name="Cumulative position", mode="lines+markers",
                             line=dict(color="#60A5FA", width=3)))
    fig.add_hline(y=0, line_color="#6B7280", line_dash="dot")
    if fin.payback_years:
        fig.add_vline(x=fin.payback_years, line_color="#FBBF24", line_dash="dash",
                      annotation_text=f"Payback {fin.payback_years:.1f} yrs", annotation_font_color="#FBBF24")
    fig.update_layout(**PLOT, height=400, title="25-year cash flow", xaxis_title="Year", yaxis_title="₹ lakh",
                      legend=dict(orientation="h", y=1.08, x=0))
    st.plotly_chart(fig, use_container_width=True)
    c = st.columns(4)
    kpi(c[0], "Gross system cost", inr(fin.gross_capex), f"₹{cost_w:.0f}/Wp × {kwp:.1f} kWp")
    kpi(c[1], "Year-1 savings", inr(fin.year1_savings), f"at ₹{tariff:.2f}/kWh")
    kpi(c[2], "IRR", f"{fin.irr*100:.1f}%" if fin.irr is not None else "-", "project return")
    kpi(c[3], "Simple payback", f"{fin.simple_payback:.1f} yrs" if fin.simple_payback else "-", "no escalation")
    with st.expander("Year-by-year table"):
        st.dataframe([{k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()} for r in fin.table],
                     use_container_width=True, hide_index=True)

with tabs[3]:
    for rc in recs:
        st.markdown(f'<div class="rec {rc["kind"]}"><b>{rc["title"]}</b><div>{rc["body"]}</div></div>',
                    unsafe_allow_html=True)

with tabs[4]:
    kpis = [("Suitability", f"{score}/100 ({grade})"), ("Usable area", f"{s['usable_m2']:,.0f} m²"),
            ("Roof footprint", f"{s['footprint_m2']:,.0f} m²"), ("Modules", f"{layout.count} x {panel_wp} Wp"),
            ("System size", f"{kwp:.1f} kWp"), ("Year-1 energy", f"{fin.year1_energy:,.0f} kWh"),
            ("Net cost", inr(fin.net_capex)), ("Payback", f"{fin.payback_years:.1f} years" if fin.payback_years else "> 25 years"),
            ("25-yr net savings", inr(fin.lifetime_net_savings)), ("CO2 avoided", f"{fin.co2_tonnes:,.0f} t")]
    assumptions = [("Location", f"{lat:.4f}, {lon:.4f}"), ("Scale", f"{res.gsd:.3f} m/pixel ({method})"),
                   ("Specific yield", f"{resource.specific_yield:,.0f} kWh/kWp/yr ({resource.source})"),
                   ("Tariff / escalation", f"Rs {tariff:.2f}/kWh, {esc*100:.1f}%/yr"),
                   ("Installed cost / subsidy", f"Rs {cost_w:.0f}/Wp, Rs {subsidy:,.0f}"),
                   ("Degradation / O&M", f"{deg*100:.1f}%/yr, {om*100:.2f}% of capex/yr"),
                   ("Setback / clearance / row gap", f"{setback:.1f} m / {clearance:.1f} m / {row_gap:.1f} m"),
                   ("Module", f"{panel_wp} Wp, {p_long:.3f} x {p_short:.3f} m")]
    pdf = build_pdf(title="Rooftop Solar Assessment", location=source if is_sample else f"{lat:.4f}, {lon:.4f}",
                    kpis=kpis, images=[("Roof outline", img_roof), ("Obstacles and setback", img_obs),
                                       ("Usable area", img_use), ("Module layout", img_lay)],
                    assumptions=assumptions, recs=recs, cashflow=fin.table)
    st.markdown("#### Download your assessment")
    a, b, c3 = st.columns(3)
    a.download_button("📄 PDF report", pdf, "solariq_report.pdf", "application/pdf", use_container_width=True)
    csv = "\n".join([",".join(fin.table[0].keys())] + [",".join(f"{v:.2f}" if isinstance(v, float) else str(v)
                                                                  for v in r.values()) for r in fin.table])
    b.download_button("📊 Cash flow (CSV)", csv, "solariq_cashflow.csv", "text/csv", use_container_width=True)
    buf = io.BytesIO()
    Image.fromarray(img_lay).save(buf, format="PNG")
    c3.download_button("🖼️ Panel layout (PNG)", buf.getvalue(), "solariq_layout.png", "image/png",
                       use_container_width=True)

with tabs[5]:
    st.markdown("""
#### Pipeline
1. **Roof segmentation.** [MobileSAM](https://github.com/ChaoningZhang/MobileSAM), a lightweight version of Meta's
   Segment Anything, is prompted with the point you click, so it outlines only that roof. If the model
   can't load, a colour flood-fill is used instead.
2. **Real-world scale.** Every area is converted to m² using the ground sampling distance (metres per pixel),
   from a measured roof length, the map zoom level, or a value you enter.
3. **Obstacles and shade.** Pixels whose colour differs strongly from the roof's own median colour
   (a robust z-score in CIELAB space) are flagged: tanks, skylights, equipment, shadows and vegetation.
   Holes in the roof outline count as obstacles too.
4. **Usable area.** The roof minus an edge setback and a clearance around every obstacle.
5. **Panel layout.** Real-size modules are packed row by row along the roof's long edge, with spacing between
   rows. Only modules that fit completely inside the usable area are counted.
6. **Energy.** [PVGIS](https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis_en)
   (EU Joint Research Centre) simulates a 1 kWp system at your location with the optimal tilt and facing,
   using satellite irradiance and temperature data.
7. **Finance.** A 25-year cash flow with tariff escalation, module degradation, O&M and an inverter
   replacement gives payback, NPV, IRR and the levelised cost of electricity.

#### Accuracy
- On synthetic test roofs with known dimensions, the measured roof area is within **3%** of the truth
  and the outline overlaps the true roof by more than 95% (IoU), for both the AI model and the fallback.
- The biggest source of error on real images is **scale**. A measured roof length gives the most reliable result.
- Images should be straight down (nadir). Tilted views, heavy shadows or very low resolution reduce accuracy.

This is a screening tool, not a design or a quote. Confirm everything with a qualified installer.
""")

st.markdown("""
<div class="footer">Built by <b>Parshvi Goyal</b> ·
<a href="https://github.com/parshvigoyal/solarIQ-pro-by-parshvi">GitHub</a> ·
<a href="https://parshvigoyal.github.io/parshvi-portfolio/">Portfolio</a></div>
""", unsafe_allow_html=True)
