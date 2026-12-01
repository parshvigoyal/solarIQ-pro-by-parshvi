"""PDF report generation (fpdf2)."""

from __future__ import annotations

import io
from datetime import date

import numpy as np
from fpdf import FPDF
from PIL import Image


def _latin(text: str) -> str:
    """Core PDF fonts are Latin-1 only."""
    return (str(text).replace("₹", "Rs ").replace("—", "-").replace("–", "-")
            .replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
            .replace("≈", "~").replace("×", "x").replace("→", "->")
            .encode("latin-1", "replace").decode("latin-1"))


def _img_bytes(arr: np.ndarray) -> io.BytesIO:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=85)
    buf.seek(0)
    return buf


def build_pdf(*, title: str, location: str, kpis: list[tuple[str, str]],
              images: list[tuple[str, np.ndarray]], assumptions: list[tuple[str, str]],
              recs: list[dict], cashflow: list[dict]) -> bytes:
    pdf = FPDF(unit="mm", format="A4")
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_page()

    pdf.set_fill_color(11, 17, 32)
    pdf.rect(0, 0, 210, 32, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_xy(12, 9)
    pdf.cell(0, 8, _latin(title))
    pdf.set_font("Helvetica", "", 10)
    pdf.set_xy(12, 19)
    pdf.cell(0, 6, _latin(f"{location}   |   Generated {date.today():%d %b %Y}   |   SolarIQ Pro"))
    pdf.set_text_color(20, 20, 20)
    pdf.set_y(40)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 7, "Key results", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    col = 93
    for i, (k, v) in enumerate(kpis):
        x = 12 + (i % 2) * col
        if i % 2 == 0 and i > 0:
            pdf.ln(7)
        pdf.set_x(x)
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(90, 90, 90)
        pdf.cell(48, 7, _latin(k))
        pdf.set_font("Helvetica", "B", 10)
        pdf.set_text_color(20, 20, 20)
        pdf.cell(col - 48, 7, _latin(v))
    pdf.ln(11)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 7, "Roof analysis", new_x="LMARGIN", new_y="NEXT")
    w = 91
    y0 = pdf.get_y()
    for i, (cap, arr) in enumerate(images[:4]):
        h = w * arr.shape[0] / arr.shape[1]
        h = min(h, 60)
        ww = h * arr.shape[1] / arr.shape[0]
        x = 12 + (i % 2) * (w + 4)
        y = y0 + (i // 2) * 70
        if y + h + 8 > 282:
            pdf.add_page()
            y0, y = 15, 15
        pdf.image(_img_bytes(arr), x=x, y=y, w=ww, h=h)
        pdf.set_xy(x, y + h + 1)
        pdf.set_font("Helvetica", "", 8)
        pdf.cell(w, 4, _latin(cap))
    pdf.set_y(y0 + 140)

    pdf.add_page()
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 7, "Recommendations", new_x="LMARGIN", new_y="NEXT")
    for r in recs:
        pdf.set_font("Helvetica", "B", 10)
        pdf.multi_cell(0, 5, _latin(r["title"]), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9)
        pdf.multi_cell(0, 4.6, _latin(r["body"]), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)

    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 7, "Assumptions", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    for k, v in assumptions:
        pdf.cell(80, 5, _latin(k))
        pdf.cell(0, 5, _latin(v), new_x="LMARGIN", new_y="NEXT")

    pdf.add_page()
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 7, "25-year cash flow", new_x="LMARGIN", new_y="NEXT")
    heads = ["Year", "Energy kWh", "Tariff Rs/kWh", "Savings Rs", "Costs Rs", "Net Rs", "Cumulative Rs"]
    widths = [12, 26, 26, 30, 28, 30, 34]
    pdf.set_font("Helvetica", "B", 8)
    pdf.set_fill_color(230, 236, 245)
    for hname, wd in zip(heads, widths):
        pdf.cell(wd, 6, hname, border=0, fill=True, align="R")
    pdf.ln()
    pdf.set_font("Helvetica", "", 8)
    for r in cashflow:
        vals = [f"{r['Year']}", f"{r['Energy (kWh)']:,.0f}", f"{r['Tariff (₹/kWh)']:.2f}",
                f"{r['Savings (₹)']:,.0f}", f"{r['O&M + replacements (₹)']:,.0f}",
                f"{r['Net cash flow (₹)']:,.0f}", f"{r['Cumulative (₹)']:,.0f}"]
        for v, wd in zip(vals, widths):
            pdf.cell(wd, 5, v, align="R")
        pdf.ln()

    pdf.ln(4)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(100, 100, 100)
    pdf.multi_cell(0, 4, _latin(
        "This is a screening estimate from aerial imagery, PVGIS solar data and the assumptions "
        "above. It is not a design or a quote. Confirm roof dimensions, structure, shading and "
        "local regulations with a qualified installer before investing."))
    return bytes(pdf.output())
