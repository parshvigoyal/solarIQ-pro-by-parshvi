# ☀️ SolarIQ Pro: AI Rooftop Solar Assessment

Click a roof in a satellite image and SolarIQ Pro measures its usable area, plans a real panel layout, simulates the energy output for that location and builds a 25-year financial case, all in a few seconds.

**Live app:** [solariq-pro.streamlit.app](https://solariq-pro.streamlit.app/)

Built by **Parshvi Goyal** during the AI internship at **AICTE IDEA Lab, LNCT Bhopal**.

---

## What it does

| Step | How |
|---|---|
| **1. Roof segmentation** | [MobileSAM](https://github.com/ChaoningZhang/MobileSAM), a lightweight Segment Anything model, is prompted with the point you click, so it outlines only that roof. If the model can't load, an OpenCV colour flood-fill takes over. |
| **2. Real-world scale** | Pixel areas become m² using the ground sampling distance (metres per pixel), taken from a measured roof length, the map zoom level, or a value you enter. |
| **3. Obstacles and shade** | Pixels whose colour differs strongly from the roof's own median colour (a robust z-score in CIELAB) are flagged: tanks, skylights, equipment, shadows and vegetation. Holes in the roof outline count as obstacles. |
| **4. Usable area** | Roof minus an edge setback and a clearance around every obstacle. |
| **5. Panel layout** | Real-size modules (550 Wp by default) are packed row by row along the roof's long edge, with spacing between rows. Only modules that fit completely are counted. |
| **6. Energy** | [PVGIS](https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis_en) (EU JRC) simulates a 1 kWp system at the location with the optimal tilt and facing. |
| **7. Finance** | 25-year cash flow with tariff escalation, degradation, O&M and inverter replacement: payback, NPV, IRR, LCOE and CO₂ avoided. |
| **8. Recommendations and report** | Advice computed from the roof's own numbers (tilt, inverter size, shade, subsidies), plus a downloadable PDF report, cash-flow CSV and layout image. |

## Accuracy

The test suite (<code>tests/test_core.py</code>) checks the pipeline against synthetic roofs with known dimensions:

- Roof area within **3%** of the truth, and outline overlap (IoU) above **0.95**, for both MobileSAM and the fallback.
- Setback and scale calibration (known roof length) reproduce the expected areas within 4%.
- Panel packing, PVGIS parsing and the financial model are checked against hand-calculated results.

On real images the biggest source of error is the **scale**. A measured roof length gives the most reliable numbers. Images should be straight down (nadir). The sample LNCT images use a scale estimated from the size of standard 1,000 L water tanks (~1.1 m across).

## What changed in v2

The first version merged every segment SAM found (ground, trees, roads) into the "roof", used a fixed 0.0016 m² per pixel whatever the zoom, mixed three different energy formulas, and showed the same fixed recommendation text for every roof. v2 rebuilds the pipeline:

- Point-prompted segmentation of one roof, using MobileSAM (40 MB, about 1 second on CPU) instead of SAM ViT-B (375 MB, downloaded from Google Drive).
- Real-world scale, adaptive obstacle detection, setbacks, clearances and an actual module layout.
- PVGIS PVcalc with optimal angles, and one consistent energy and finance model.
- A new interface with click-to-select, interactive charts, recommendations and a PDF report.
- Unit tests. Unused modules (GPT-2, dummy analysers) removed.

## Run locally

~~~bash
git clone https://github.com/parshvigoyal/solarIQ-pro-by-parshvi.git
cd solarIQ-pro-by-parshvi
pip install -r requirements.txt
streamlit run app.py
~~~

The MobileSAM weights (40 MB) download automatically the first time the app starts. Run the tests with <code>pip install pytest && pytest -q</code>.

## Project structure

~~~
app.py                 Streamlit interface
solariq/vision.py      segmentation, obstacles, usable area, visualisations
solariq/layout.py      module packing
solariq/energy.py      PVGIS client
solariq/finance.py     25-year cash-flow model
solariq/advisor.py     suitability score and recommendations
solariq/report.py      PDF report
tests/test_core.py     accuracy and unit tests
~~~

## Tech stack

Python · Streamlit · PyTorch · MobileSAM (Segment Anything) · OpenCV · NumPy · Plotly · PVGIS API · fpdf2

## Disclaimer

SolarIQ Pro is a screening tool, not a design or a quote. Confirm roof dimensions, structure, shading and local regulations with a qualified installer before investing.
