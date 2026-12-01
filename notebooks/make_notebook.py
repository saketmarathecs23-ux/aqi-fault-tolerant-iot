"""Builds notebooks/exploration.ipynb (run from the project root: python notebooks/make_notebook.py)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

nb.cells = [
    md("# EDA: AQI in Indian cities (2015-2020)\nMissing values, Bengaluru AQI over time, and the COVID-19 dip."),
    code("""import sys; sys.path.insert(0, "..")
import pandas as pd, matplotlib.pyplot as plt
from src import config
raw = pd.read_csv(config.RAW_CSV, parse_dates=["Date"]).sort_values(["City", "Date"])
raw.shape"""),
    md("## 1. Missing values"),
    code("""miss = raw.drop(columns=["City", "Date"]).isna().mean().mul(100).sort_values()
ax = miss.plot.barh(figsize=(7, 5), title="Missing % per column (all cities)")
ax.set_xlabel("% missing"); plt.tight_layout()
plt.savefig(config.ASSETS_DIR / "eda_missing_all.png", dpi=150); plt.show()"""),
    code("""blr = raw[raw.City == config.CITY]
bm = blr.drop(columns=["City", "Date"]).isna().mean().mul(100).sort_values()
ax = bm.plot.barh(figsize=(7, 5), title="Missing % per column (Bengaluru)")
ax.set_xlabel("% missing"); plt.tight_layout()
plt.savefig(config.ASSETS_DIR / "eda_missing_bengaluru.png", dpi=150); plt.show()"""),
    md("Xylene is 100% missing for Bengaluru and Benzene/Toluene are sparse, so they are dropped. "
       "AQI itself is missing for ~5% of Bengaluru days; those rows are dropped (AQI is the target source)."),
    md("## 2. Bengaluru AQI over time"),
    code("""b = blr.dropna(subset=["AQI"])
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(b.Date, b.AQI, lw=0.6, label="daily AQI")
ax.plot(b.Date, b.AQI.rolling(30, min_periods=10).mean(), lw=2, label="30-day mean")
ax.set_title("Bengaluru AQI"); ax.set_ylabel("AQI"); ax.legend(); plt.tight_layout()
plt.savefig(config.ASSETS_DIR / "eda_bengaluru_aqi.png", dpi=150); plt.show()"""),
    md("## 3. COVID-19 lockdown dip (from 25 Mar 2020)"),
    code("""fig, ax = plt.subplots(figsize=(11, 4))
s = b[b.Date >= "2019-01-01"]
ax.plot(s.Date, s.AQI, lw=0.8)
ax.axvline(pd.Timestamp("2020-03-25"), color="red", ls="--", label="lockdown starts")
ax.set_title("Bengaluru AQI, 2019-2020"); ax.set_ylabel("AQI"); ax.legend(); plt.tight_layout()
plt.savefig(config.ASSETS_DIR / "eda_covid_dip.png", dpi=150); plt.show()
for yr, g in b.groupby(b.Date.dt.year): print(yr, "mean AQI", round(g.AQI.mean(), 1), "rows", len(g))
print("Mar 25-Jun 30 mean AQI by year:")
for yr in range(2015, 2021):
    w = b[(b.Date >= f"{yr}-03-25") & (b.Date <= f"{yr}-06-30")]
    print(yr, round(w.AQI.mean(), 1), len(w))"""),
]
nbf.write(nb, "notebooks/exploration.ipynb")
print("wrote notebooks/exploration.ipynb")
