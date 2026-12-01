"""CPCB (India) Air Quality Index from pollutant concentrations.

The AQI is the HIGHEST sub-index over the pollutants. Each pollutant has its own table of bands; inside a band the
sub-index grows linearly with the concentration. Units: ug/m3 for everything except CO, which is in mg/m3.
(PM and NO2, SO2, NH3: 24-hour averages; CO and O3: 8-hour; the dataset gives one daily value for each.)
Tables: CPCB, "National Air Quality Index" (2014). Each row is (conc_lo, conc_hi, index_lo, index_hi).

Used by the edge node in two places: the PM2.5 cross-check (one pollutant) and the full-AQI check (all of them).
"""
import math

BREAKPOINTS = {
    "PM2.5": [(0, 30, 0, 50), (30, 60, 50, 100), (60, 90, 100, 200), (90, 120, 200, 300), (120, 250, 300, 400),
              (250, 500, 400, 500)],
    "PM10": [(0, 50, 0, 50), (50, 100, 50, 100), (100, 250, 100, 200), (250, 350, 200, 300), (350, 430, 300, 400),
             (430, 600, 400, 500)],
    "NO2": [(0, 40, 0, 50), (40, 80, 50, 100), (80, 180, 100, 200), (180, 280, 200, 300), (280, 400, 300, 400),
            (400, 800, 400, 500)],
    "O3": [(0, 50, 0, 50), (50, 100, 50, 100), (100, 168, 100, 200), (168, 208, 200, 300), (208, 748, 300, 400),
           (748, 1000, 400, 500)],
    "CO": [(0, 1, 0, 50), (1, 2, 50, 100), (2, 10, 100, 200), (10, 17, 200, 300), (17, 34, 300, 400),
           (34, 50, 400, 500)],
    "SO2": [(0, 40, 0, 50), (40, 80, 50, 100), (80, 380, 100, 200), (380, 800, 200, 300), (800, 1600, 300, 400),
            (1600, 2400, 400, 500)],
    "NH3": [(0, 200, 0, 50), (200, 400, 50, 100), (400, 800, 100, 200), (800, 1200, 200, 300), (1200, 1800, 300, 400),
            (1800, 2400, 400, 500)],
}
MIN_POLLUTANTS = 3                    # CPCB: an AQI needs at least 3 pollutants, one of them a particulate
PARTICULATES = ("PM2.5", "PM10")


def subindex(field, conc):
    """Sub-index of one pollutant (linear inside its band, capped at 500). NaN in -> NaN out."""
    if conc is None or math.isnan(conc):
        return math.nan
    for c_lo, c_hi, i_lo, i_hi in BREAKPOINTS[field]:
        if conc <= c_hi:
            return i_lo + (conc - c_lo) * (i_hi - i_lo) / (c_hi - c_lo)
    return 500.0


def aqi_from_pollutants(values):
    """AQI rebuilt from a {field: value} reading: the largest sub-index among the pollutants present.
    NaN if fewer than MIN_POLLUTANTS are present or neither PM2.5 nor PM10 is (CPCB's own rule)."""
    subs = {f: subindex(f, values.get(f)) for f in BREAKPOINTS}
    subs = {f: s for f, s in subs.items() if not math.isnan(s)}
    if len(subs) < MIN_POLLUTANTS or not any(p in subs for p in PARTICULATES):
        return math.nan
    return max(subs.values())
