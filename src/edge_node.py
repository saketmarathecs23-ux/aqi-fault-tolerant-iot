"""Edge node: cleans raw sensor messages and builds the model's features.

EdgeProcessor is a plain class (no networking) so tests and the robustness experiment can use it
directly. EdgeNode wraps it with MQTT: subscribe aqi/<city>/raw, publish aqi/<city>/features.

Steps for each message (repair=True):
  1. parse + validate (numeric, AQI in 0-500, pollutants >= 0)
  2. drop duplicates (same date seen before)
  3. detect anomalies: spike (z-score AND ratio vs recent median) and stuck (AQI repeated)
  4. repair: replace an invalid/spiking value with the last valid value. PM2.5 gets a second test: the
     AQI is the largest pollutant sub-index, so a PM2.5 whose own sub-index is far ABOVE the reported AQI
     is impossible and is called a mismatch (catches PM2.5 spikes too small for the ratio rule)
  5. insert by date (fixes out-of-order arrival) into a short rolling buffer
  6. compute features with features.add_features (the SAME function training uses) and publish
     A reading older than the newest one already received is marked "late": True, because its
     prediction is for a day that has already passed. A real system would show it as stale (or
     drop it); here it is kept so every day can still be scored.
With repair=False the edge just appends whatever arrives, in arrival order (the "naive" pipeline).
Two opt-in additions (off by default, so earlier results are unchanged; src/stuck_drift.py, RESULTS.md section 3):
  stuck_fix    a reading identical in every field to a recent one is a frozen sensor: replace it by a blend of the last
               good value and the recent mean
  recon_check  an AQI far above the AQI rebuilt from the pollutants (src/cpcb.py) is replaced by the rebuilt value

Run:  python -m src.edge_node [--no-repair]
"""
import argparse
import json
import math
import time
from collections import Counter

import pandas as pd

from src import config
from src.cpcb import aqi_from_pollutants
from src.features import FEATURE_BASE, add_features
from src.mqtt_util import make_client

FIELDS = ["AQI"] + config.POLLUTANTS
BUFFER_SIZE = 10          # keep the last ~10 readings (features need 7)
MIN_ROWS = 7              # rolling-7 needs 7 readings, same warm-up as training
HISTORY = 7               # window used for anomaly statistics
MIN_HISTORY = 5           # need this many past values before judging a new one
Z_LIMIT = 3.0
SIGMA_REL_FLOOR = 0.25    # sigma is never below 25% of the median (7-day windows are often too calm)
SIGMA_ABS_FLOOR = 1.0     # ...nor below 1 unit, so a median of ~0 does not flag every tiny reading
# Real daily data is noisy: z > 3 alone falsely flags ~6% of CLEAN readings. So a value is only
# called a spike if it is ALSO far from the recent median by a per-field RATIO. The ratios are not
# hand-tuned: python -m src.calibrate_edge picks, for each field, the smallest ratio that falsely
# flags at most 1% of CLEAN readings in the TRAINING period (the test period is never used).
# Noisy fields (CO, NH3) need a loose ratio; calmer ones (AQI, PM10, NO2) can use a tight one.
# The price is the same for all: a spike smaller than its ratio is indistinguishable from normal
# day-to-day variation, so it is not caught (see report/RESULTS.md section 3).
SPIKE_RATIO = {"AQI": 3.0, "PM2.5": 5.0, "PM10": 3.0, "NO": 5.0, "NO2": 2.5, "NOx": 3.0,
               "NH3": 8.0, "CO": 8.0, "SO2": 4.0, "O3": 5.0}
DEFAULT_SPIKE_RATIO = 8.0  # used only for a field missing from the table above
# Cross-check for PM2.5. CPCB defines AQI as the highest pollutant sub-index, so the PM2.5 sub-index
# can never exceed the AQI. If it does by more than PM25_AQI_TOL points, either PM2.5 or AQI is wrong;
# we only act when AQI itself looks fine, and treat PM2.5 as the bad one.
# CPCB 24-hour PM2.5 breakpoints (ug/m3 -> index): (conc_lo, conc_hi, index_lo, index_hi)
PM25_BREAKPOINTS = [(0, 30, 0, 50), (30, 60, 50, 100), (60, 90, 100, 200), (90, 120, 200, 300),
                    (120, 250, 300, 400), (250, 500, 400, 500)]
# Chosen by python -m src.calibrate_edge: the smallest tolerance that falsely flags at most 1% of clean
# readings in 2018-2019 of the TRAINING period (the test period is never used). Earlier years are left
# out because in 2016-2017 the source data is inconsistent (PM2.5 of 100-240 next to an AQI of 60-80);
# fitting on them gave a tolerance of 150, too loose to be useful. See report/RESULTS.md section 3.
PM25_AQI_TOL = 50.0
# Stuck sensors and drift (opt-in: EdgeProcessor(stuck_fix=True, recon_check=True)). Chosen by
# python -m src.calibrate_faults from clean training-period data only, which also checks these match:
#  * a reading that repeats an earlier one in EVERY field is a frozen sensor (never seen in clean Bengaluru data);
#    it is replaced by  w * last good value + (1 - w) * mean of the last 14 good values,  w by lead in days
#  * the AQI is the highest pollutant sub-index, so it can be rebuilt from the pollutants (src/cpcb.py); a reported
#    AQI above rebuilt + RECON_OFFSET by more than RECON_TOL is drift (or another fault) and is replaced by that value
RECON_TOL = 50
RECON_OFFSET = 7.9
STUCK_WEIGHTS = {1: 0.59, 2: 0.34, 3: 0.24, 4: 0.19, 8: 0.14}   # key = first lead (days) of the bucket
TRUSTED_DAYS = 14         # good readings kept for the stand-in mean
STUCK_COMPARE = 7         # a new reading is compared with this many earlier ones
MIN_STUCK_FIELDS = 3      # an "identical reading" needs at least this many non-missing fields to match
POLLUTANT_MAX = 3000.0    # physically impossible above this (dataset max is ~1000)
STUCK_RUN = 3             # AQI identical for 3 readings in a row = suspected stuck sensor


def pm25_subindex(conc):
    """CPCB sub-index for a PM2.5 concentration (ug/m3), linear inside each band; capped at 500."""
    for c_lo, c_hi, i_lo, i_hi in PM25_BREAKPOINTS:
        if conc <= c_hi:
            return i_lo + (conc - c_lo) * (i_hi - i_lo) / (c_hi - c_lo)
    return 500.0


def to_float(x):
    """Number or NaN. Handles None, strings like 'abc', inf."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v if math.isfinite(v) else math.nan


class EdgeProcessor:
    def __init__(self, repair=True, city=config.CITY, crosscheck=True, z_limit=None, sigma_rel_floor=None,
                 sigma_abs_floor=None, spike_ratio=None, pm25_tol=None, stuck_fix=False, recon_check=False,
                 recon_tol=None, recon_offset=None, stuck_weights=None):
        """The detector settings default to the module constants (calibrated on Bengaluru); they can be passed in
        to test other values (tune_edge.py) or settings calibrated on another city (generalisation.py)."""
        self.repair, self.city, self.crosscheck = repair, city, crosscheck   # crosscheck=False: ablation only
        self.z_limit = Z_LIMIT if z_limit is None else z_limit
        self.sigma_rel_floor = SIGMA_REL_FLOOR if sigma_rel_floor is None else sigma_rel_floor
        self.sigma_abs_floor = SIGMA_ABS_FLOOR if sigma_abs_floor is None else sigma_abs_floor
        self.spike_ratio = dict(SPIKE_RATIO if spike_ratio is None else spike_ratio)
        self.pm25_tol = PM25_AQI_TOL if pm25_tol is None else pm25_tol
        self.stuck_fix, self.recon_check = stuck_fix, recon_check            # off by default: earlier results unchanged
        self.recon_tol = RECON_TOL if recon_tol is None else recon_tol
        self.recon_offset = RECON_OFFSET if recon_offset is None else recon_offset
        self.stuck_weights = dict(STUCK_WEIGHTS if stuck_weights is None else stuck_weights)
        self.trusted = []             # (date, values) of the last TRUSTED_DAYS readings that were not frozen
        self.buffer = []              # list of {"date": Timestamp, "values": {field: float}}
        self.seen_dates = set()
        self.stats = Counter()        # counts of duplicates, spikes, ... for reporting

    # ---------- helpers ----------
    @staticmethod
    def _invalid(field, v):
        """AQI must be a number in 0-500; a pollutant may be missing (NaN) but never negative or absurd."""
        if field == "AQI":
            return math.isnan(v) or not 0 <= v <= 500
        return not math.isnan(v) and not 0 <= v <= POLLUTANT_MAX

    def _history(self, field, before, key):
        """Last HISTORY values of `field` from buffered readings dated before `before`.
        key="raw": values as received (used to judge new readings, so a repaired value can never
        trap the detector in a frozen state after a genuine level change).
        key="values": repaired values (used as the replacement value)."""
        vals = [r[key][field] for r in self.buffer if r["date"] < before and not math.isnan(r[key][field])
                and not (key == "raw" and self._invalid(field, r[key][field]))]
        return vals[-HISTORY:]

    def _is_spike(self, field, v, hist):
        """Robust test: median and MAD (median absolute deviation) are barely moved by one old spike."""
        if len(hist) < MIN_HISTORY:
            return False
        s = pd.Series(hist)
        med = s.median()
        sigma = max(1.4826 * (s - med).abs().median(), self.sigma_rel_floor * abs(med), self.sigma_abs_floor)
        z = abs(v - med) / sigma
        ratio = self.spike_ratio.get(field, DEFAULT_SPIKE_RATIO)
        far = v > ratio * med or v < med / ratio
        return z > self.z_limit and far

    def _clean(self, date, values):
        """Validate, detect anomalies and repair one reading. Returns (values, flags)."""
        flags, repaired = [], dict(values)
        for f in FIELDS:
            v = values[f]
            last_ok = self._history(f, date, "values")
            if self._invalid(f, v):
                flags.append(f"invalid_{f}")
                repaired[f] = last_ok[-1] if last_ok else math.nan
            elif not math.isnan(v) and self._is_spike(f, v, self._history(f, date, "raw")):
                flags.append(f"spike_{f}")
                repaired[f] = last_ok[-1]
            elif f == "AQI" and len(last_ok) >= STUCK_RUN - 1 and all(h == v for h in last_ok[-(STUCK_RUN - 1):]):
                flags.append("stuck_AQI")      # flagged only: we cannot know the true value
        self._crosscheck(date, values, flags, repaired)
        self._recon(values, flags, repaired)
        return repaired, flags

    def _recon(self, values, flags, repaired):
        """Full-AQI check: the AQI cannot be much above what the (repaired) pollutants give. Only when the AQI itself was
        not already flagged."""
        if not self.recon_check or self._invalid("AQI", values["AQI"]) or any(fl.endswith("_AQI") for fl in flags):
            return
        rec = aqi_from_pollutants(repaired)
        if not math.isnan(rec) and values["AQI"] > rec + self.recon_offset + self.recon_tol:
            flags.append("mismatch_AQI")
            repaired["AQI"] = min(500.0, rec + self.recon_offset)

    # ---------- frozen sensor ----------
    def _is_frozen(self, date, raw):
        """True if this reading repeats, in every field, one of the last few readings (a frozen sensor re-sends them).
        Needs at least MIN_STUCK_FIELDS non-missing fields (AQI among them) and the same missing fields."""
        have = [f for f in FIELDS if not math.isnan(raw[f])]
        if len(have) < MIN_STUCK_FIELDS or math.isnan(raw["AQI"]):
            return False
        for r in self.buffer[-STUCK_COMPARE:]:
            if r["date"] != date and all(r["raw"][f] == raw[f] for f in have)                     and all(math.isnan(r["raw"][f]) == math.isnan(raw[f]) for f in FIELDS):
                return True
        return False

    def _stand_in(self, date, raw):
        """Estimate of a frozen reading: w * last good value + (1 - w) * recent mean, per field. None if too little history."""
        good = [(d, v) for d, v in self.trusted if d < date]
        if len(good) < MIN_HISTORY:
            return None
        lead = max(1, (date - good[-1][0]).days)
        w = self.stuck_weights[max(k for k in self.stuck_weights if k <= lead)]
        est = {}
        for f in FIELDS:
            vals = [v[f] for _, v in good if not math.isnan(v[f])]
            est[f] = w * vals[-1] + (1 - w) * sum(vals) / len(vals) if vals else raw[f]
        return est

    def _crosscheck(self, date, values, flags, repaired):
        """PM2.5 vs AQI cross-check: only when both look valid and neither was already flagged.
        Kept separate from the spike test so it can be combined with any other filter (filter_comparison.py)."""
        pm, aqi = values["PM2.5"], values["AQI"]
        if (self.crosscheck and not math.isnan(pm) and not self._invalid("PM2.5", pm) and not self._invalid("AQI", aqi)
                and not any(fl.endswith("PM2.5") or fl == "spike_AQI" for fl in flags)
                and pm25_subindex(pm) - aqi > self.pm25_tol):
            last_pm = self._history("PM2.5", date, "values")
            if last_pm:
                flags.append("mismatch_PM2.5")
                repaired["PM2.5"] = last_pm[-1]

    # ---------- main entry ----------
    def process(self, msg):
        """One raw message in, a list with 0 or 1 feature messages out."""
        date = pd.Timestamp(msg["date"])
        values = {f: to_float(msg.get(f)) for f in FIELDS}
        flags = []
        late = bool(self.buffer) and date < max(r["date"] for r in self.buffer)

        if self.repair:
            if date in self.seen_dates:
                self.stats["duplicate"] += 1
                return []
            raw = dict(values)
            frozen = self._stand_in(date, raw) if self.stuck_fix and self._is_frozen(date, raw) else None
            if frozen is not None:
                values, flags = frozen, ["stuck_reading"]
            else:
                values, flags = self._clean(date, values)
                self.trusted = sorted(self.trusted + [(date, values)], key=lambda t: t[0])[-TRUSTED_DAYS:]
            if math.isnan(values["AQI"]):               # invalid and no history to repair from
                self.stats["unrepairable"] += 1
                return []
            self.seen_dates.add(date)
            for fl in flags:
                self.stats[fl.split("_")[0]] += 1
            self.buffer.append({"date": date, "values": values, "raw": raw})
            self.buffer.sort(key=lambda r: r["date"])   # reorder late arrivals
        else:
            self.buffer.append({"date": date, "values": values, "raw": values})   # arrival order, no checks
        self.buffer = self.buffer[-BUFFER_SIZE:]

        if len(self.buffer) < MIN_ROWS:
            return []
        pos = next((i for i, r in enumerate(self.buffer) if r["date"] == date), None) if self.repair \
            else len(self.buffer) - 1
        if pos is None:                                 # a very late reading already scrolled out
            return []

        df = pd.DataFrame([{"City": self.city, "Date": r["date"], **r["values"]} for r in self.buffer])
        row = add_features(df).iloc[pos]                # same feature code as training
        feats = {c: (None if pd.isna(row[c]) else float(row[c])) for c in FIELDS + FEATURE_BASE[1:]}
        return [{"city": self.city, "date": str(date.date()), "seq": msg.get("seq"),
                 "flags": flags, "late": late, "features": feats}]


class EdgeNode:
    """MQTT wrapper: raw -> EdgeProcessor -> features."""

    def __init__(self, repair=True, city=config.CITY, host=config.MQTT_HOST, port=config.MQTT_PORT):
        self.processor = EdgeProcessor(repair=repair, city=city)
        self.city, self.host, self.port = city, host, port
        self.client = None

    def start(self):
        self.client = make_client(f"edge-{self.city}", self.host, self.port)
        self.client.on_connect = lambda c, u, f, rc, p: c.subscribe(config.topic(self.city, "raw"), qos=config.QOS)
        self.client.on_message = self._on_message
        self.client.loop_start()

    def _on_message(self, client, userdata, message):
        for out in self.processor.process(json.loads(message.payload)):
            client.publish(config.topic(self.city, "features"), json.dumps(out), qos=config.QOS)

    def stop(self):
        self.client.loop_stop()
        self.client.disconnect()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-repair", action="store_true", help="naive edge: no validation/repair")
    args = parser.parse_args()
    node = EdgeNode(repair=not args.no_repair)
    node.start()
    print(f"Edge node running (repair={'OFF' if args.no_repair else 'ON'}), listening on "
          f"{config.topic(node.city, 'raw')}", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        node.stop()


if __name__ == "__main__":
    main()
