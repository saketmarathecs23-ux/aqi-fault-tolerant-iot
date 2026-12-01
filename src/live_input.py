"""Fetch one live Bengaluru reading from aqicn.org and compare its PM2.5 with our dataset.
The token comes from the environment variable AQICN_TOKEN (never put it in code or git).

Run (PowerShell):  $env:AQICN_TOKEN = "your_token"; python -m src.live_input
"""
import json
import os
import sys
from datetime import datetime, timezone

import pandas as pd
import requests

from src import config

URL = "https://api.waqi.info/feed/bengaluru/"

# GOTCHA: aqicn's iaqi.pm25 is NOT a concentration. It is PM2.5's own US-EPA AQI sub-index
# (that is why it equals the headline AQI when PM2.5 is the dominant pollutant).
# To compare with our dataset (ug/m3) we convert it back with the US-EPA PM2.5 breakpoints
# (2024 table): (AQI low, AQI high, conc. low, conc. high).
PM25_BREAKPOINTS = [(0, 50, 0.0, 9.0), (51, 100, 9.1, 35.4), (101, 150, 35.5, 55.4),
                    (151, 200, 55.5, 125.4), (201, 300, 125.5, 225.4), (301, 500, 225.5, 325.4)]


def us_aqi_to_pm25(aqi):
    """US-EPA PM2.5 sub-index -> estimated concentration in ug/m3 (linear inside each band:
    C = C_lo + (AQI - I_lo) * (C_hi - C_lo) / (I_hi - I_lo)). It is an estimate: aqicn does not
    publish the raw concentration, and it may use the older EPA table outside the 101-150 band."""
    if aqi is None:
        return None
    for i_lo, i_hi, c_lo, c_hi in PM25_BREAKPOINTS:
        if aqi <= i_hi:
            return round(c_lo + (max(aqi, i_lo) - i_lo) * (c_hi - c_lo) / (i_hi - i_lo), 1)
    return PM25_BREAKPOINTS[-1][3]      # above 500: off the scale, report the top of the table


def describe(data):
    """The fields we keep from aqicn's `data` object (used for new and already-saved readings)."""
    pm25_aqi = data.get("iaqi", {}).get("pm25", {}).get("v")
    return {
        "station": data.get("city", {}).get("name"),
        "station_url": data.get("city", {}).get("url"),
        "reading_time": data.get("time", {}).get("iso") or data.get("time", {}).get("s"),
        "pm25_us_aqi": pm25_aqi,                         # sub-index, NOT ug/m3
        "pm25_ugm3_est": us_aqi_to_pm25(pm25_aqi),       # converted back to a concentration
        "aqi_us_epa_scale": data.get("aqi"),
        "source": "aqicn.org (World Air Quality Index project); data providers: "
                  + "; ".join(a.get("name", "?") for a in data.get("attributions", [])),
    }


def fetch(token):
    r = requests.get(URL, params={"token": token}, timeout=15)
    r.raise_for_status()
    body = r.json()
    if body.get("status") != "ok":
        raise RuntimeError(f"aqicn returned status {body.get('status')!r}: {body.get('data')}")
    return body


def fetch_and_save(token):
    """Fetch one live reading, save it to data/live/, return (record, path)."""
    retrieved = datetime.now(timezone.utc).isoformat(timespec="seconds")
    body = fetch(token)
    record = {"retrieved_at_utc": retrieved, **describe(body["data"]),
              "raw_response": body}     # the token is NOT part of the response, so it is not saved
    config.LIVE_DIR.mkdir(parents=True, exist_ok=True)
    out = config.LIVE_DIR / f"aqicn_bengaluru_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record, out


def main():
    token = os.environ.get("AQICN_TOKEN")
    if not token:
        sys.exit("AQICN_TOKEN is not set. Get a free token at https://aqicn.org/data-platform/token/ "
                 "then run:  $env:AQICN_TOKEN = 'your_token'  (PowerShell) and re-run.")
    record, out = fetch_and_save(token)
    pm25, retrieved = record["pm25_ugm3_est"], record["retrieved_at_utc"]

    print(f"Station      : {record['station']}")
    print(f"Reading time : {record['reading_time']}   (retrieved {retrieved} UTC)")
    print(f"Source       : {record['source']}")
    print(f"Live AQI     : {record['aqi_us_epa_scale']}  <- US EPA scale, NOT comparable to CPCB AQI")
    print(f"Live PM2.5   : sub-index {record['pm25_us_aqi']} (US EPA)  ->  about {pm25} ug/m3")

    hist = pd.read_csv(config.RAW_CSV, usecols=["City", "PM2.5"])
    hist = hist[hist["City"] == config.CITY]["PM2.5"].dropna()
    q = hist.quantile([0.05, 0.5, 0.95])
    print(f"\nDataset Bengaluru PM2.5 2015-2020 ({len(hist)} days): min {hist.min():.1f}, 5th pct {q[0.05]:.1f}, "
          f"median {q[0.5]:.1f}, 95th pct {q[0.95]:.1f}, max {hist.max():.1f} ug/m3")
    if pm25 is not None:
        verdict = "inside" if hist.min() <= pm25 <= hist.max() else "OUTSIDE"
        print(f"The live PM2.5 of about {pm25} ug/m3 is {verdict} the dataset's range.")
    print("Note: this is a plausibility check only. The live reading is from 2026 and the training data ends in 2020; "
          "the two AQI scales differ, which is why PM2.5 (a physical concentration) is compared instead. "
          "aqicn only gives PM2.5 as a US-EPA sub-index, so the concentration is converted back (an estimate).")
    print(f"\nSaved {out.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
