"""Fault-augmented training data (src/augmented_training.py): corrupted inputs, but always the TRUE answer."""
import numpy as np
import pandas as pd

from src import config
from src.augmented_training import COMPARISONS, SCENARIOS, corrupt_training, needed
from src.edge_node import FIELDS
from src.features import add_target

CITIES = ["Aville", "Bville"]


def tiny_clean(days=60):
    rows = []
    for city, base in zip(CITIES, (100.0, 300.0)):
        for i, d in enumerate(pd.date_range("2019-01-01", periods=days)):
            row = {"City": city, "Date": d, "AQI": base + i}
            row.update({p: 20.0 + i for p in config.POLLUTANTS})
            rows.append(row)
    return pd.DataFrame(rows)


CITY_COLS = ["City_Aville", "City_Bville"]
CUTOFF = pd.Timestamp("2019-02-15")


def test_no_faults_reproduces_the_clean_features_and_answers():
    clean = tiny_clean()
    out = corrupt_training(clean, CUTOFF, 0.0, 1, ("AQI",), CITY_COLS)
    assert len(out) > 0
    assert (out["AQI_lag1"] == out["AQI"] - 1).all()                   # linear series: lag1 is yesterday, per city
    assert (out["AQI_next"] == out["AQI"] + 1).all()                   # the answer is tomorrow's AQI
    assert ((out["City"] == "Aville") == (out["City_Aville"] == 1)).all()
    assert (out.loc[out["City"] == "Bville", "AQI"] > 250).all()       # no bleed between cities


def test_corrupted_inputs_still_get_the_true_answer():
    clean = tiny_clean()
    truth = add_target(clean).set_index(["City", "Date"])["AQI_next"]
    out = corrupt_training(clean, CUTOFF, 0.6, 3, ("AQI",), CITY_COLS)
    expected = truth.reindex(pd.MultiIndex.from_frame(out[["City", "Date"]])).to_numpy()
    assert np.array_equal(out["AQI_next"].to_numpy(), expected)        # answer = the CLEAN next-day AQI of that date
    true_aqi = clean.set_index(["City", "Date"])["AQI"].reindex(pd.MultiIndex.from_frame(out[["City", "Date"]])).to_numpy()
    assert (out["AQI"].to_numpy() != true_aqi).any()                   # ...while some inputs really are corrupted
    assert (out["AQI"].to_numpy() > true_aqi * 2.5).any()              # spikes of x3-8 are present


def test_pm25_spikes_only_appear_when_the_variant_allows_them():
    clean = tiny_clean()
    pm_true = lambda o: clean.set_index(["City", "Date"])["PM2.5"].reindex(pd.MultiIndex.from_frame(o[["City", "Date"]])).to_numpy()
    only_aqi = corrupt_training(clean, CUTOFF, 0.6, 5, ("AQI",), CITY_COLS)
    both = corrupt_training(clean, CUTOFF, 0.6, 5, ("AQI", "PM2.5"), CITY_COLS)
    assert not (only_aqi["PM2.5"].to_numpy() > pm_true(only_aqi) * 2.5).any()
    assert (both["PM2.5"].to_numpy() > pm_true(both) * 2.5).any()


def test_no_training_row_has_its_answer_in_or_after_the_cutoff():
    out = corrupt_training(tiny_clean(), CUTOFF, 0.5, 7, ("AQI",), CITY_COLS)
    assert (out["Date"] + pd.Timedelta(days=1) < CUTOFF).all()


def test_planned_comparisons_only_use_defined_scenarios_and_models():
    assert {s for s, _, _ in COMPARISONS} <= set(SCENARIOS)
    for scenario in SCENARIOS:
        assert needed(scenario)
    assert all(f in tiny_clean().columns for f in FIELDS)
