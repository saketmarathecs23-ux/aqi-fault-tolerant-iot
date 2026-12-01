"""The hooks that let the experiments run on other cities, other time origins and other detector settings."""
import pandas as pd

from src import config
from src.edge_node import EdgeProcessor
from src.generalisation import FOLDS, SETTINGS, comparisons_for, slug
from src.robustness_experiment import setup


def test_setup_works_for_another_city_and_a_time_window():
    start, end = pd.Timestamp("2019-01-01"), pd.Timestamp("2019-03-01")
    rows, truth, cutoff = setup("Delhi", start, end)
    assert cutoff == start and set(rows["City"]) == {"Delhi"}
    assert rows["Date"].max() < end and truth.index.min() >= start and truth.index.max() < end
    assert len(truth) > 40                                     # about 59 days, minus any missing days
    assert rows["Date"].min() < start                          # a week of warm-up readings before the first test day


def test_default_setup_is_unchanged():
    rows, truth, cutoff = setup()
    assert set(rows["City"]) == {config.CITY} and len(truth) == 401 and cutoff == pd.Timestamp("2019-05-27")


def test_every_setting_has_comparisons_and_a_distinct_file_slug():
    assert len({slug(n) for n in SETTINGS}) == len(SETTINGS)
    assert len(FOLDS) == 4 and all(comparisons_for(n) for n in SETTINGS)


def make_rows(values):
    dates = pd.date_range("2020-01-01", periods=len(values))
    return [{"seq": i, "city": config.CITY, "date": str(d.date()), "AQI": v, **{p: None for p in config.POLLUTANTS}}
            for i, (d, v) in enumerate(zip(dates, values))]


def last(proc, msgs):
    out = []
    for m in msgs:
        out += proc.process(m)
    return out[-1]


def test_detector_settings_can_be_changed_per_instance():
    msgs = make_rows([100, 102, 98, 101, 99, 103, 97, 400])           # a x4 spike (x3 exactly would sit on the ratio boundary)
    assert "spike_AQI" in last(EdgeProcessor(repair=True), msgs)["flags"]                    # default z limit 3, ratio 3
    assert "spike_AQI" not in last(EdgeProcessor(repair=True, z_limit=100.0), msgs)["flags"]  # z limit too high to fire
    assert "spike_AQI" not in last(EdgeProcessor(repair=True, spike_ratio={"AQI": 10.0}), msgs)["flags"]
    assert last(EdgeProcessor(repair=True, sigma_rel_floor=5.0), msgs)["flags"] == []         # huge sigma floor: nothing is far enough
