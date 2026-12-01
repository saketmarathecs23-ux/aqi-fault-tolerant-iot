"""Robustness scoring covers every test day: a missing prediction gets a persistence fallback."""
import numpy as np
import pandas as pd
import pytest

from src.robustness_experiment import score_all_days


class FakePredictor:
    """Predicts 'tomorrow = today + 1' so the numbers are easy to check by hand."""
    def predict_batch(self, feats):
        return np.array([f["features"]["AQI"] + 1 for f in feats])


def feat(date, aqi):
    return {"date": date, "features": {"AQI": aqi}}


TRUTH = pd.Series([11.0, 12.0, 13.0], index=pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-04"]))


def test_all_days_predicted_scores_like_before():
    feats = [feat("2020-01-01", 9), feat("2020-01-02", 10), feat("2020-01-03", 11), feat("2020-01-04", 12)]
    s = score_all_days(feats, TRUTH, FakePredictor())
    assert s["RMSE"] == pytest.approx(0.0) and s["Days predicted %"] == 100.0


def test_missing_day_uses_last_seen_aqi_and_costs_accuracy():
    # 2020-01-03 was lost: fallback = last AQI seen before it (10, from 2020-01-02), truth is 12 -> error 2.
    feats = [feat("2020-01-01", 9), feat("2020-01-02", 10), feat("2020-01-04", 12)]
    s = score_all_days(feats, TRUTH, FakePredictor())
    assert s["Days predicted %"] == pytest.approx(200 / 3)
    assert s["MAE"] == pytest.approx(2 / 3)
    assert s["RMSE"] == pytest.approx(np.sqrt(4 / 3))


def test_duplicate_prediction_counts_once():
    feats = [feat("2020-01-01", 9), feat("2020-01-02", 10), feat("2020-01-02", 10),
             feat("2020-01-03", 11), feat("2020-01-04", 12)]
    assert score_all_days(feats, TRUTH, FakePredictor())["RMSE"] == pytest.approx(0.0)
