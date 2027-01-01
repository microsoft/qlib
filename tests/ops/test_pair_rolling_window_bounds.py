from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import qlib
from qlib.data import D
from qlib.data.base import Feature
from qlib.data.cache import H
from qlib.data.data import LocalCalendarProvider, LocalFeatureProvider
from qlib.data.ops import Corr, Cov, Mean, Ref


@pytest.fixture
def synthetic_qlib(monkeypatch):
    n_days = 16
    cal = [pd.Timestamp("2020-01-02") + pd.Timedelta(days=i) for i in range(n_days)]
    close_vals = np.linspace(10.0, 25.0, n_days, dtype=np.float32) + np.sin(np.arange(n_days)).astype(np.float32)
    vol_vals = np.linspace(100.0, 300.0, n_days, dtype=np.float32) + np.cos(np.arange(n_days) * 2).astype(np.float32)

    def fake_load_calendar(self, freq, future):
        return cal

    def fake_feature(self, instrument, field, start_index, end_index, freq):
        idx = pd.RangeIndex(start_index, end_index + 1)
        if field == "$close":
            return pd.Series(close_vals[start_index : end_index + 1], index=idx, dtype=np.float32)
        if field == "$volume":
            return pd.Series(vol_vals[start_index : end_index + 1], index=idx, dtype=np.float32)
        raise KeyError(field)

    monkeypatch.setattr(LocalCalendarProvider, "load_calendar", fake_load_calendar)
    monkeypatch.setattr(LocalFeatureProvider, "feature", fake_feature)
    H.clear()
    qlib.init(region="cn", expression_cache=None, dataset_cache=None)
    yield cal, pd.Series(close_vals), pd.Series(vol_vals)
    H.clear()


@pytest.mark.parametrize(
    ("expr", "expected_back", "expected_ext"),
    [
        (Corr(Feature("close"), Feature("volume"), 1), 0, (0, 0)),
        (Corr(Feature("close"), Feature("volume"), 20), 19, (19, 0)),
        (Cov(Ref(Feature("close"), 5), Feature("volume"), 20), 24, (24, 0)),
        (Cov(Feature("close"), Ref(Feature("volume"), 3), 10), 12, (12, 0)),
        (Corr(Ref(Feature("close"), -2), Feature("volume"), 10), 9, (9, 2)),
    ],
)
def test_pair_rolling_get_longest_back_rolling_includes_window(expr, expected_back, expected_ext):
    assert expr.get_longest_back_rolling() == expected_back
    assert expr.get_extended_window_size() == expected_ext


def test_pair_rolling_expanding_window_bounds_and_d_features(synthetic_qlib):
    cal, close_s, vol_s = synthetic_qlib

    cov0 = Cov(Feature("close"), Feature("volume"), 0)
    assert cov0.get_longest_back_rolling() == np.inf
    assert cov0.get_extended_window_size() == (0, 0)

    nested = Mean(Cov(Feature("close"), Feature("volume"), 0), 5)
    assert nested.get_longest_back_rolling() == np.inf
    assert nested.get_extended_window_size() == (4, 0)

    shifted = Cov(Ref(Feature("close"), 2), Feature("volume"), 0)
    assert shifted.get_longest_back_rolling() == np.inf
    assert shifted.get_extended_window_size() == (2, 0)

    # Verify end-to-end D.features evaluation over a sub-range succeeds instead of raising ValueError(inf)
    start_time, end_time = cal[5], cal[9]
    base_cov0 = close_s.iloc[5:10].expanding(min_periods=1).cov(vol_s.iloc[5:10]).astype(np.float32)

    df_cov = D.features(["SH600000"], ["Cov($close, $volume, 0)"], start_time=start_time, end_time=end_time)
    np.testing.assert_allclose(df_cov.loc["SH600000"].iloc[:, 0].values, base_cov0.values, rtol=1e-5)

    df_nested = D.features(["SH600000"], ["Mean(Cov($close, $volume, 0), 5)"], start_time=start_time, end_time=end_time)
    cov_from_1 = close_s.iloc[1:10].expanding(min_periods=1).cov(vol_s.iloc[1:10])
    expected_nested = cov_from_1.rolling(5, min_periods=1).mean().iloc[4:9].astype(np.float32)
    np.testing.assert_allclose(df_nested.loc["SH600000"].iloc[:, 0].values, expected_nested.values, rtol=1e-5)

    df_shifted = D.features(["SH600000"], ["Cov(Ref($close, 2), $volume, 0)"], start_time=start_time, end_time=end_time)
    expected_shifted = (
        close_s.iloc[3:10].shift(2).expanding(min_periods=1).cov(vol_s.iloc[3:10]).iloc[2:7].astype(np.float32)
    )
    np.testing.assert_allclose(df_shifted.loc["SH600000"].iloc[:, 0].values, expected_shifted.values, rtol=1e-5)


def test_expanding_correlation_uses_expanding_deviations(synthetic_qlib):
    cal, close, volume = synthetic_qlib
    frame = D.features(["SH600000"], ["Corr($close, $volume, 0)"], start_time=cal[5], end_time=cal[9])
    expected = close.iloc[5:10].expanding(min_periods=1).corr(volume.iloc[5:10])
    np.testing.assert_allclose(frame.loc["SH600000"].iloc[:, 0].values, expected.values, rtol=1e-5)
