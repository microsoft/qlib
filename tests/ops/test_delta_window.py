# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import pandas as pd
import pytest

from qlib.data.cache import MemCache
from qlib.data.ops import Delta, Feature, Mean


@pytest.mark.parametrize("lag", [1, 2, -2])
def test_delta_subrange_matches_full_history(monkeypatch, lag):
    monkeypatch.setattr("qlib.data.cache.H", MemCache())
    prices = pd.Series([3.0, 4.0, 7.0, 9.0, 13.0, 16.0, 18.0, 21.0])
    feature = Feature("close")
    monkeypatch.setattr(feature, "load", lambda instrument, start, end: prices.loc[start:end])
    expr = Delta(Mean(feature, 2), lag)

    left, right = expr.get_extended_window_size()
    result = expr.load("A", 3 - left, 5 + right).loc[3:5]
    expected = prices.rolling(2).mean().diff(lag).loc[3:5]
    pd.testing.assert_series_equal(result, expected, check_names=False)
    assert expr.get_longest_back_rolling() == 1 + max(lag, 0)


def test_delta_zero_retains_expanding_window():
    expr = Delta(Mean(Feature("close"), 2), 0)
    assert expr.get_extended_window_size() == (1, 0)
    assert expr.get_longest_back_rolling() == float("inf")
