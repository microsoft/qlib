# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import pandas as pd
import pytest

from qlib.data.cache import MemCache
from qlib.data.ops import Feature, TResample


@pytest.mark.parametrize("methods", [("sum", "last"), ("last", "sum")])
def test_resample_cache_distinguishes_aggregations(monkeypatch, methods):
    monkeypatch.setattr("qlib.data.cache.H", MemCache())
    bars = pd.Series([1.0, 3.0, 5.0, 7.0], index=pd.date_range("2024-01-02 09:30", periods=4, freq="min"))
    feature = Feature("volume")
    monkeypatch.setattr(feature, "load", lambda *args: bars)
    expected = {"sum": [4.0, 12.0], "last": [3.0, 7.0]}

    for method in methods:
        expr = TResample(feature, "2min", method)
        result = expr.load("A", bars.index[0], bars.index[-1], "1min")
        assert result.tolist() == expected[method]
