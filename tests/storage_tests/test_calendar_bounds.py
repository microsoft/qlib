# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import pandas as pd
import pytest

from qlib.data import data
from qlib.data.cache import MemCache


def test_locate_index_before_calendar(monkeypatch):
    monkeypatch.setattr(data, "H", MemCache())
    provider = data.LocalCalendarProvider()
    dates = [pd.Timestamp("2024-01-05"), pd.Timestamp("2024-01-08")]
    monkeypatch.setattr(provider, "load_calendar", lambda freq, future: dates)

    with pytest.raises(IndexError, match="end_time"):
        provider.locate_index("2024-01-01", "2024-01-04", "day")
    assert provider.calendar("2024-01-01", "2024-01-04").size == 0
    assert provider.locate_index("2024-01-01", "2024-01-05", "day") == (dates[0], dates[0], 0, 0)
    assert provider.locate_index("2024-01-05", "2024-01-07", "day") == (dates[0], dates[0], 0, 0)
