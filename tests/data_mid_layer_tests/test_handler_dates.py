# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import pandas as pd
import pytest

from qlib.data.dataset.handler import DataHandlerLP


@pytest.mark.parametrize("positions", [[0, 2], []])
def test_handler_fetch_discrete_dates(positions):
    dates = pd.date_range("2024-01-02", periods=3)
    index = pd.MultiIndex.from_product([dates, ["A", "B"]], names=["datetime", "instrument"])
    frame = pd.DataFrame({"close": range(len(index))}, index=index)
    handler = DataHandlerLP.from_df(frame)
    selected = dates.take(positions)

    actual = handler.fetch(selected)
    expected = frame.loc[index.get_level_values("datetime").isin(selected)]
    pd.testing.assert_frame_equal(actual, expected)
    assert handler.fetch() is handler.fetch(slice(None))
