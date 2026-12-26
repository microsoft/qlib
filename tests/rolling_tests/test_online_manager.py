# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import pandas as pd
import pytest

from qlib.workflow.online.manager import OnlineManager


@pytest.mark.parametrize("as_frame", [False, True])
def test_prepare_signals_refreshes_overlapping_instruments(as_frame):
    dates = pd.date_range("2024-01-01", periods=3)
    index = pd.MultiIndex.from_product([dates, ["A", "B"]], names=["datetime", "instrument"])
    manager = OnlineManager([], begin_time=dates[0])

    def scores(values, rows):
        signal = pd.Series(values, index=index[rows], name="score")
        return signal.to_frame() if as_frame else signal

    manager.prepare_signals(lambda _: scores([1, 2, 3, 4], [0, 1, 2, 3]))
    # Only A is refreshed on the last stored date. Keep B and ignore changes to earlier dates.
    update = scores([99, 30, 5, 6], [0, 2, 4, 5])
    added = manager.prepare_signals(lambda _: update)
    assert added.equals(update.iloc[1:])
    expected = scores([1, 2, 30, 4, 5, 6], [0, 1, 2, 3, 4, 5])
    assert manager.get_signals().equals(expected)

    manager.prepare_signals(lambda _: update)
    assert manager.get_signals().equals(expected)

    manager.prepare_signals(lambda _: update, over_write=True)
    assert manager.get_signals().equals(update)
