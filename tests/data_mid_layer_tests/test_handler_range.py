import pandas as pd
import pytest

from qlib.data.dataset.handler import DataHandler
from qlib.data.dataset.loader import StaticDataLoader


@pytest.mark.parametrize("levels", [("datetime", "instrument"), ("instrument", "datetime")])
def test_range_windows_follow_trading_dates_on_an_unbalanced_panel(levels):
    dates = pd.bdate_range("2020-01-01", periods=5)
    # The first instrument has no observations in the middle of the week.
    rows = [("AAA", dates[0], 1), ("AAA", dates[-1], 5)]
    rows.extend(("BBB", date, i) for i, date in enumerate(dates, start=1))
    frame = pd.DataFrame(rows, columns=["instrument", "datetime", "value"]).set_index(list(levels))
    handler = DataHandler(data_loader=StaticDataLoader(frame))

    early = handler.get_range_selector(dates[1], periods=2)
    assert early == slice(dates[0], dates[1])
    assert len(handler.fetch(early)) == 3

    final = handler.get_range_selector(dates[-1], periods=2)
    assert final == slice(dates[-2], dates[-1])
    assert len(handler.fetch(final)) == 3

    windows = list(handler.get_range_iterator(periods=2))
    assert [end for end, _ in windows] == list(dates[2:])
    for i, (_, window) in enumerate(windows, start=2):
        assert set(window.index.get_level_values("datetime")) == {dates[i - 1], dates[i]}


def test_range_iterator_respects_custom_selector():
    class SingleDayHandler(DataHandler):
        def get_range_selector(self, cur_date, periods):
            return slice(cur_date, cur_date)

    dates = pd.bdate_range("2020-01-01", periods=5)
    index = pd.MultiIndex.from_product([dates, ["AAA"]], names=["datetime", "instrument"])
    frame = pd.DataFrame({"value": range(len(index))}, index=index)
    handler = SingleDayHandler(data_loader=StaticDataLoader(frame))

    windows = list(handler.get_range_iterator(periods=2))
    assert [len(window) for _, window in windows] == [1, 1, 1]
