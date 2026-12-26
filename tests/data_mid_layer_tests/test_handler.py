import os
import unittest

import pandas as pd
import pytest

from qlib.data import D
from qlib.data.dataset.handler import DataHandlerLP
from qlib.tests import TestAutoData
from qlib.utils.pickle_utils import restricted_pickle_load


def test_range_iterator_includes_the_first_eligible_date():
    dates = pd.bdate_range("2024-01-05", periods=3)
    index = pd.MultiIndex.from_product([dates, ["A", "B"]], names=["datetime", "instrument"])
    frame = pd.DataFrame({("feature", "price"): range(6), ("label", "return"): range(6)}, index=index)
    handler = DataHandlerLP.from_df(frame)

    windows = list(handler.get_range_iterator(3, col_set="feature"))
    assert [day for day, _ in windows] == [dates[-1]]
    pd.testing.assert_frame_equal(windows[0][1], frame["feature"])
    assert [day for day, _ in handler.get_range_iterator(1)] == list(dates)
    assert [day for day, _ in handler.get_range_iterator(2)] == list(dates[1:])
    assert list(handler.get_range_iterator(4)) == []

    with pytest.warns(UserWarning, match="periods"):
        early = list(handler.get_range_iterator(3, min_periods=2, col_set="feature"))
    assert [day for day, _ in early] == list(dates[1:])
    pd.testing.assert_frame_equal(early[0][1], frame["feature"].iloc[:4])
    assert [day for day, _ in handler.get_range_iterator(1, min_periods=0)] == list(dates)
    assert [day for day, _ in handler.get_range_iterator(1, min_periods=-1)] == [dates[-1]]


class HandlerTests(TestAutoData):
    def to_str(self, obj):
        return "".join(str(obj).split())

    def test_handler_df(self):
        df = D.features(["sh600519"], start_time="20190101", end_time="20190201", fields=["$close"])
        dh = DataHandlerLP.from_df(df)
        print(dh.fetch())
        self.assertTrue(dh._data.equals(df))
        self.assertTrue(dh._infer is dh._data)
        self.assertTrue(dh._learn is dh._data)
        self.assertTrue(dh.data_loader._data is dh._data)
        fname = "_handler_test.pkl"
        dh.to_pickle(fname, dump_all=True)

        with open(fname, "rb") as f:
            dh_d = restricted_pickle_load(f)

        self.assertTrue(dh_d._data.equals(df))
        self.assertTrue(dh_d._infer is dh_d._data)
        self.assertTrue(dh_d._learn is dh_d._data)
        # Data loader will no longer be useful
        self.assertTrue("_data" not in dh_d.data_loader.__dict__.keys())
        os.remove(fname)


if __name__ == "__main__":
    unittest.main()
