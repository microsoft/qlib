import unittest

import pandas as pd

from qlib.contrib.eva.alpha import calc_long_short_prec


class TestLongShortPrecision(unittest.TestCase):
    def test_single_date(self):
        dates = pd.DatetimeIndex(["2025-01-02"], name="datetime")
        index = pd.MultiIndex.from_product([dates, list("ABCDEF")], names=["datetime", "instrument"])
        pred = pd.Series([1, 2, 3, 4, 5, 6], index=index)
        label = pd.Series([-1, -2, 0, 0, -1, 2], index=index)

        long, short = calc_long_short_prec(pred, label, quantile=1 / 3)

        pd.testing.assert_series_equal(long, pd.Series([0.5], index=dates, name="label"))
        pd.testing.assert_series_equal(short, pd.Series([1.0], index=dates, name="label"))

    def test_multiple_dates_with_missing_label(self):
        dates = pd.DatetimeIndex(["2025-01-02", "2025-01-03"], name="datetime")
        index = pd.MultiIndex.from_product([dates, list("ABCDEF")], names=["datetime", "instrument"])
        pred = pd.Series([1, 2, 3, 4, 5, 6] * 2, index=index)
        label = pd.Series([-1, -2, 0, 0, -1, 2, 1, -1, 0, 0, None, 1], index=index)

        long, short = calc_long_short_prec(pred, label, quantile=1 / 3)

        pd.testing.assert_series_equal(long, pd.Series([0.5, 1.0], index=dates, name="label"))
        pd.testing.assert_series_equal(short, pd.Series([1.0, 0.5], index=dates, name="label"))
