import pandas as pd
import pytest

from qlib.backtest.high_performance_ds import NumpyQuote, PandasQuote
from qlib.constant import REG_CN, REG_TW, REG_US
from qlib.utils.index_data import SingleData
from qlib.utils.time import is_single_value


@pytest.mark.parametrize(
    ("start_time", "end_time", "expected"),
    [
        ("2020-01-02 11:29:00", "2020-01-02 12:59:59", True),
        ("2020-01-02 11:29:00", "2020-01-02 13:00:00", False),
        ("2020-01-02 11:29:00", "2020-01-02 14:59:59", False),
        ("2020-01-02 14:59:00", "2020-01-02 23:59:59", True),
        ("2020-01-02 14:59:00", "2020-01-03 00:00:00", False),
        ("2020-01-02 14:59:00", "2020-01-03 14:59:00", False),
    ],
)
def test_is_single_value_cn_bounds(start_time, end_time, expected):
    assert is_single_value(pd.Timestamp(start_time), pd.Timestamp(end_time), pd.Timedelta(minutes=1), REG_CN) is (
        expected
    )


@pytest.mark.parametrize(
    ("region", "start_time", "end_time", "expected"),
    [
        (REG_US, "2020-01-02 15:59:00", "2020-01-02 23:59:59", True),
        (REG_US, "2020-01-02 15:59:00", "2020-01-03 15:59:00", False),
        (REG_TW, "2020-01-02 13:29:00", "2020-01-02 23:59:59", True),
        (REG_TW, "2020-01-02 13:25:00", "2020-01-03 09:00:00", False),
    ],
)
def test_is_single_value_us_and_tw_bounds(region, start_time, end_time, expected):
    assert is_single_value(pd.Timestamp(start_time), pd.Timestamp(end_time), pd.Timedelta(minutes=1), region) is (
        expected
    )


def test_numpy_quote_matches_pandas_quote_across_lunch_and_days():
    ts_idx = pd.to_datetime(
        [
            "2020-01-02 11:29:00",
            "2020-01-02 13:00:00",
            "2020-01-02 13:01:00",
            "2020-01-02 14:59:00",
            "2020-01-03 09:30:00",
            "2020-01-03 14:59:00",
        ]
    )
    quote_df = pd.DataFrame(
        {"$close": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]},
        index=pd.MultiIndex.from_product([["SH600000"], ts_idx], names=["instrument", "datetime"]),
    )
    pandas_quote = PandasQuote(quote_df, freq="1min")
    numpy_quote = NumpyQuote(quote_df, freq="1min", region=REG_CN)

    # Interval spanning the CN lunch break and afternoon session must aggregate all four bars.
    st_aft = pd.Timestamp("2020-01-02 11:29:00")
    et_aft = pd.Timestamp("2020-01-02 14:59:59")
    assert numpy_quote.get_data("SH600000", st_aft, et_aft, "$close", method="mean") == pytest.approx(25.0)
    assert numpy_quote.get_data("SH600000", st_aft, et_aft, "$close", method="sum") == pytest.approx(100.0)
    raw_aft = numpy_quote.get_data("SH600000", st_aft, et_aft, "$close", method=None)
    assert isinstance(raw_aft, SingleData)
    assert list(raw_aft.data) == [10.0, 20.0, 30.0, 40.0]

    # Multi-day interval starting at CN market close must include the next trading day.
    st_multi = pd.Timestamp("2020-01-02 14:59:00")
    et_multi = pd.Timestamp("2020-01-03 14:59:00")
    assert numpy_quote.get_data("SH600000", st_multi, et_multi, "$close", method="mean") == pytest.approx(
        pandas_quote.get_data("SH600000", st_multi, et_multi, "$close", method="mean")
    )
    assert numpy_quote.get_data("SH600000", st_multi, et_multi, "$close", method="mean") == pytest.approx(50.0)

    # Single-bar lunch-break step keeps the fast path.
    assert numpy_quote.get_data(
        "SH600000", st_aft, pd.Timestamp("2020-01-02 12:59:59"), "$close", method="mean"
    ) == pytest.approx(10.0)
