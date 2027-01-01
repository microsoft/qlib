from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

import qlib
from qlib.backtest.utils import CommonInfrastructure, LevelInfrastructure, TradeCalendarManager
from qlib.config import QlibConfig
from qlib.data.cache import H
from qlib.data.data import LocalCalendarProvider, register_all_wrappers
from qlib.data.ops import register_all_ops

TRADING_DAYS = ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"]
MIN30_TIMES = ["09:30", "10:00", "10:30", "11:00", "13:00", "13:30", "14:00", "14:30"]


def _build_min1_calendar() -> list[pd.Timestamp]:
    morning = pd.date_range("09:30", "11:29", freq="1min")
    afternoon = pd.date_range("13:00", "14:59", freq="1min")
    times = list(morning) + list(afternoon)
    return [pd.Timestamp(f"{d} {t.strftime('%H:%M:%S')}") for d in TRADING_DAYS for t in times]


def _register_offline(self: QlibConfig) -> None:
    register_all_ops(self)
    register_all_wrappers(self)
    self._registered = True


@pytest.fixture
def synthetic_calendars(monkeypatch):
    day_cal = [pd.Timestamp(d) for d in TRADING_DAYS] + [pd.Timestamp("2020-01-08")]
    min30_cal = [pd.Timestamp(f"{d} {t}") for d in TRADING_DAYS for t in MIN30_TIMES] + [
        pd.Timestamp("2020-01-08 09:30")
    ]
    min1_cal = _build_min1_calendar() + [pd.Timestamp("2020-01-08 09:30")]

    def fake_load_calendar(self, freq, future):
        if freq == "day":
            return day_cal
        if freq == "30min":
            return min30_cal
        if freq == "1min":
            return min1_cal
        raise ValueError(f"Unexpected freq: {freq}")

    saved_calendar_cache = H["c"].od.copy()
    H.clear()
    monkeypatch.setattr(LocalCalendarProvider, "load_calendar", fake_load_calendar)
    monkeypatch.setattr(QlibConfig, "register", _register_offline)
    qlib.init(region="cn", expression_cache=None, dataset_cache=None)
    try:
        yield min30_cal, min1_cal
    finally:
        H.clear()
        H["c"].od.update(saved_calendar_cache)


def test_step_data_cal_range_uses_current_day_on_multiday_calendar(synthetic_calendars):
    exchange_30m = SimpleNamespace(freq="30min")
    common = CommonInfrastructure(trade_exchange=exchange_30m)
    level = LevelInfrastructure()
    cal = TradeCalendarManager(freq="30min", start_time="2020-01-02", end_time="2020-01-03 15:00", level_infra=level)
    level.reset_infra(common_infra=common, trade_calendar=cal)

    assert cal.get_data_cal_range(rtype="step") == (0, 0)
    assert cal.get_data_cal_range(rtype="full") == (0, 15)

    cal.trade_step = 8  # Day 2 09:30
    assert cal.get_data_cal_range(rtype="step") == (0, 0)

    cal.trade_step = 10  # Day 2 10:30
    assert cal.get_data_cal_range(rtype="step") == (2, 2)

    cal.trade_step = 15  # Day 2 14:30
    assert cal.get_data_cal_range(rtype="step") == (7, 7)

    # With a finer 1min exchange, Day 2 10:00..10:29 maps to intraday offsets (30, 59)
    exchange_1m = SimpleNamespace(freq="1min")
    level_1m = LevelInfrastructure()
    cal_1m = TradeCalendarManager(
        freq="30min", start_time="2020-01-02", end_time="2020-01-03 15:00", level_infra=level_1m
    )
    level_1m.reset_infra(common_infra=CommonInfrastructure(trade_exchange=exchange_1m), trade_calendar=cal_1m)
    cal_1m.trade_step = 9  # Day 2 10:00
    assert cal_1m.get_data_cal_range(rtype="step") == (30, 59)
