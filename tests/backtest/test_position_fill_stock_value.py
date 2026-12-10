# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
import pandas as pd
import pytest

from qlib.backtest import backtest
from qlib.backtest.position import Position
from qlib.data import D


def get_close(instrument, date):
    return D.features([instrument], ["$close"], date, date)["$close"].iloc[0]


def test_fill_stock_value_uses_latest_close(workflow_context):
    start_time = workflow_context.calendar[20]
    no_price, with_price, another_no_price = workflow_context.instruments[:3]
    position = Position(
        cash=1000.0,
        position_dict={no_price: 100, with_price: {"amount": 10, "price": 1.5}, another_no_price: {"amount": 20}},
    )

    position.fill_stock_value(start_time, freq="day")

    assert position.get_stock_price(no_price) == get_close(no_price, start_time)
    assert position.get_stock_price(another_no_price) == get_close(another_no_price, start_time)
    assert position.get_stock_price(with_price) == 1.5
    assert position.position["now_account_value"] == position.calculate_value()


def test_fill_stock_value_reports_stock_without_recent_close(workflow_context):
    instrument = workflow_context.instruments[0]
    position = Position(position_dict={instrument: 100, "SH699999": 100})

    with pytest.raises(ValueError, match="{'SH699999'} doesn't have close price"):
        position.fill_stock_value(workflow_context.calendar[20], freq="day")


def test_backtest_with_initial_position_without_price(workflow_context):
    calendar, instruments = workflow_context.calendar, workflow_context.instruments
    index = pd.MultiIndex.from_product([calendar, instruments], names=["datetime", "instrument"])
    signal = pd.Series(list(range(len(instruments))) * len(calendar), index=index, dtype=float)

    portfolio_metrics, _ = backtest(
        start_time=calendar[20],
        end_time=calendar[25],
        strategy={
            "class": "TopkDropoutStrategy",
            "module_path": "qlib.contrib.strategy",
            "kwargs": {"signal": signal, "topk": 2, "n_drop": 1},
        },
        executor={
            "class": "SimulatorExecutor",
            "module_path": "qlib.backtest.executor",
            "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True},
        },
        account={"cash": 1e6, instruments[0]: 1000},
        exchange_kwargs={"freq": "day", "deal_price": "close", "limit_threshold": None},
    )

    report = portfolio_metrics["1day"][0]
    assert len(report) == 6
    assert report["account"].notna().all()
