# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
from copy import deepcopy

import pandas as pd

from qlib.backtest import backtest
from qlib.backtest.decision import Order
from qlib.backtest.position import Position


def test_position_does_not_mutate_position_dict():
    position_dict = {"SH600000": {"amount": 100, "price": 10.0}, "SH600001": 50}
    expected = deepcopy(position_dict)

    position = Position(cash=1000.0, position_dict=position_dict)
    position.update_stock_price("SH600000", 20.0)
    order = Order(
        stock_id="SH600000",
        amount=40,
        direction=Order.SELL,
        start_time=pd.Timestamp("2020-01-02"),
        end_time=pd.Timestamp("2020-01-02"),
    )
    position.update_order(order, trade_val=800.0, cost=0.0, trade_price=20.0)

    assert position.get_stock_amount("SH600000") == 60
    assert position_dict == expected


def test_backtest_can_reuse_account_dict(workflow_context):
    calendar, instruments = workflow_context.calendar, workflow_context.instruments
    # The initial holding (the first instrument) always has the lowest score, so the backtest has to sell it.
    index = pd.MultiIndex.from_product([calendar, instruments], names=["datetime", "instrument"])
    signal = pd.Series(list(range(len(instruments))) * len(calendar), index=index, dtype=float)
    account = {"cash": 1e6, instruments[0]: {"amount": 1000, "price": 20.0}}
    expected = deepcopy(account)

    def run():
        portfolio_metrics, _ = backtest(
            start_time=calendar[20],
            end_time=calendar[30],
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
            account=account,
            exchange_kwargs={"freq": "day", "deal_price": "close", "limit_threshold": None},
        )
        return portfolio_metrics["1day"][0]

    first = run()
    assert first["turnover"].sum() > 0
    assert account == expected
    pd.testing.assert_frame_equal(first, run())
