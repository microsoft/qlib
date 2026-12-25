import copy

import pandas as pd
import pytest

import qlib.backtest.position as position_module
from qlib.backtest.account import Account


def _benchmark():
    return pd.Series([0.0, 0.0], index=pd.to_datetime(["2024-01-02", "2024-01-03"]))


def test_first_day_return_includes_initial_holdings_in_base():
    # cash 100k + 1000 shares @ 100; price moves to 101 on the first day.
    # The opening account value is 200k, so the first-day return is
    # 1000 / 200000 = 0.005, not (201000 - 100000) / 100000 = 1.01.
    account = Account(
        init_cash=100_000,
        position_dict={"SH600000": {"amount": 1000, "price": 100.0}},
        benchmark_config={"benchmark": _benchmark()},
    )
    account.current_position.update_stock_price("SH600000", 101.0)
    account.update_portfolio_metrics(pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-02"))

    portfolio_metrics, _ = account.get_portfolio_metrics()
    assert portfolio_metrics["account"].iloc[0] == pytest.approx(201_000)
    assert portfolio_metrics["return"].iloc[0] == pytest.approx(0.005)

    # the second day is still measured against the previous account value
    account.current_position.update_stock_price("SH600000", 102.0)
    account.update_portfolio_metrics(pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-03"))
    portfolio_metrics, _ = account.get_portfolio_metrics()
    assert portfolio_metrics["return"].iloc[1] == pytest.approx(1000 / 201_000)


def test_first_day_return_cash_only_account_unchanged():
    account = Account(
        init_cash=100_000,
        position_dict={},
        benchmark_config={"benchmark": _benchmark()},
    )
    account.update_portfolio_metrics(pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-02"))

    portfolio_metrics, _ = account.get_portfolio_metrics()
    assert portfolio_metrics["account"].iloc[0] == pytest.approx(100_000)
    assert portfolio_metrics["return"].iloc[0] == pytest.approx(0.0)


def _account_with_holdings(init_cash=100_000, amount=1000, price=100.0):
    return Account(
        init_cash=init_cash,
        position_dict={"SH600000": {"amount": amount, "price": price}},
        benchmark_config={"benchmark": _benchmark()},
    )


def test_first_day_turnover_and_cost_rates_use_opening_value():
    # return, turnover and cost rates all divide by last_account_value, so on
    # the first day all three must use the opening value (200k), not init_cash.
    account = _account_with_holdings()
    # simulate trades executed during the first day
    account.accum_info.add_turnover(20_000)
    account.accum_info.add_cost(200)
    account.current_position.update_stock_price("SH600000", 101.0)
    account.update_portfolio_metrics(pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-02"))

    portfolio_metrics, _ = account.get_portfolio_metrics()
    assert portfolio_metrics["turnover"].iloc[0] == pytest.approx(20_000 / 200_000)
    assert portfolio_metrics["cost"].iloc[0] == pytest.approx(200 / 200_000)
    # return includes the cost add-back: (1000 earning + 200 cost) / 200000
    assert portfolio_metrics["return"].iloc[0] == pytest.approx(1200 / 200_000)


def test_first_day_return_zero_cash_with_holdings():
    # init_cash=0 used to divide by zero on the first day; the opening value
    # is the holdings value alone.
    account = _account_with_holdings(init_cash=0)
    account.current_position.update_stock_price("SH600000", 101.0)
    account.update_portfolio_metrics(pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-02"))

    portfolio_metrics, _ = account.get_portfolio_metrics()
    assert portfolio_metrics["account"].iloc[0] == pytest.approx(101_000)
    assert portfolio_metrics["return"].iloc[0] == pytest.approx(0.01)


def test_missing_price_holdings_fall_back_to_cash_base():
    # No start_time in benchmark_config, so fill_stock_value is not called and
    # the price is still unknown at reset: capture must not crash, and the
    # base falls back to init_cash (the previous behaviour).
    for position_dict in (
        {"SH600000": {"amount": 1000}},  # price key missing -> KeyError
        {"SH600000": {"amount": 1000, "price": None}},  # price None -> TypeError
        {"SH600000": {"amount": 1000, "price": float("nan")}},  # non-finite value
    ):
        account = Account(
            init_cash=100_000,
            position_dict=position_dict,
            benchmark_config={"benchmark": _benchmark()},
        )
        assert account._init_account_value == pytest.approx(100_000)


def test_missing_price_data_still_raises_value_error():
    # With start_time set, fill_stock_value looks the price up and deliberately
    # raises ValueError when there is no close price in the lookback window.
    # That data error must not be swallowed by the opening-value fallback.
    class _NoData:
        @staticmethod
        def features(*args, **kwargs):
            index = pd.MultiIndex.from_tuples([], names=["instrument", "datetime"])
            return pd.DataFrame({"$close": []}, index=index)

    original_d = position_module.D
    position_module.D = _NoData
    try:
        with pytest.raises(ValueError, match="doesn't have close price"):
            Account(
                init_cash=100_000,
                position_dict={"SH600000": {"amount": 1000}},
                benchmark_config={"benchmark": _benchmark(), "start_time": "2024-01-02"},
            )
    finally:
        position_module.D = original_d


def test_non_positive_opening_value_rates_use_cash_denominator():
    # Net short holdings make the opening value zero/negative. It stays the
    # earning base, but the rate denominator falls back to init_cash so the
    # sign of the first-day return is not flipped.
    for amount, opening_value, expected_return in (
        (-1000, 0.0, 0.01),  # short 1000 @ 100 vs 100k cash; price 99 -> gain 1k
        (-2000, -100_000.0, 0.02),  # short 2000 @ 100 vs 100k cash; price 99 -> gain 2k
    ):
        account = _account_with_holdings(amount=amount)
        assert account._init_account_value == pytest.approx(opening_value)
        account.current_position.update_stock_price("SH600000", 99.0)
        account.update_portfolio_metrics(pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-02"))
        portfolio_metrics, _ = account.get_portfolio_metrics()
        assert portfolio_metrics["return"].iloc[0] == pytest.approx(expected_return)


def test_zero_account_value_does_not_crash():
    account = _account_with_holdings(init_cash=0, amount=0)
    account.update_portfolio_metrics(pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-02"))
    portfolio_metrics, _ = account.get_portfolio_metrics()
    assert portfolio_metrics["return"].iloc[0] == pytest.approx(0.0)
    assert portfolio_metrics["turnover"].iloc[0] == pytest.approx(0.0)
    assert portfolio_metrics["cost"].iloc[0] == pytest.approx(0.0)


def test_re_reset_recaptures_opening_value():
    account = _account_with_holdings()
    account.current_position.update_stock_price("SH600000", 101.0)
    account.update_portfolio_metrics(pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-02"))

    # price moves further, then the report is reset: the new first record must
    # be measured against the value at reset time, not the stale opening value
    account.current_position.update_stock_price("SH600000", 110.0)
    account.reset()
    assert account._init_account_value == pytest.approx(210_000)
    account.update_portfolio_metrics(pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-03"))
    portfolio_metrics, _ = account.get_portfolio_metrics()
    assert portfolio_metrics["return"].iloc[0] == pytest.approx(0.0)


def test_nested_shallow_copy_reset_captures_current_value():
    # NestedExecutor shallow-copies the account (position shared) and calls
    # reset on the copy; the copy's first record must use the account value at
    # copy/reset time, and the outer account's base must stay untouched.
    account = _account_with_holdings()
    account.current_position.update_stock_price("SH600000", 110.0)

    inner_account = copy.copy(account)
    inner_account.reset(freq="day")
    assert inner_account._init_account_value == pytest.approx(210_000)
    assert account._init_account_value == pytest.approx(200_000)

    inner_account.update_portfolio_metrics(pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-02"))
    portfolio_metrics, _ = inner_account.get_portfolio_metrics()
    assert portfolio_metrics["return"].iloc[0] == pytest.approx(0.0)


def test_inf_position_account_construction_does_not_crash():
    # InfPosition.calculate_value raises NotImplementedError; capturing the
    # opening value must fall back to init_cash instead of breaking Account
    # construction (regression caught by fork CI in test_soft_topk).
    account = Account(
        init_cash=100_000,
        position_dict={},
        benchmark_config={"benchmark": _benchmark()},
        pos_type="InfPosition",
    )
    assert account._init_account_value == pytest.approx(100_000)
