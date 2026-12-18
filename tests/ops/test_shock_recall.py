# Copyright (c) 2026 Camus512.
# Licensed under the MIT License.
import math

import numpy as np
import pandas as pd
import pytest

from examples.shock_recall.shock_recall import ShockRecall, shock_recall
from qlib.config import C
from qlib.data import D
from qlib.data.base import Feature
from qlib.data.ops import Operators, Ref, register_all_ops


def reference(close, opening, t, horizon, history, half_life, minimum):
    """Independent scalar calculation for a single query date."""

    def phase(i):
        prices = (close[i - 1], opening[i], close[i])
        if not all(math.isfinite(p) and p > 0 for p in prices):
            return None
        return math.log(prices[1] / prices[0]), math.log(prices[2] / prices[1])

    stop = t - horizon
    if stop < minimum:
        return np.nan
    recent = [phase(i) for i in range(stop + 1, t + 1)]
    if None in recent:
        return np.nan
    old = [(phase(stop - k), 2 ** (-k / half_life)) for k in range(min(history, stop))]
    old = [(r, w) for r, w in old if r is not None]
    if len(old) < minimum:
        return np.nan
    mass = sum(w for r, w in old)
    scale = sum((abs(r[0]) + abs(r[1])) * w for r, w in old) / (2 * mass)

    def normalize(x):
        return x / (x + scale) if x + scale else 0.0

    total = 0.0
    for i in (0, 1):
        now = sum(max(0, -r[i]) for r in recent) / horizon
        past = sum(w * max(0, -r[i]) for r, w in old) / mass
        total += normalize(now) * normalize(past)
    return 100 * total


@pytest.fixture
def prices():
    rng = np.random.default_rng(727)
    close = pd.Series(np.exp(rng.normal(0, 0.02, 480).cumsum()))
    return close, close * np.exp(rng.normal(0, 0.018, 480))


@pytest.mark.parametrize("params", [(1, 1, 1, 1), (5, 30, 10, 17), (20, 250, 60, 150)])
def test_matches_reference(prices, params):
    c, o = prices
    c.iloc[[11, 33, 98, 156]] = np.nan
    o.iloc[[5, 6, 29, 140, 318]] = np.nan
    actual = shock_recall(c, o, *params)
    expected = [reference(c.values, o.values, t, *params) for t in range(len(c))]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9, equal_nan=True)
    assert actual.dropna().between(0, 100).all()


def test_equal_closes_different_loss_timing():
    c = pd.Series(100.0, index=range(300))
    o = pd.Series(98.0, index=c.index)
    assert shock_recall(c, o).iloc[-1] == pytest.approx(25)
    o.iloc[-20:] = 102
    assert shock_recall(c, o).iloc[-1] == 0
    assert shock_recall(c, c).iloc[-1] == 0


@pytest.mark.parametrize("last_open,expected", [(np.nan, 25.0), (100.0, 50.0)])
def test_short_half_life(last_open, expected):
    # A missing last bar leaves the earlier move as the only observation.
    # A flat last bar counts toward the mean, driving the scale toward zero.
    c = pd.Series([100.0] * 4)
    o = pd.Series([100.0, 98.0, last_open, 98.0])
    score = shock_recall(c, o, horizon=1, history=2, half_life=0.0005, minimum=1)
    assert score.iloc[-1] == pytest.approx(expected)


def test_window_and_scale(prices):
    c, o = prices
    assert shock_recall(c[:0], o[:0]).empty
    scores = shock_recall(c, o)
    assert scores.first_valid_index() == 170
    np.testing.assert_allclose(scores, shock_recall(200 * c, 200 * o), atol=1e-10, rtol=0)
    # One full input window is enough. Later prices cannot affect an earlier score.
    assert scores.iloc[350] == pytest.approx(shock_recall(c.iloc[80:351], o.iloc[80:351]).iloc[-1])
    c.iloc[380:] = 300
    o.iloc[380:] = 400
    pd.testing.assert_series_equal(scores[:380], shock_recall(c, o)[:380], check_exact=True)


@pytest.mark.parametrize("bad", [np.nan, np.inf, 0, -1])
def test_broken_close_invalidates_two_returns(prices, bad):
    c, o = prices
    c.iloc[305] = bad
    scores = shock_recall(c, o)
    assert scores.iloc[305:326].isna().all()
    assert np.isfinite(scores.iloc[326])


def test_parameters_and_input_windows(prices):
    c, o = prices
    for args in ({"minimum": 251}, {"half_life": np.nan}, {"horizon": 0}, {"history": 3.2}, {"half_life": True}):
        with pytest.raises(ValueError):
            shock_recall(c, o, **args)
    with pytest.raises(ValueError):
        shock_recall(c, o[1:])
    with pytest.raises(ValueError):
        shock_recall(c[::-1], o[::-1])
    with pytest.raises(TypeError):
        ShockRecall(Feature("close"), 5)
    expr = ShockRecall(Feature("close"), Ref(Feature("open"), 2))
    assert expr.get_extended_window_size() == (272, 0)
    assert expr.get_longest_back_rolling() == 272
    assert ShockRecall(Ref(Feature("close"), -1), Feature("open")).get_extended_window_size() == (270, 1)


def test_query_slices_and_cache_keys(workflow_context):
    market = workflow_context
    codes = market.instruments[:2]
    fields = ["ShockRecall($close,$open)", "ShockRecall($close,$open,5,30,10,17)"]
    Operators.register([ShockRecall])
    try:
        raw = D.features(codes, ["$close", "$open"])
        full = D.features(codes, fields)
        for code in codes:
            frame = raw.loc[code].astype(float)
            for field, params in zip(fields, [(), (5, 30, 10, 17)]):
                expected = shock_recall(frame["$close"], frame["$open"], *params)
                assert expected.notna().any()
                np.testing.assert_allclose(full.loc[code, field], expected, atol=1e-5, rtol=0)
        for start, end in [(100, 220), (170, 170), (259, 259)]:
            left, right = market.calendar[start], market.calendar[end]
            part = D.features(codes, fields, start_time=left, end_time=right)
            pd.testing.assert_frame_equal(part, full.loc[pd.IndexSlice[:, left:right], :], check_exact=True)
    finally:
        register_all_ops(C)
