# Copyright (c) 2026 Camus512.
# Licensed under the MIT License.
"""Example of a two-input Qlib expression with disjoint recent and historical windows."""

from math import isfinite
from numbers import Integral, Real

import numpy as np
import pandas as pd

from qlib.data.base import Expression
from qlib.data.ops import PairOperator


def _parameters(horizon, history, half_life, minimum):
    for name, val in (("horizon", horizon), ("history", history), ("minimum", minimum)):
        if isinstance(val, bool) or not isinstance(val, Integral) or val < 1:
            raise ValueError(f"{name} must be a positive integer")
    if minimum > history:
        raise ValueError("minimum cannot exceed history")
    if isinstance(half_life, bool) or not isinstance(half_life, Real) or not isfinite(half_life) or half_life <= 0:
        raise ValueError("half_life must be positive and finite")
    return int(horizon), int(history), float(half_life), int(minimum)


def _divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)


def _history(valid, gap, day, ends, history, half_life):
    """Return the historical scale and normalized loss of each phase."""
    with np.errstate(over="ignore", under="ignore"):
        weights = np.exp2(-np.arange(min(history, len(valid)), dtype=float) / half_life)

    def weighted(values):
        return np.convolve(values, weights, mode="full")[ends]

    size = (np.abs(gap) + np.abs(day)) * 0.5
    magnitude = weighted(size)
    scale = _divide(magnitude, weighted(valid.astype(float)))
    losses = [np.maximum(-move, 0.0) for move in (gap, day)]
    totals = [weighted(loss) for loss in losses]

    # With a very short half-life, a trailing gap can underflow every
    # weight. Rebase only affected windows, keeping their left edge fixed.
    # Flat bars count toward mass, but cancel from both loss ratios.
    if weights[-1] < np.finfo(float).eps:
        for i in np.flatnonzero(magnitude < np.finfo(float).tiny):
            end = ends[i]
            start = max(0, end - history + 1)
            active = np.flatnonzero(size[start : end + 1])
            if not len(active):
                continue
            last_move = start + active[-1]
            last_valid = start + np.flatnonzero(valid[start : end + 1])[-1]
            mass = np.dot(valid[start : last_valid + 1], weights[last_valid - start :: -1])
            window = slice(start, last_move + 1)
            relative = weights[last_move - start :: -1]
            magnitude[i] = np.dot(size[window], relative)
            scale[i] = magnitude[i] / mass * weights[last_valid - last_move]
            for total, loss in zip(totals, losses):
                total[i] = np.dot(loss[window], relative)

    return scale, [_divide(old, old + magnitude) for old in totals]


def shock_recall(close, opening, horizon=20, history=250, half_life=60, minimum=150):
    """Match downside activity by phase on aligned, ascending daily Series.

    A valid session needs a positive, finite previous close, open and close.
    Missing recent bars invalidate the output. Missing historical bars retain
    their time slots but receive zero mass. Keep the full trading calendar.
    """
    horizon, history, half_life, minimum = _parameters(horizon, history, half_life, minimum)
    if not close.index.equals(opening.index) or not close.index.is_unique or not close.index.is_monotonic_increasing:
        raise ValueError("align both inputs on a unique ascending trading calendar")

    size = len(close)
    result = pd.Series(np.nan, index=close.index, name=close.name, dtype=float)
    if size < horizon + minimum + 1:
        return result

    c = close.to_numpy(dtype=float, na_value=np.nan)
    o = opening.to_numpy(dtype=float, na_value=np.nan)
    good = np.isfinite(c) & (c > 0)
    valid = good & (o > 0) & np.isfinite(o) & np.r_[False, good[:-1]]
    log_close = np.log(np.where(good, c, 1.0))
    log_open = np.log(np.where(valid, o, 1.0))
    gap = np.where(valid, log_open - np.roll(log_close, 1), 0.0)
    day = np.where(valid, log_close - log_open, 0.0)

    # For a score at t, history ends at t - horizon. Include one extra
    # close before the oldest possible return, even for single-date queries.
    counts = np.r_[0, np.cumsum(valid)]
    rows = np.arange(horizon + minimum, size)
    stop = rows - horizon + 1
    complete = counts[rows + 1] - counts[stop] == horizon
    enough = counts[stop] - counts[np.maximum(0, stop - history)] >= minimum
    rows = rows[complete & enough]
    if not len(rows):
        return result

    scale, historical = _history(valid, gap, day, rows - horizon, history, half_life)
    score = np.zeros(len(rows))
    for move, past in zip((gap, day), historical):
        loss = np.maximum(-move, 0.0)
        recent = np.convolve(loss, np.ones(horizon), mode="valid")[rows - horizon + 1] / horizon
        score += _divide(recent, recent + scale) * past
    result.iloc[rows] = 100 * score
    return result


class ShockRecall(PairOperator):
    """Compare overnight and intraday losses using a finite, decaying history.

    Register with custom_ops=[ShockRecall]. Arguments after close and open
    are the recent length, history length, historical half-life and minimum
    valid historical sessions. All lengths use trading sessions.
    """

    def __init__(self, close, opening, horizon=20, history=250, half_life=60, minimum=150):
        if not isinstance(close, Expression) or not isinstance(opening, Expression):
            raise TypeError("close and opening must be expressions")
        super().__init__(close, opening)
        self.params = _parameters(horizon, history, half_life, minimum)
        self.lookback = self.params[0] + self.params[1]

    def __str__(self):
        args = ",".join(map(str, self.params))
        return f"ShockRecall({self.feature_left},{self.feature_right},{args})"

    def _load_internal(self, instrument, start_index, end_index, *args):
        close = self.feature_left.load(instrument, start_index, end_index, *args)
        opening = self.feature_right.load(instrument, start_index, end_index, *args)
        return shock_recall(close, opening, *self.params)

    def get_longest_back_rolling(self):
        return self.lookback + super().get_longest_back_rolling()

    def get_extended_window_size(self):
        left, right = super().get_extended_window_size()
        return left + self.lookback, right
