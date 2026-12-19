# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Regression tests for the expanding-mode EMA (``EMA(x, 0)``) with missing values.

The expanding branch used ``np.nansum(w * x)`` over weights normalized over the
whole window, so a missing observation lost its contribution to the numerator
while keeping its weight in the denominator.  On a constant series with a gap,
every later output was pulled below the constant (see microsoft/qlib#2434).
"""

import unittest

import numpy as np
import pandas as pd

from qlib.data.base import Feature
from qlib.data.ops import EMA


class _ArrayFeature(Feature):
    """A feature backed by an in-memory array, no data provider needed."""

    def __init__(self, values):
        self.values = np.asarray(values, dtype="float64")
        super().__init__(name="fixture")

    def _load_internal(self, instrument, start_index, end_index, freq):
        return pd.Series(self.values[start_index : end_index + 1])


def _run_ema(values, n):
    length = len(values)
    expr = EMA(_ArrayFeature(values), n)
    return expr.load("synthetic", 0, length - 1, "day").to_numpy()


class TestEMAExpanding(unittest.TestCase):
    def test_constant_with_gap_stays_constant(self):
        # [10, NaN, 10, 10]: every output must remain 10 (issue #2434)
        res = _run_ema([10.0, np.nan, 10.0, 10.0], 0)
        np.testing.assert_allclose(res, [10.0, 10.0, 10.0, 10.0])

    def test_fixed_span_control_unchanged(self):
        # The fixed-span branch already handled gaps correctly
        res = _run_ema([10.0, np.nan, 10.0, 10.0], 3)
        np.testing.assert_allclose(res, [10.0, 10.0, 10.0, 10.0])

    def test_gap_free_matches_closed_form(self):
        # On gap-free input the expanding output must equal its closed form
        x = np.array([3.0, 1.0, 4.0, 1.5, 2.0, 5.0, 0.5])
        res = _run_ema(x, 0)
        expected = np.empty_like(x)
        for i in range(len(x)):
            a = 1 - 2 / (1 + i + 1)
            w = a ** np.arange(i + 1)[::-1]
            expected[i] = (w * x[: i + 1]).sum() / w.sum()
        np.testing.assert_allclose(res, expected)

    def test_output_within_window_bounds(self):
        # A weighted average of observed values must stay inside the
        # running min/max of the observations seen so far
        x = np.array([5.0, 12.0, 3.0, 9.0, 7.0])
        res = _run_ema(x, 0)
        self.assertTrue(((res >= np.minimum.accumulate(x)) & (res <= np.maximum.accumulate(x))).all())

    def test_leading_nan_window_is_nan(self):
        # An all-NaN expanding window yields NaN instead of the old 0.0
        res = _run_ema([np.nan, 10.0, 10.0], 0)
        self.assertTrue(np.isnan(res[0]))
        np.testing.assert_allclose(res[1:], [10.0, 10.0])


if __name__ == "__main__":
    unittest.main()
