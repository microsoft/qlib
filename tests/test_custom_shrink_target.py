# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import unittest

import numpy as np

from qlib.model.riskmodel import ShrinkCovEstimator


class TestCustomShrinkTarget(unittest.TestCase):
    def test_repeated_predictions_preserve_target(self):
        returns = np.array([[1.0, -2.0], [-1.0, 2.0], [0.0, 0.0]])
        target = np.array([[2.0, 0.5], [0.5, 3.0]])
        original = target.copy()
        model = ShrinkCovEstimator(alpha=0.25, target=target, scale_return=False)
        expected = 0.75 * np.cov(returns, rowvar=False, bias=True) + 0.25 * original

        for _ in range(2):
            np.testing.assert_allclose(model.predict(returns, is_price=False), expected)
            np.testing.assert_array_equal(target, original)

    def test_read_only_integer_target(self):
        target = np.eye(2, dtype=int)
        target.setflags(write=False)
        model = ShrinkCovEstimator(alpha=1.0, target=target, scale_return=False)
        actual = model.predict(np.zeros((3, 2)), is_price=False)
        np.testing.assert_array_equal(actual, target)
        self.assertFalse(np.shares_memory(actual, target))

    def test_rejects_broadcastable_target(self):
        model = ShrinkCovEstimator(alpha=0.5, target=np.ones((1, 2)))
        with self.assertRaisesRegex(ValueError, "target shape"):
            model.predict(np.zeros((3, 2)), is_price=False)

    def test_custom_target_requires_numeric_alpha(self):
        for method in ("lw", "oas"):
            with self.subTest(method=method), self.assertRaisesRegex(NotImplementedError, "numeric alpha"):
                ShrinkCovEstimator(alpha=method, target=np.eye(2))
