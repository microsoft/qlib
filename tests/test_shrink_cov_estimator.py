# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import unittest

import numpy as np

from qlib.model.riskmodel import ShrinkCovEstimator


class TestShrinkCovEstimator(unittest.TestCase):
    def setUp(self):
        self.estimator = ShrinkCovEstimator(alpha="oas", scale_return=False)

    def test_oas_two_assets(self):
        # S = diag(9, 1). Equation (23) of Chen et al. gives alpha = 100 / 128.
        returns = np.array([[3, 1], [3, -1], [-3, 1], [-3, -1]])
        cov = self.estimator.predict(returns, is_price=False)
        np.testing.assert_allclose(cov, np.diag([5.875, 4.125]))

    def test_oas_correlated_assets(self):
        # S is all ones. With n = 4 and p = 3, alpha = 12 / 26.
        returns = np.array([[1, 1, 1], [-1, -1, -1]] * 2)
        cov = self.estimator.predict(returns, is_price=False)
        expected = np.full((3, 3), 7 / 13)
        np.fill_diagonal(expected, 1)
        np.testing.assert_allclose(cov, expected)

    def test_oas_caps_shrinkage_at_one(self):
        # S = diag(4, 1). The uncapped ratio is 25 / 18.
        returns = np.array([[2, 1], [2, -1], [-2, 1], [-2, -1]])
        cov = self.estimator.predict(returns, is_price=False)
        np.testing.assert_allclose(cov, 2.5 * np.eye(2))

    def test_oas_spherical_covariance(self):
        for returns in (np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]]), np.zeros((4, 2))):
            with self.subTest(returns=returns), np.errstate(divide="raise", invalid="raise"):
                cov = self.estimator.predict(returns, is_price=False)
                np.testing.assert_allclose(cov, returns.T @ returns / len(returns))
