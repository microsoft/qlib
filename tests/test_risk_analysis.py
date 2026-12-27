# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import numpy as np
import pandas as pd
import pytest

from qlib.contrib.evaluate import risk_analysis


@pytest.mark.parametrize("gap", [0, 1, 3])
def test_product_risk_uses_observed_returns(gap):
    # Three observations form one year. Missing returns are not zero-return days.
    returns = [0.10, -0.05, 0.08]
    returns.insert(gap, np.nan)
    r = pd.Series(returns, index=pd.date_range("2024-01-01", periods=4))
    risk = risk_analysis(r, N=3, freq=None, mode="product")["risk"]
    growth = 1.10 * 0.95 * 1.08
    mean = growth ** (1 / 3) - 1
    std = np.std(np.log([1.10, 0.95, 1.08]), ddof=1)
    assert risk["annualized_return"] == pytest.approx(growth - 1)
    assert risk["mean"] == pytest.approx(mean)
    assert risk["std"] == pytest.approx(std)
    assert risk["information_ratio"] == pytest.approx(mean / std * np.sqrt(3))
    assert risk["max_drawdown"] == pytest.approx(-0.05)
    assert r.isna().sum() == 1


def test_zero_is_an_observed_return():
    r = pd.Series([0.10, 0.0, -0.05, 0.08])
    risk = risk_analysis(r, N=3, freq=None, mode="product")["risk"]
    assert risk["annualized_return"] == pytest.approx((1.10 * 0.95 * 1.08) ** (3 / 4) - 1)


@pytest.mark.parametrize("values", [[], [np.nan, np.nan]])
def test_no_observations_matches_sum_mode(values):
    r = pd.Series(values, dtype=float)
    product = risk_analysis(r, mode="product")
    pd.testing.assert_frame_equal(product, risk_analysis(r, mode="sum"))
    assert product["risk"].isna().all()
