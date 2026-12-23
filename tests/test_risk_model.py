# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import numpy as np
import pandas as pd

from qlib.model.riskmodel import RiskModel


def test_predict_can_reuse_return_frame():
    returns = pd.DataFrame({"A": [0.01, -0.01], "B": [0.02, -0.02]})
    original = returns.copy()
    expected = pd.DataFrame([[1.0, 2.0], [2.0, 4.0]], index=returns.columns, columns=returns.columns)
    model = RiskModel()

    for _ in range(2):
        pd.testing.assert_frame_equal(model.predict(returns, is_price=False), expected)
    pd.testing.assert_frame_equal(returns, original)


def test_predict_accepts_read_only_returns():
    returns = np.array([[0.01, 0.02], [-0.01, -0.02]])
    returns.setflags(write=False)

    covariance = RiskModel().predict(returns, is_price=False)

    np.testing.assert_allclose(covariance, [[1.0, 2.0], [2.0, 4.0]])
