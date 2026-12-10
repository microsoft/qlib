# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
import numpy as np
import pandas as pd
import pytest

from qlib.contrib.model.linear import LinearModel
from qlib.data.dataset.weight import Reweighter


class FrameDataset:
    """A minimal dataset that always returns the given data."""

    def __init__(self, df):
        self.df = df

    def prepare(self, segments, col_set, data_key):
        return self.df[col_set]


class ColumnReweighter(Reweighter):
    """Use a pre-computed series as the sample weights."""

    def __init__(self, weight):
        self.weight = weight

    def reweight(self, data):
        return self.weight.loc[data.index]


@pytest.fixture
def data():
    random = np.random.RandomState(0)
    x = random.normal(size=(200, 4))
    # The second coefficient is negative, so the constraint of nnls is active.
    y = x @ np.array([1.0, -0.5, 2.0, 0.3]) + 0.7 + random.normal(size=200)
    columns = pd.MultiIndex.from_tuples([("feature", f"F{i}") for i in range(4)] + [("label", "LABEL0")])
    return pd.DataFrame(np.c_[x, y], columns=columns)


@pytest.mark.parametrize("fit_intercept", [False, True])
def test_nnls_weight_is_equivalent_to_repeating_samples(data, fit_intercept):
    weight = pd.Series(np.random.RandomState(1).randint(0, 4, len(data)), index=data.index)
    repeated = data.loc[data.index.repeat(weight)].reset_index(drop=True)

    weighted_model = LinearModel(estimator="nnls", fit_intercept=fit_intercept)
    weighted_model.fit(FrameDataset(data), reweighter=ColumnReweighter(weight))
    repeated_model = LinearModel(estimator="nnls", fit_intercept=fit_intercept).fit(FrameDataset(repeated))
    unweighted_model = LinearModel(estimator="nnls", fit_intercept=fit_intercept).fit(FrameDataset(data))

    np.testing.assert_allclose(weighted_model.coef_, repeated_model.coef_)
    np.testing.assert_allclose(weighted_model.intercept_, repeated_model.intercept_)
    assert (weighted_model.coef_ >= 0).all()
    assert not np.allclose(weighted_model.coef_, unweighted_model.coef_)


@pytest.mark.parametrize("fit_intercept", [False, True])
def test_nnls_uniform_weight_does_not_change_result(data, fit_intercept):
    weight = pd.Series(2.5, index=data.index)

    weighted_model = LinearModel(estimator="nnls", fit_intercept=fit_intercept)
    weighted_model.fit(FrameDataset(data), reweighter=ColumnReweighter(weight))
    unweighted_model = LinearModel(estimator="nnls", fit_intercept=fit_intercept).fit(FrameDataset(data))

    np.testing.assert_allclose(weighted_model.coef_, unweighted_model.coef_)
    np.testing.assert_allclose(weighted_model.intercept_, unweighted_model.intercept_)
