# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import numpy as np
import pandas as pd
import pytest

from qlib.data.base import Feature
from qlib.data.ops import EMA


class SeriesFeature(Feature):
    def __init__(self, name, values):
        super().__init__(name)
        self.values = values

    def _load_internal(self, instrument, start_index, end_index, freq):
        return pd.Series(self.values, dtype="float64")


@pytest.mark.parametrize(
    "values, expected",
    [
        ([10.0, np.nan, 10.0, 10.0], [10.0, 10.0, 10.0, 10.0]),
        ([2.0, np.nan, 8.0], [2.0, 2.0, 6.8]),
        # Elapsed rows change the expanding decay, even without a new observation.
        ([2.0, 8.0, np.nan, np.nan], [2.0, 6.5, 6.0, 5.75]),
        ([2.0, 4.0, 8.0], [2.0, 3.5, 6.0]),
        ([np.nan, np.nan, 8.0], [np.nan, np.nan, 8.0]),
        ([np.nan, np.nan], [np.nan, np.nan]),
    ],
)
def test_expanding_ema_handles_missing_observations(values, expected):
    feature = SeriesFeature(f"ema_fixture_{values!r}", values)
    actual = EMA(feature, 0).load("synthetic", 0, len(values) - 1, "day")
    np.testing.assert_allclose(actual.to_numpy(), expected, equal_nan=True)
