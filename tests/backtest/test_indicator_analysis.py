# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import pandas as pd
import pytest

from qlib.contrib.evaluate import indicator_analysis


@pytest.mark.parametrize(
    "method, extra, expected_ffr, expected_pa",
    [
        ("mean", {}, 0.875, 0.05),
        ("amount_weighted", {"deal_amount": [-2, 2]}, 0.75, 0.0),
        ("value_weighted", {"value": [300, -100]}, 0.625, -0.05),
    ],
)
def test_indicator_analysis_with_only_selected_weights(method, extra, expected_ffr, expected_pa):
    """Only the selected weights and the order counts are needed."""
    df = pd.DataFrame(
        {"ffr": [0.5, 1.0], "pa": [-0.1, 0.1], "pos": [1.0, 0.0], "count": [1, 3], **extra},
        index=pd.date_range("2025-01-02", periods=2),
    )
    result = indicator_analysis(df, method=method)
    expected = pd.DataFrame({"value": [expected_ffr, expected_pa, 0.25]}, index=["ffr", "pa", "pos"])
    pd.testing.assert_frame_equal(result, expected)


def test_indicator_analysis_rejects_unknown_method_before_reading_weights():
    with pytest.raises(ValueError, match="not supported"):
        indicator_analysis(pd.DataFrame(), method="unknown")
