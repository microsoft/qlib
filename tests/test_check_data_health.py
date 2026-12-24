# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from pathlib import Path

import pandas as pd
import pytest


@pytest.mark.parametrize(
    "column,values,date,change",
    [
        ("close", [1, 2, 8], "2024-01-03", 3.0),
        ("volume", [1, 5, 50], "2024-01-03", 9.0),
        ("close", [10, 16, 2], "2024-01-03", 0.875),
        ("close", [1, 2, 4], "2024-01-02", 1.0),
    ],
)
def test_large_step_reports_first_peak(column, values, date, change, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_data_health import DataHealthChecker

    monkeypatch.setattr("qlib.init", lambda **kwargs: None)
    monkeypatch.setattr(DataHealthChecker, "load_qlib_data", lambda self: None)
    checker = DataHealthChecker(qlib_dir=".")
    index = pd.MultiIndex.from_product([["A"], pd.date_range("2024-01-01", periods=len(values))])
    checker.data["A"] = pd.DataFrame({column: values}, index=index)

    result = checker.check_large_step_changes()

    assert result.loc["A"].to_dict() == {"col_name": column, "date": date, "pct_change": change}
