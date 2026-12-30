# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2] / "scripts"))
from check_data_health import DataHealthChecker  # pylint: disable=E0401,C0413


def _write_csv(path, close):
    n = len(close)
    df = pd.DataFrame({"open": [10.0] * n, "high": [10.0] * n, "low": [10.0] * n, "close": close})
    df["volume"] = 100.0
    df["factor"] = 1.0
    df.to_csv(path / "sh600000.csv", index=False)


def test_missing_data_is_reported(tmp_path, capsys):
    """Missing data is reported when it is the only problem."""
    _write_csv(tmp_path, [10.0, None, 10.0])
    DataHealthChecker(csv_path=str(tmp_path)).check_data()
    out = capsys.readouterr().out
    assert "Summary of data health check (1 files checked)" in out
    assert "sh600000.csv" in out


def test_no_summary_without_problems(tmp_path, capsys):
    _write_csv(tmp_path, [10.0, 10.0, 10.0])
    DataHealthChecker(csv_path=str(tmp_path)).check_data()
    assert "Summary of data health check" not in capsys.readouterr().out
