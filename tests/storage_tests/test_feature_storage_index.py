# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""
``FileFeatureStorage.__getitem__`` reads the header and the length from one open handle, and
``DatasetProvider.inst_calculator`` indexes a cached ``DatetimeIndex``. These tests build a tiny provider
directory (no download) and check both against values computed directly from the arrays.
"""

import numpy as np
import pandas as pd
import pytest

import qlib
from qlib.data import D
from qlib.data.storage.file_storage import FileFeatureStorage

CALENDAR = pd.bdate_range("2020-01-01", periods=30)
# instrument -> (first calendar index, values, span in instruments/all.txt)
DATA = {
    "sh600000": (0, np.arange(30, dtype="<f4") + 1.0, (0, 29)),
    "sz000001": (5, np.array([np.nan if i % 7 == 0 else 100.0 + i for i in range(20)], dtype="<f4"), (5, 24)),
    "sz000002": (3, np.arange(10, dtype="<f4") * 2.0, (6, 12)),  # span narrower than the data
}


@pytest.fixture(scope="module")
def provider(tmp_path_factory):
    root = tmp_path_factory.mktemp("qlib_data")
    (root / "calendars").mkdir()
    (root / "calendars" / "day.txt").write_text("\n".join(CALENDAR.strftime("%Y-%m-%d")) + "\n")
    (root / "instruments").mkdir()
    rows = []
    for inst, (first, values, (b, e)) in DATA.items():
        (root / "features" / inst).mkdir(parents=True)
        np.hstack([[first], values]).astype("<f4").tofile(root / "features" / inst / "close.day.bin")
        rows.append(f"{inst.upper()}\t{CALENDAR[b]:%Y-%m-%d}\t{CALENDAR[e]:%Y-%m-%d}")
    (root / "instruments" / "all.txt").write_text("\n".join(rows) + "\n")
    qlib.init(provider_uri=str(root), region="cn", kernels=1, expression_cache=None, dataset_cache=None)
    return root


def test_getitem_matches_the_array(provider):
    first, values, _ = DATA["sz000001"]
    storage = FileFeatureStorage(instrument="sz000001", field="close", freq="day", provider_uri={"day": str(provider)})
    assert storage.start_index == first and storage.end_index == first + len(values) - 1
    end = first + len(values)

    def expect(lo, hi):
        lo, hi = max(lo, first), min(hi, end)
        return (values[lo - first : hi - first] if hi > lo else values[:0]), lo

    for lo, hi in [(None, None), (0, 3), (0, 8), (first, end), (7, 12), (12, 100), (end, end + 3), (3, 2)]:
        got = storage[lo:hi]
        want, si = expect(first if lo is None else lo, end if hi is None else hi)
        np.testing.assert_array_equal(got.to_numpy(), want)
        if len(want):
            assert got.index.equals(pd.RangeIndex(si, si + len(want)))
    assert storage[first + 2] == (first + 2, float(values[2]))
    with pytest.raises(IndexError):
        storage[first - 1]  # pylint: disable=W0104
    missing = FileFeatureStorage(instrument="sz999999", field="close", freq="day", provider_uri={"day": str(provider)})
    assert missing[0:5].empty and missing[3] == (None, None)


def test_features_index_is_the_calendar(provider):
    df = D.features(D.instruments("all"), ["$close"], start_time=CALENDAR[2], end_time=CALENDAR[20])
    assert df.index.get_level_values("datetime").dtype == np.dtype("datetime64[ns]")
    for inst, (first, values, (b, e)) in DATA.items():
        got = df.loc[inst.upper(), "$close"]
        lo, hi = max(first, b, 2), min(first + len(values) - 1, e, 20)
        want = pd.Series(values[lo - first : hi - first + 1], index=CALENDAR[lo : hi + 1])
        np.testing.assert_array_equal(got.to_numpy(), want.to_numpy())
        assert pd.DatetimeIndex(got.index).equals(want.index)
