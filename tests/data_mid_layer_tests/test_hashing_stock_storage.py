# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import pandas as pd
import pytest

from qlib.data.dataset.storage import HashingStockStorage, NaiveDFStorage


@pytest.mark.parametrize("time_first", [True, False])
def test_hash_storage_respects_datetime_selectors(time_first):
    days = pd.date_range("2024-01-01", periods=4)
    index = pd.MultiIndex.from_tuples(
        [("A", days[0]), ("A", days[1]), ("A", days[3]), ("B", days[1]), ("B", days[2])],
        names=["instrument", "datetime"],
    )
    frame = pd.DataFrame({("feature", "price"): range(5), ("label", "return"): range(5)}, index=index)
    if time_first:
        frame = frame.swaplevel().sort_index()
    hashed = HashingStockStorage(frame)
    plain = NaiveDFStorage(frame)
    for selector in [days[0], "2024-01-02", slice(days[1], days[3]), slice("2025", "2026")]:
        pd.testing.assert_frame_equal(hashed.fetch(selector), plain.fetch(selector))
        level = frame.index.names.index("datetime")
        pd.testing.assert_frame_equal(
            hashed.fetch(selector, level=level, col_set="feature"),
            plain.fetch(selector, level=level, col_set="feature"),
        )

    selected = days[[0, 2]]
    pd.testing.assert_frame_equal(hashed.fetch(selected), plain.fetch(selected, fetch_orig=False))
    pd.testing.assert_frame_equal(hashed.fetch("A", level="instrument"), plain.fetch("A", level="instrument"))
    pair = (slice(days[1], days[3]), "A") if time_first else ("A", slice(days[1], days[3]))
    pd.testing.assert_frame_equal(hashed.fetch(pair, level=None), plain.fetch(pair, level=None))
