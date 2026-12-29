# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import pytest

from qlib.config import C
from qlib.data import data
from qlib.data.cache import MemCache


@pytest.mark.parametrize("frequencies", [("day", "1min"), ("1min", "day")])
def test_instrument_cache_distinguishes_frequencies(tmp_path, monkeypatch, frequencies):
    symbols = {"day": "DAILY", "1min": "MINUTE"}
    for freq, symbol in symbols.items():
        root = tmp_path / freq
        (root / "instruments").mkdir(parents=True)
        (root / "calendars").mkdir()
        (root / "calendars" / f"{freq}.txt").write_text("2024-01-02\n", encoding="utf-8")
        (root / "instruments" / "all.txt").write_text(f"{symbol}\t2024-01-02\t2024-01-03\n", encoding="utf-8")

    monkeypatch.setitem(C, "provider_uri", {freq: str(tmp_path / freq) for freq in symbols})
    monkeypatch.setitem(C._config, "mount_path", None)
    monkeypatch.setitem(C._config, "region", "cn")
    monkeypatch.setattr(data, "H", MemCache())
    monkeypatch.setattr("qlib.data.storage.file_storage.H", data.H)
    monkeypatch.setattr(data, "Cal", data.LocalCalendarProvider())
    provider = data.LocalInstrumentProvider()
    market = provider.instruments("all")
    for freq in frequencies:
        assert provider.list_instruments(market, freq=freq, as_list=True) == [symbols[freq]]
