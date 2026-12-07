# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import sys
from pathlib import Path

import pytest
import requests

sys.path.append(str(Path(__file__).resolve().parent.parent.joinpath("scripts")))

import data_collector.utils as collector_utils  # pylint: disable=C0413

# 4000 valid Shanghai codes, which is above MINIMUM_SYMBOLS_NUM
ALL_CODES = [str(600000 + i) for i in range(4000)]


class FakeResponse:
    def __init__(self, codes):
        self.status_code = 200
        self._codes = codes

    def raise_for_status(self):
        pass

    def json(self):
        return {"data": {"diff": [{"f12": code} for code in self._codes]}}


class FakeEastmoney:
    """Serve the stock list on page 1 and an empty page 2, after raising `failures` errors first."""

    def __init__(self, failures=None, codes=None):
        self.failures = list(failures or [])
        self.codes = ALL_CODES if codes is None else codes
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append({"page": params["pn"], "timeout": timeout})
        if self.failures:
            raise self.failures.pop(0)
        return FakeResponse(self.codes if params["pn"] == 1 else [])


@pytest.fixture(autouse=True)
def isolated_collector(monkeypatch, tmp_path):
    # do not touch the real symbol cache in the user's home directory, and do not sleep
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr(collector_utils, "_HS_SYMBOLS", None)
    monkeypatch.setattr(collector_utils.time, "sleep", lambda *_: None)


def test_requests_have_a_timeout(monkeypatch):
    fake = FakeEastmoney()
    monkeypatch.setattr(collector_utils.requests, "get", fake.get)

    symbols = collector_utils.get_hs_stock_symbols()

    assert len(symbols) == len(ALL_CODES)
    assert all(call["timeout"] is not None for call in fake.calls)
    assert all(call["timeout"] == collector_utils.HS_SYMBOLS_REQUEST_TIMEOUT for call in fake.calls)


def test_retries_after_a_network_error(monkeypatch):
    fake = FakeEastmoney(failures=[requests.exceptions.ConnectionError("connection reset")])
    monkeypatch.setattr(collector_utils.requests, "get", fake.get)

    symbols = collector_utils.get_hs_stock_symbols()

    assert len(symbols) == len(ALL_CODES)
    assert symbols[0] == "600000.ss"


def test_gives_up_after_max_attempts(monkeypatch):
    failures = [requests.exceptions.Timeout("read timed out")] * collector_utils.HS_SYMBOLS_MAX_ATTEMPTS
    fake = FakeEastmoney(failures=failures)
    monkeypatch.setattr(collector_utils.requests, "get", fake.get)

    with pytest.raises(ValueError, match="complete list of stocks is not available"):
        collector_utils.get_hs_stock_symbols()
    assert len(fake.calls) == collector_utils.HS_SYMBOLS_MAX_ATTEMPTS


def test_gives_up_when_the_list_stays_incomplete(monkeypatch):
    fake = FakeEastmoney(codes=ALL_CODES[:100])
    monkeypatch.setattr(collector_utils.requests, "get", fake.get)

    with pytest.raises(ValueError, match="got 100 symbols"):
        collector_utils.get_hs_stock_symbols()
    # each attempt requests page 1 (100 codes) and page 2 (empty)
    assert len(fake.calls) == 2 * collector_utils.HS_SYMBOLS_MAX_ATTEMPTS
