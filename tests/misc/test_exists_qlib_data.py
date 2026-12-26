# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from qlib.utils import exists_qlib_data


def test_exists_qlib_data_checks_each_frequency_and_instrument(tmp_path):
    calendars = tmp_path / "calendars"
    calendars.mkdir()
    (calendars / "day.txt").touch()
    (calendars / "1min.txt").touch()
    (calendars / "week_future.txt").touch()
    instruments = tmp_path / "instruments"
    instruments.mkdir()
    (instruments / "all.txt").write_text("SH600000\t2020-01-01\t2020-01-02\n")
    stock = tmp_path / "features" / "sh600000"
    stock.mkdir(parents=True)
    (stock / "close.day.bin").touch()

    assert not exists_qlib_data(tmp_path)
    (stock / "close.1min.bin").touch()
    assert exists_qlib_data(tmp_path)

    stock.rename(stock.with_name("sh600001"))
    assert not exists_qlib_data(tmp_path)
