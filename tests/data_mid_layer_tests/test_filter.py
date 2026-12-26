# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from qlib.data import D
from qlib.data.filter import ExpressionDFilter, NameDFilter


def test_name_filter_keeps_listing_gaps_and_dates_outside_its_window(workflow_context):
    dates = workflow_context.calendar
    market = workflow_context.provider_uri / "instruments" / "segmented.txt"
    market.write_text(
        "SZ001\t2020-01-01\t2020-01-10\n"
        "SH002\t2020-01-02\t2020-01-03\n"
        "SH002\t2020-01-08\t2020-01-10\n"
        "SH001\t2020-01-01\t2020-01-10\n"
    )

    def select(rule):
        instruments = D.instruments("segmented", filter_pipe=[rule])
        return D.list_instruments(instruments, start_time=dates[0], end_time=dates[7])

    matching = {
        "SH002": [(dates[1], dates[2]), (dates[5], dates[7])],
        "SH001": [(dates[0], dates[7])],
    }
    assert select(NameDFilter("SH")) == matching
    partial = select(NameDFilter("SH", "2020-01-04", "2020-01-08"))
    assert list(partial) == ["SZ001", "SH002", "SH001"]
    assert partial == {"SZ001": [(dates[0], dates[2]), (dates[6], dates[7])], **matching}


def test_expression_filter_keeps_the_requested_dates(workflow_context):
    first, last = workflow_context.calendar[1:3]
    instruments = D.instruments("all", filter_pipe=[ExpressionDFilter("$close > 0")])
    assert D.list_instruments(instruments, start_time=first, end_time=last) == {
        symbol: [(first, last)] for symbol in workflow_context.instruments
    }
