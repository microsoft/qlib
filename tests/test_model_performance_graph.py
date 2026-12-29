# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import pandas as pd
import pytest


@pytest.mark.parametrize("graphs", [["group_return", "pred_turnover"], ["pred_turnover", "group_return"]])
def test_reverse_scores_are_independent_of_graph_order(graphs):
    pytest.importorskip("plotly")
    from qlib.contrib.report.analysis_model import model_performance_graph

    index = pd.MultiIndex.from_product(
        [pd.date_range("2024-01-02", periods=2), list("ABCDEF")], names=["datetime", "instrument"]
    )
    predictions = pd.DataFrame(
        {
            "score": [6, 5, 4, 3, 2, 1, 6, 5, 2, 4, 3, 1],
            "label": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06] * 2,
        },
        index=index,
    )
    original = predictions.copy()
    figures = model_performance_graph(predictions, N=3, reverse=True, graph_names=graphs, show_notebook=False)

    # With reversed scores, the top pair changes from EF to CF and the bottom stays AB.
    turnover = next(fig for fig in figures if fig.layout.title.text == "Top-Bottom Turnover")
    assert {trace.name: trace.y[-1] for trace in turnover.data} == {"Top": 0.5, "Bottom": 0.0}
    cumulative = next(fig for fig in figures if fig.layout.title.text == "Cumulative Return")
    spread = next(trace for trace in cumulative.data if trace.name == "long-short")
    assert spread.y[-1] == pytest.approx(0.04 + 0.03)
    pd.testing.assert_frame_equal(predictions, original)
