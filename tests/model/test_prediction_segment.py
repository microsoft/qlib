# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import pandas as pd
import pytest

from qlib.data.dataset import TSDatasetH
from qlib.data.dataset.handler import DataHandlerLP


@pytest.fixture
def dataset():
    index = pd.MultiIndex.from_product(
        [pd.date_range("2024-01-01", periods=6), ["AAA"]], names=["datetime", "instrument"]
    )
    columns = pd.MultiIndex.from_tuples([("feature", "price"), ("label", "return")])
    data = pd.DataFrame(1.0, index=index, columns=columns)
    return TSDatasetH(
        handler=DataHandlerLP.from_df(data),
        segments={"test": ("2024-01-01", "2024-01-02"), "pred": ("2024-01-03", "2024-01-04")},
        step_len=1,
    )


@pytest.fixture(params=["LSTM", "TCN"])
def model(request):
    pytest.importorskip("torch")
    from qlib.contrib.model.pytorch_lstm_ts import LSTM
    from qlib.contrib.model.pytorch_tcn_ts import TCN

    cls = LSTM if request.param == "LSTM" else TCN
    model = cls(d_feat=1, num_layers=1, GPU=-1, n_jobs=0)
    # Only the prediction index matters here, so no training is needed.
    model.fitted = True
    return model


def test_predict_defaults_to_test_segment(model, dataset):
    result = model.predict(dataset)
    pd.testing.assert_index_equal(result.index, dataset.prepare("test").get_index())


@pytest.mark.parametrize("segment", ["pred", slice("2024-01-05", "2024-01-06")])
def test_predict_uses_requested_segment(model, dataset, segment):
    result = model.predict(dataset, segment=segment)
    pd.testing.assert_index_equal(result.index, dataset.prepare(segment).get_index())
