# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import numpy as np
import pandas as pd
import pytest
import torch


@pytest.mark.parametrize("step_len", [3, 5])
def test_predict_uses_channels_first(step_len):
    from qlib.contrib.model.pytorch_tcn_ts import TCN
    from qlib.data.dataset import TSDatasetH
    from qlib.data.dataset.handler import DataHandlerLP

    days = pd.bdate_range("2020-01-02", periods=8)
    observations = pd.DataFrame(
        np.arange(32, dtype=np.float32).reshape(-1, 4),
        index=pd.MultiIndex.from_product([days, ["TEST"]], names=["datetime", "instrument"]),
        columns=pd.MultiIndex.from_tuples([("feature", "x"), ("feature", "y"), ("feature", "z"), ("label", "return")]),
    )
    handler = DataHandlerLP.from_df(observations)
    dataset = TSDatasetH(handler=handler, segments={"test": (days[4], days[-1])}, step_len=step_len)
    model = TCN(d_feat=3, n_chans=3, kernel_size=2, num_layers=1, batch_size=2, GPU=-1, n_jobs=0)
    model.fitted = True
    model_inputs = []
    with model.TCN_model.register_forward_pre_hook(lambda _, args: model_inputs.append(args[0])):
        predictions = model.predict(dataset)

    samples = dataset.prepare("test", col_set=["feature", "label"], data_key=DataHandlerLP.DK_I)
    expected = np.stack([samples[i][:, :-1].T for i in range(len(samples))])
    np.testing.assert_array_equal(torch.cat(model_inputs).numpy(), expected)
    assert predictions.index.equals(observations.index[-4:])
