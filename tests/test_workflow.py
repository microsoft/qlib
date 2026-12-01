# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
import unittest
from pathlib import Path
import shutil

from mlflow.tracking import MlflowClient

from qlib.workflow import R
from qlib.workflow.recorder import MLflowRecorder
from qlib.tests import TestAutoData


def test_metric_histories(tmp_path):
    uri = (tmp_path / "mlruns").as_uri()
    client = MlflowClient(tracking_uri=uri)
    experiment_id = client.create_experiment("metric-history")
    run = client.create_run(experiment_id, tags={"mlflow.runName": "training"})
    recorder = MLflowRecorder(experiment_id, uri, mlflow_run=run)
    assert recorder.list_metric_histories() == {}

    client.log_metric(run.info.run_id, "loss", 0.8, step=0, timestamp=1000)
    client.log_metric(run.info.run_id, "loss", 0.5, step=1, timestamp=2000)
    client.log_metric(run.info.run_id, "loss", 0.4, step=1, timestamp=3000)
    client.log_metric(run.info.run_id, "accuracy", 0.9, step=1, timestamp=3000)
    client.set_terminated(run.info.run_id)

    history = recorder.list_metric_histories()
    assert set(history) == {"loss", "accuracy"}
    assert sorted((m.step, m.timestamp, m.value) for m in history["loss"]) == [
        (0, 1000, 0.8),
        (1, 2000, 0.5),
        (1, 3000, 0.4),
    ]
    selected = recorder.list_metric_histories("accuracy")
    assert set(selected) == {"accuracy"}
    assert [(m.step, m.timestamp, m.value) for m in selected["accuracy"]] == [(1, 3000, 0.9)]
    assert recorder.list_metrics() == {"loss": 0.4, "accuracy": 0.9}


class WorkflowTest(TestAutoData):
    # Creating the directory manually doesn't work with mlflow,
    # so we add a subfolder named .trash when we create the directory.
    TMP_PATH = Path("./.mlruns_tmp/.trash")

    def tearDown(self) -> None:
        if self.TMP_PATH.exists():
            shutil.rmtree(self.TMP_PATH)

    def test_get_local_dir(self):
        """ """
        self.TMP_PATH.mkdir(parents=True, exist_ok=True)

        with R.start(uri=str(self.TMP_PATH)):
            pass

        with R.uri_context(uri=str(self.TMP_PATH)):
            resume_recorder = R.get_recorder()
            resume_recorder.get_local_dir()


if __name__ == "__main__":
    unittest.main()
