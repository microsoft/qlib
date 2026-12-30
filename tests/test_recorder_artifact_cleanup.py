# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import tempfile
import threading
from pathlib import Path

import mlflow
import pytest

from qlib.workflow.recorder import MLflowRecorder


@pytest.fixture
def local_recorder(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    uri = (tmp_path / "mlruns").as_uri()
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    experiment_id = client.create_experiment("artifact-cleanup")
    run = client.create_run(experiment_id, tags={"mlflow.runName": "artifact-cleanup"})
    recorder = MLflowRecorder(experiment_id, uri, mlflow_run=run)
    staging = tmp_path / "staging"
    staging.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(staging))
    try:
        yield recorder, staging
    finally:
        client.set_terminated(run.info.run_id)


class FailingCheckpoint:
    def __init__(self, error):
        self.error = error

    def __reduce__(self):
        raise self.error


def test_save_objects_cleans_staging_when_first_serialization_fails(local_recorder):
    recorder, staging = local_recorder
    error = RuntimeError("checkpoint serialization failed")
    with pytest.raises(RuntimeError) as caught:
        recorder.save_objects(**{"checkpoint.pkl": FailingCheckpoint(error)})
    assert caught.value is error
    assert recorder.list_artifacts() == []
    assert not list(staging.iterdir())


def test_save_objects_cleans_staging_after_partial_success(local_recorder):
    recorder, staging = local_recorder
    with pytest.raises(TypeError, match="cannot pickle"):
        recorder.save_objects(**{"checkpoint.pkl": b"checkpoint", "unpicklable.pkl": threading.Lock()})

    # The first upload remains valid, but its staging copy must not be left on disk.
    assert recorder.list_artifacts() == ["checkpoint.pkl"]
    assert not list(staging.iterdir())

    recorder.save_objects(**{"retry.pkl": [1, 2, 3]})
    assert not list(staging.iterdir())
    assert recorder.load_object("checkpoint.pkl") == b"checkpoint"
    assert recorder.load_object("retry.pkl") == [1, 2, 3]


def test_save_objects_cleans_staging_when_upload_fails(local_recorder):
    recorder, staging = local_recorder
    recorder.save_objects(occupied=b"existing artifact")
    # A real local MLflow artifact is a file, so it cannot also be a destination directory.
    with pytest.raises((FileExistsError, NotADirectoryError)):
        recorder.save_objects(artifact_path="occupied", **{"checkpoint.pkl": b"checkpoint"})

    assert recorder.list_artifacts() == ["occupied"]
    assert not list(staging.iterdir())
    assert recorder.load_object("occupied") == b"existing artifact"


def test_save_objects_cleans_staging_after_missing_nested_parent(local_recorder):
    recorder, staging = local_recorder
    with pytest.raises(FileNotFoundError) as caught:
        recorder.save_objects(**{"missing/checkpoint.pkl": b"checkpoint"})
    assert Path(caught.value.filename).parts[-2:] == ("missing", "checkpoint.pkl")
    assert recorder.list_artifacts() == []
    assert not list(staging.iterdir())


def test_save_objects_cleans_staging_on_success(local_recorder):
    recorder, staging = local_recorder
    recorder.save_objects(**{"checkpoint.pkl": b"checkpoint", "metadata.pkl": {"epoch": 1}})

    assert sorted(recorder.list_artifacts()) == ["checkpoint.pkl", "metadata.pkl"]
    assert not list(staging.iterdir())
    assert recorder.load_object("checkpoint.pkl") == b"checkpoint"
    assert recorder.load_object("metadata.pkl") == {"epoch": 1}


@pytest.mark.parametrize("directory", [False, True])
def test_save_objects_preserves_caller_owned_local_path(local_recorder, tmp_path, directory):
    recorder, staging = local_recorder
    source = tmp_path / "caller-owned"
    if directory:
        source.mkdir()
        payload = source / "payload.txt"
    else:
        payload = source
    payload.write_text("caller-owned", encoding="utf-8")

    recorder.save_objects(local_path=str(source))
    expected_name = "payload.txt" if directory else source.name
    assert recorder.list_artifacts() == [expected_name]
    assert payload.read_text(encoding="utf-8") == "caller-owned"

    with pytest.raises((FileExistsError, NotADirectoryError)):
        recorder.save_objects(local_path=str(source), artifact_path=expected_name)
    assert payload.read_text(encoding="utf-8") == "caller-owned"
    assert not list(staging.iterdir())
