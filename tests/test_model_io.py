# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import io
import os
import tarfile
import tempfile
import unittest

import pytest

torch = pytest.importorskip("torch")

from qlib.contrib.model.pytorch_nn import DNNModelPytorch  # noqa: E402


def _new_model() -> DNNModelPytorch:
    return DNNModelPytorch(
        GPU=-1,
        scheduler=None,
        pt_model_kwargs={"input_dim": 4, "layers": (8,)},
    )


def _legacy_archive(state_dict, member_name: str) -> bytes:
    """Build an archive shaped like the ones written before this fix."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        with tempfile.NamedTemporaryFile(delete=False) as fp:
            torch.save(state_dict, fp.name)
            fp.seek(0)
            info = tarfile.TarInfo(member_name)
            info.size = os.fstat(fp.fileno()).st_size
            tar.addfile(info, io.BytesIO(fp.read()))
        os.unlink(fp.name)
    return buffer.getvalue()


class TestDNNModelPytorchIO(unittest.TestCase):
    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "model.bin")
            model = _new_model()
            model.save(path)

            with open(path, "rb") as fp:
                buffer = fp.read()

            loaded = _new_model()
            loaded.load(buffer)

            self.assertTrue(loaded.fitted)
            for expected, actual in zip(
                model.dnn_model.state_dict().values(),
                loaded.dnn_model.state_dict().values(),
            ):
                self.assertTrue(torch.equal(expected, actual))

    def test_load_failure_raises_and_keeps_model_unfitted(self):
        model = _new_model()
        with self.assertRaises(Exception):
            model.load(b"not an archive")
        self.assertFalse(model.fitted)

    def test_reads_archives_written_with_the_old_filename(self):
        # Old save() used the basename of the caller's filename, so an archive
        # may contain e.g. "weights.bin" instead of "model.bin".
        model = _new_model()
        buffer = _legacy_archive(model.dnn_model.state_dict(), "weights.bin")

        loaded = _new_model()
        loaded.load(buffer)

        self.assertTrue(loaded.fitted)
        for expected, actual in zip(
            model.dnn_model.state_dict().values(),
            loaded.dnn_model.state_dict().values(),
        ):
            self.assertTrue(torch.equal(expected, actual))
