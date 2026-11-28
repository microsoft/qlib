# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import io
import os
import tarfile
import unittest

from qlib.utils.file import unpack_archive_with_buffer


def _tar_gz(member_name: str, payload: bytes = b"x") -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        info = tarfile.TarInfo(member_name)
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    return buffer.getvalue()


class TestUnpackArchiveWithBuffer(unittest.TestCase):
    def test_extracts_normal_members(self):
        with unpack_archive_with_buffer(_tar_gz("inside.txt")) as model_dir:
            with open(os.path.join(model_dir, "inside.txt"), "rb") as fp:
                self.assertEqual(fp.read(), b"x")

    def test_rejects_path_traversal(self):
        with self.assertRaises(Exception):
            with unpack_archive_with_buffer(_tar_gz("../escape.txt")):
                pass

    def test_failed_unpack_raises_instead_of_returning_an_empty_directory(self):
        with self.assertRaises(Exception):
            with unpack_archive_with_buffer(b"not an archive"):
                pass
