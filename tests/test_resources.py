"""Cache injection must never skip manifest validation or require a live hub."""

import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from scripts.download import obtain


class ResourceCache(unittest.TestCase):
    def test_offline_verified_copy(self):
        with tempfile.TemporaryDirectory() as work:
            local = Path(work) / "inputs"
            target = Path(work) / "dest"
            src = local / "a/b"
            src.parent.mkdir(parents=True)
            src.write_bytes(b"test")
            with patch.dict(os.environ, T1_SONIC_CACHE=str(local)):
                result = obtain(
                    "test", "v1", target, "a/b", 4, hashlib.sha256(b"test").hexdigest()
                )
                self.assertEqual(result.read_bytes(), b"test")
                self.assertFalse(result.samefile(src))
                src.write_bytes(b"oops")
                with self.assertRaises(ValueError):
                    obtain(
                        "test",
                        "v1",
                        target / "second",
                        "a/b",
                        4,
                        hashlib.sha256(b"test").hexdigest(),
                    )
                self.assertFalse((target / "second/a/b").exists())
                self.assertEqual(result.read_bytes(), b"test")
