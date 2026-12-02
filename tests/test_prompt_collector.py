"""Offline tests; no Civitai key or ComfyUI models needed."""
import importlib
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class CollectorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        with patch.dict(sys.modules, {"folder_paths": SimpleNamespace(models_dir=self.tmp.name)}):
            self.module = importlib.import_module("prompt_collector")
        self.patcher = patch.object(self.module, "folder_paths", SimpleNamespace(models_dir=self.tmp.name))
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_set_publish_and_resolve(self):
        m = self.module
        m.publish("Krea 2", [{"prompt": "a portrait"}])
        self.assertEqual(m.set_names(), [m.NONE, "Krea 2"])
        self.assertEqual(m.set_info(), [{"name": "Krea 2", "count": 1}])
        self.assertTrue(m.resolve_set("Krea 2").is_file())
        with self.assertRaises(FileExistsError):
            m.publish("Krea 2", [{"prompt": "replacement"}])

    def test_path_traversal(self):
        for name in ("../outside", "/tmp/outside", "a/b", "..", ""):
            with self.assertRaises(ValueError):
                self.module.set_path(name)

    def test_metadata_and_normalization(self):
        m = self.module
        item = {"id": 1, "baseModel": "Krea 2", "browsingLevel": 1,
                "meta": {"prompt": "  A red\ncar  "}, "stats": {"likeCount": 5}}
        row = m.extract(item, "Krea 2")
        self.assertEqual(row["prompt"], "A red\ncar")
        self.assertEqual(m.dedupe_key(row["prompt"]), "a red car")
        self.assertEqual(row["stats"], {"likeCount": 5})
        self.assertIsNone(m.extract(item, "Other"))
        self.assertIsNone(m.extract(dict(item, browsingLevel=4), "Krea 2"))
        self.assertIsNone(m.extract(dict(item, meta=None), "Krea 2"))

    def test_config(self):
        m = self.module
        config, key = m.validate_config({"name": "Example", "api_key": "example-key"})
        self.assertEqual(config["model"], "Krea 2")
        self.assertEqual(key, "example-key")
        self.assertNotIn("api_key", config)
        with self.assertRaises(ValueError):
            m.validate_config({"name": "Example", "api_key": "key", "host": "evil.test"})


if __name__ == "__main__":
    unittest.main()
