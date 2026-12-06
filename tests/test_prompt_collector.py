"""Offline tests; no Civitai key or ComfyUI models needed."""
import importlib
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, AsyncMock
import asyncio


class CollectorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        with patch.dict(sys.modules, {"folder_paths": SimpleNamespace(models_dir=self.tmp.name, get_user_directory=lambda: self.tmp.name)}):
            self.module = importlib.import_module("prompt_collector")
        self.patcher = patch.object(self.module, "folder_paths", SimpleNamespace(models_dir=self.tmp.name))
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        credentials = importlib.import_module("civitai_credentials")
        key_patcher = patch.object(credentials, "key_path", return_value=Path(self.tmp.name) / "private" / "civitai.key")
        key_patcher.start()
        self.addCleanup(key_patcher.stop)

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

    def test_rating_filter(self):
        m = self.module
        item = {"id": 1, "baseModel": "Krea 2", "meta": {"prompt": "test prompt"}}
        for bit in (1, 2, 4, 8, 16):
            rated = dict(item, browsingLevel=bit)
            self.assertIsNotNone(m.extract(rated, "Krea 2", bit))
            self.assertIsNone(m.extract(rated, "Krea 2", 31 ^ bit))
        for invalid in (0, 32, 33, 64, "1", True):
            self.assertIsNone(m.extract(dict(item, browsingLevel=invalid), "Krea 2", 31))
        self.assertIsNone(m.extract(item, "Krea 2", 31))
        self.assertIsNotNone(m.extract(dict(item, nsfwLevel="Soft"), "Krea 2", 2))
        self.assertIsNone(m.extract(dict(item, nsfwLevel="X"), "Krea 2", 8))
        self.assertIsNotNone(m.extract(dict(item, nsfwLevel="X"), "Krea 2", 24))

    def test_rating_config(self):
        m = self.module
        data = {"name": "Example", "api_key": "example-key"}
        self.assertEqual(m.validate_config(data)[0]["ratings"], 1)
        self.assertEqual(m.validate_config(dict(data, ratings=5))[0]["ratings"], 5)
        for invalid in (0, 32, -1, True, "3"):
            with self.assertRaises(ValueError):
                m.validate_config(dict(data, ratings=invalid))

    def test_base_model_enum(self):
        m = self.module
        self.assertEqual(m.parse_base_models({
            "BaseModel": ["Krea 2", "SDXL 1.0", "Anima", "Krea 2", None, " ", "bad,value"],
            "ActiveBaseModel": ["Not the full catalog"],
        }), ["Anima", "Krea 2", "SDXL 1.0"])
        for invalid in (None, {}, {"BaseModel": []}, {"BaseModel": "Krea 2"}):
            with self.assertRaises(ValueError):
                m.parse_base_models(invalid)
        with self.assertRaises(ValueError):
            asyncio.run(m.fetch_base_models("evil.test"))

    def test_search_config(self):
        data = {"name": "Search", "api_key": "example-key"}
        self.assertEqual(self.module.validate_config(data)[0]["search_term"], "")
        self.assertEqual(self.module.validate_config(dict(data, search_term="  RED car "))[0]["search_term"], "RED car")
        for invalid in (None, [], 42, "x" * 201):
            with self.assertRaises(ValueError):
                self.module.validate_config(dict(data, search_term=invalid))

    def test_search_across_pages(self):
        m = self.module
        cfg, key = m.validate_config({"name": "Search", "api_key": "example-key",
                                      "search_term": "RED car", "count": 2})
        def item(prompt, **kw):
            return dict({"baseModel": "Krea 2", "browsingLevel": 1,
                         "meta": {"prompt": prompt}}, **kw)
        pages = [{"items": [item("a blue car"), item("a Red\n car"), item("red car", baseModel="Other")],
                  "metadata": {"nextCursor": "second"}},
                 {"items": [item("a red car"), item("red car", browsingLevel=2),
                            item("red car at sunset")], "metadata": {}}]
        updates = []
        with patch.object(m, "get_page", AsyncMock(side_effect=pages)) as fetch, \
             patch.object(m.asyncio, "sleep", AsyncMock()):
            rows = asyncio.run(m.collect(cfg, key, lambda **kw: updates.append(kw)))
        self.assertEqual([r["prompt"] for r in rows], ["a Red\n car", "red car at sunset"])
        self.assertEqual(updates[-1]["scanned"], 6)
        self.assertEqual(fetch.await_count, 2)
        self.assertNotIn("query", fetch.await_args.args[2])

    def test_saved_key_fallback(self):
        credentials = importlib.import_module("civitai_credentials")
        credentials.save_key("saved-key")
        config, key = self.module.validate_config({"name": "Example"})
        self.assertEqual(key, "saved-key")
        self.assertNotIn("api_key", config)
        self.assertEqual(credentials.status()["saved"], True)
        self.assertEqual(self.module.validate_config({"name": "Example", "api_key": "override"})[1], "override")
        credentials.clear_key()
        self.assertFalse(credentials.status()["saved"])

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
