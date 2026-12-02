"""Regression: SQLite prompts containing Unicode separators remain valid records."""
import importlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
from prompt_library import PromptLibrary

class ProcessingUnicodeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.lib = PromptLibrary(self.tmp.name)
        # Load processing.datasets without importing the ComfyUI extension entrypoint.
        package = types.ModuleType("_pk_test")
        package.__path__ = [str(Path(__file__).resolve().parents[1])]
        collector = types.ModuleType("_pk_test.prompt_collector")
        collector.library = lambda: self.lib
        collector.set_path = lambda name: Path(self.tmp.name) / (name + ".jsonl")
        collector.publish = self.lib.publish
        modules = patch.dict(sys.modules, {"_pk_test":package,"_pk_test.prompt_collector":collector})
        modules.start()
        self.addCleanup(modules.stop)
        self.datasets = importlib.import_module("_pk_test.processing.datasets")

    def test_sqlite_read_and_process(self):
        raw = "a red car\u2028on a road\u0085under clouds\u2029at sunset"
        self.lib.publish("Krea2 popular", [{"prompt":raw,"source":"civitai","image_id":123}])
        rows = self.datasets.load({"sets":["Krea2 popular"]})
        self.assertEqual(rows[0]["prompt"], raw)
        self.assertEqual(rows[0]["image_id"], 123)
        self.assertFalse((Path(self.tmp.name)/".exports").exists())
        pipeline = importlib.import_module("_pk_test.processing.pipeline")
        result, report = pipeline.process(rows, {"normalize":False,"near":False})
        self.assertEqual(len(result),1)
        self.assertEqual(report["after"]["count"],1)

    def test_jsonl_unicode_and_line_number(self):
        raw = "hello\u2028world\u0085again"
        text = json.dumps({"prompt":raw},ensure_ascii=False) + "\r\n"
        self.assertEqual(self.datasets.parse_text(text,"jsonl","import")[0]["prompt"],raw)
        with self.assertRaisesRegex(ValueError,"line 2"):
            self.datasets.parse_text(text+"invalid","jsonl","import")

    def test_export_compatible(self):
        raw = "hello\u2028world\u0085again"
        self.lib.publish("Example",[{"prompt":raw}])
        lines=self.lib.export("Example").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines),1)
        self.assertEqual(json.loads(lines[0])["prompt"],raw)
