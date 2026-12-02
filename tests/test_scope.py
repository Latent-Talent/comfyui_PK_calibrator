import importlib
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

pkg=types.ModuleType("_pk_scope_test")
pkg.__path__=[str(Path(__file__).resolve().parents[1])]
collector=types.ModuleType("_pk_scope_test.prompt_collector")
collector.set_path=collector.publish=collector.library=lambda *a,**kw: None
with patch.dict(sys.modules,{"_pk_scope_test":pkg,"_pk_scope_test.prompt_collector":collector}):
    scope=importlib.import_module("_pk_scope_test.processing.scope")

class ScopeTests(unittest.TestCase):
    def setUp(self):
        self.rows=[{"prompt":f"object {i}","source":"civitai","stats":{"likeCount":i},"rating_bits":1} for i in range(10)]
        self.rows += [{"prompt":"caption","source":"huggingface","hf_metadata":{"Category":"People"}}]
    def test_range_after_filter(self):
        rows,report=scope.select_scope(self.rows,{"filters":[{"field":"stats.likeCount","operator":">=","value":"3"}],"scope":{"mode":"range","start":2,"count":2}})
        self.assertEqual([r["prompt"] for r in rows],["object 4","object 5"])
        self.assertEqual((report["input"],report["matched"],report["selected"]),(11,7,2))
    def test_random_repeatable(self):
        data={"scope":{"mode":"random","count":5,"seed":123}}
        a,_=scope.select_scope(self.rows,data);b,_=scope.select_scope(self.rows,data)
        self.assertEqual(a,b);self.assertEqual(len({r["prompt"] for r in a}),5)
    def test_missing(self):
        rows,_=scope.select_scope(self.rows,{"filters":[{"field":"rating_bits","operator":"missing"}]})
        self.assertEqual([r["prompt"] for r in rows],["caption"])
        rows,_=scope.select_scope(self.rows,{"filters":[{"field":"rating_bits","operator":"not equals","value":"2"}]})
        self.assertEqual(len(rows),10)
    def test_discover(self):
        result={f["field"]:f for f in scope.discover(self.rows)}
        self.assertEqual(result["stats.likeCount"]["max"],9)
        self.assertEqual(result["hf_metadata.Category"]["values"],[{"value":"People","count":1}])
    def test_cpu_report(self):
        rows,report=scope.scoped_process({"scope":{"mode":"range","start":3,"count":2},"options":{"near":False}},self.rows)
        self.assertEqual([r["prompt"] for r in rows],["object 2","object 3"])
        self.assertEqual(report["selection"]["after_cpu"],2)
    def test_bad_rules(self):
        for field,value in [("stats.likeCount","NaN"),("invalid.field","3")]:
            with self.assertRaises(ValueError):
                scope.select_scope(self.rows,{"filters":[{"field":field,"operator":">=","value":value}]})
