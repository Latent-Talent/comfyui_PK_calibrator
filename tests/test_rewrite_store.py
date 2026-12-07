import importlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

pkg=types.ModuleType("_pk_rewrite_store_test")
pkg.__path__=[str(Path(__file__).resolve().parents[1])]
with patch.dict(sys.modules,{"_pk_rewrite_store_test":pkg}):
    library=importlib.import_module("_pk_rewrite_store_test.prompt_library")
    storage=importlib.import_module("_pk_rewrite_store_test.rewrite_store")

class RewriteStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.lib=library.PromptLibrary(self.tmp.name)
        self.store=storage.RewriteStore(self.lib)
        self.rows=[{"prompt":"original "+str(i)} for i in range(3)]
        self.store.create("job","output",self.rows,{"previous_count":2},{"selection":{}},["input"])
        self.store.transition("job","running","running")
    def test_resume_keeps_committed_memberships_and_history(self):
        self.store.record("job",0,"success",1,{"prompt":"new 0","rewrite_changed":True})
        self.store.record("job",1,"failed",3,error="bad JSON")
        self.store.recover()
        self.assertEqual(self.lib.info()[0]["count"],1)
        self.assertTrue(self.lib.info()[0]["incomplete"])
        with self.assertRaises(ValueError):self.lib.rows("output")
        self.store.claim("job")
        plan=self.store.plan("job")
        self.assertEqual([r[0] for r in plan["rows"]],[1,2])
        self.assertEqual(plan["recent"],["new 0"])
        self.assertEqual(plan["rows"][0][2],3)
        self.store.transition("job","running","running")
        self.store.record("job",1,"success",1,{"prompt":"new 1","rewrite_changed":True})
        self.store.record("job",2,"success",1,{"prompt":"new 2","rewrite_changed":True})
        self.store.transition("job","complete","done")
        self.assertEqual([r["prompt"] for r in self.lib.rows("output")],["new 0","new 1","new 2"])
        self.assertFalse(self.lib.info()[0]["incomplete"])
    def test_fallback_replacement_and_preservation(self):
        self.store.record("job",0,"fallback",3,{"prompt":"original 0","rewrite_failed":True},"bad")
        self.store.record("job",0,"failed",3,error="still bad")
        self.assertEqual(self.store.counts("job")["saved_count"],1)
        self.store.record("job",0,"success",1,{"prompt":"new 0","rewrite_changed":True})
        self.assertEqual(self.store.counts("job")["saved_count"],1)
        with self.assertRaises(ValueError):self.store.record("job",0,"success",1,{"prompt":"duplicate"})
        self.store.transition("job","paused","pause")
        self.store.finalize("job")
        self.assertEqual([r["prompt"] for r in self.lib.rows("output")],["new 0"])
    def test_delete_active_blocked_and_paused_cascades(self):
        with self.assertRaises(ValueError):self.lib.delete("output")
        self.store.transition("job","paused","pause")
        self.lib.delete("output")
        self.assertEqual(self.store.list(),[])
    def test_atomic_failed_insert(self):
        with self.assertRaises(ValueError):self.store.record("job",0,"success",1,{"prompt":"x"*32001})
        self.assertEqual(self.store.counts("job")["done"],0)
        self.assertEqual(self.lib.info()[0]["count"],0)

    def test_cancel_with_committed_prompts_finalizes_output(self):
        self.store.record("job",0,"success",1,{"prompt":"saved"})
        result=self.store.cancel("job")
        self.assertTrue(result["retained"])
        self.assertEqual(self.store.list(),[])
        self.assertEqual([r["prompt"] for r in self.lib.rows("output")],["saved"])
        with self.assertRaises(ValueError):self.store.claim("job")

    def test_cancel_empty_paused_job_releases_output_name(self):
        with self.assertRaises(ValueError):self.store.cancel("job",False)
        self.store.transition("job","paused","paused")
        result=self.store.cancel("job",False)
        self.assertFalse(result["retained"])
        self.assertFalse(self.lib.exists("output"))
        self.assertEqual(self.store.list(),[])
