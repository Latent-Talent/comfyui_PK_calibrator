"""SQLite review regressions without a running ComfyUI server."""
import importlib
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

pkg=types.ModuleType("_pk_review_test")
pkg.__path__=[str(Path(__file__).resolve().parents[1])]
collector=types.ModuleType("_pk_review_test.prompt_collector")
collector.library=lambda:None
collector.NONE="(none)"
collector.set_names=lambda:[]
collector.resolve_set=lambda name:None
collector.set_path=lambda name:None
collector.publish=lambda *a,**kw:None
server=types.ModuleType("server")
class Routes:
    def post(self,*args,**kwargs):return lambda fn:fn
server.PromptServer=types.SimpleNamespace(instance=types.SimpleNamespace(routes=Routes()))
with patch.dict(sys.modules,{"_pk_review_test":pkg,"_pk_review_test.prompt_collector":collector,"server":server}):
    library=importlib.import_module("_pk_review_test.prompt_library")
    review=importlib.import_module("_pk_review_test.review_routes")

class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.lib=library.PromptLibrary(self.tmp.name)
        self.lib.publish("A",[{"prompt":"portrait red "+str(i),"rating_bits":2,"stats":{"likeCount":i}} for i in range(23)])
        self.lib.publish("B",[{"prompt":"landscape blue","rating_bits":1},{"prompt":"portrait blue"}])
    def browse(self,**kw):
        return review.browse(dict(sets=["A","B"],page_size=10,**kw),self.lib)
    def test_search_filter_discovery(self):
        r=self.browse(query="PORTRAIT",filters=[dict(field="rating_bits",operator="equals",value="2")],discover=True)
        self.assertEqual((r["input"],r["matched"],r["pages"]),(25,23,3))
        self.assertEqual(r["rows"][0]["metadata"]["content_rating"],"PG-13")
        self.assertIn("rating_bits",[v["field"] for v in r["fields"]])
    def test_pagination_and_clamp(self):
        r=self.browse(page=2)
        self.assertEqual(r["rows"][0]["prompt"],"portrait red 10")
        r=self.browse(page=99)
        self.assertEqual(r["page"],3)
        self.assertEqual(len(r["rows"]),5)
    def test_sort(self):
        r=self.browse(order="popular")
        self.assertEqual(r["rows"][0]["prompt"],"portrait red 22")
        r=self.browse(order="shortest")
        self.assertEqual(r["rows"][0]["prompt"],"portrait blue")
    def test_empty(self):
        r=self.browse(query="absent",page=99)
        self.assertEqual((r["matched"],r["pages"],r["page"],r["rows"]),(0,1,1,[]))
    def test_incomplete(self):
        with self.lib.connect() as db:
            ds=db.execute("INSERT INTO datasets(name,kind,metadata) VALUES('Partial','processed','{}')").lastrowid
            db.execute("INSERT INTO rewrite_jobs(id,dataset_id,status,config,report,total) VALUES('j',?,'paused','{}','{}',5)",(ds,))
            self.lib.insert_membership(db,ds,0,{"prompt":"saved prompt"})
        self.assertEqual(review.browse({"sets":["Partial"]},self.lib)["rows"][0]["prompt"],"saved prompt")
        with self.assertRaises(ValueError):self.lib.rows("Partial")
    def test_missing_set(self):
        with self.assertRaisesRegex(ValueError,"no longer exists"):review.browse({"sets":["Missing"]},self.lib)

    def test_multiple_large_sets_have_no_aggregate_limit(self):
        # 50,001 memberships but only a small number of unique prompt strings.
        self.lib.publish("Large1",({"prompt":"a"} for _ in range(25000)))
        self.lib.publish("Large2",({"prompt":"b"} for _ in range(25001)))
        result=review.browse({"sets":["Large1","Large2"],"page":5001,"page_size":10},self.lib)
        self.assertEqual(result["matched"],50001)
        self.assertEqual(result["rows"][0]["prompt"],"b")
        self.assertEqual(len(result["rows"]),1)
