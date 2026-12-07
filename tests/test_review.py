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


    def test_image_reference_and_url(self):
        preview=review.civitai_preview
        self.lib.publish("Civitai",[{"prompt":"a flower","source":"civitai","image_id":123,"rating_bits":1}],
                         metadata={"host":"civitai.red"})
        data=review.browse({"sets":["Civitai"]},self.lib)
        self.assertEqual(data["rows"][0]["civitai_image_id"],123)
        self.assertEqual(preview.reference(self.lib,"Civitai",123),(123,"civitai.red",1))
        with self.assertRaises(ValueError):
            preview.reference(self.lib,"Civitai",124)
        self.assertIsNone(self.browse()["rows"][0]["civitai_image_id"])
        good="https://image.civitai.com/example/flower.jpeg"
        self.assertTrue(preview.valid_url(good))
        for bad in ("http://image.civitai.com/a.jpg","https://image.civitai.com.evil.test/a.jpg",
                    "https://user@image.civitai.com/a.jpg","https://image.civitai.com:8080/a.jpg",
                    "https://127.0.0.1/a.jpg","javascript:alert(1)"):
            self.assertFalse(preview.valid_url(bad))
        item={"id":123,"url":good,"type":"image","browsingLevel":1}
        result=preview.result({"items":[item]},123,"civitai.red",1,lambda x:x["browsingLevel"])
        self.assertEqual(result["url"],good)
        with self.assertRaises(RuntimeError):
            preview.result({"items":[dict(item,id=124)]},123,"civitai.red",1,lambda x:x["browsingLevel"])
        with self.assertRaises(RuntimeError):
            preview.result({"items":[dict(item,browsingLevel=2)]},123,"civitai.red",1,lambda x:x["browsingLevel"])

    def test_rewritten_image_reference(self):
        self.lib.publish("Rewrite",[{"prompt":"new flower","source":"llm_rewrite",
                                     "rewrite_original_source":"civitai","image_id":456,
                                     "rewrite_original_rating_bits":1,"civitai_host":"civitai.red"}])
        row=review.browse({"sets":["Rewrite"]},self.lib)["rows"][0]
        self.assertEqual(row["civitai_image_id"],456)
        self.assertEqual(review.civitai_preview.reference(self.lib,"Rewrite",456),(456,"civitai.red",1))


    def test_malformed_image_metadata_does_not_break_review(self):
        self.lib.publish("Malformed",[{"prompt":"not a reference","image_id":22,"civitai_host":{}},
                                      {"prompt":"legacy reference","source":"civitai","image_id":"0023","civitai_host":[]}])
        data=review.browse({"sets":["Malformed"]},self.lib)
        self.assertIsNone(data["rows"][0]["civitai_image_id"])
        self.assertEqual(data["rows"][1]["civitai_image_id"],23)
        self.assertEqual(review.civitai_preview.reference(self.lib,"Malformed",23),(23,"civitai.com",1))


    def test_word_tags_review_with_query_and_metadata(self):
        r=self.browse(query="portrait",word_query="re",word_tags=[{"word":"red","polarity":"exclude"}])
        self.assertEqual(r["word_search"]["base"],24)
        self.assertEqual(r["word_search"]["counts"],{"red":23})
        self.assertEqual(r["matched"],1)
        self.assertEqual(r["rows"][0]["prompt"],"portrait blue")
        r=self.browse(word_query="por",word_tags=[{"word":"red","polarity":"include"}],
                      filters=[{"field":"rating_bits","operator":"equals","value":"2"}],page=99)
        self.assertEqual(r["word_search"]["suggestions"],[{"word":"portrait","count":23}])
        self.assertEqual(r["word_search"]["matched"],23)
        self.assertEqual(r["page"],3)
        self.assertEqual(len(r["rows"]),3)

    def test_review_delete_identity_in_sorted_results(self):
        row=self.browse(order="popular")["rows"][0]
        self.assertEqual(row["ordinal"],22)
        self.assertTrue(row["can_delete"])
        self.lib.delete_membership(row["metadata"]["input_set"],row["ordinal"],row["membership_token"])
        self.assertEqual(self.browse(order="popular")["rows"][0]["prompt"],"portrait red 21")
        self.assertEqual(self.browse()["matched"],24)

    def test_incomplete_membership_cannot_be_deleted(self):
        with self.lib.connect() as db:
            ds=db.execute("INSERT INTO datasets(name,kind,metadata) VALUES('Partial','processed','{}')").lastrowid
            db.execute("INSERT INTO rewrite_jobs(id,dataset_id,status,config,report,total) VALUES('j',?,'paused','{}','{}',5)",(ds,))
            self.lib.insert_membership(db,ds,7,{"prompt":"saved prompt"})
        row=review.browse({"sets":["Partial"]},self.lib)["rows"][0]
        self.assertFalse(row["can_delete"])
        with self.assertRaisesRegex(ValueError,"Finalize"):
            self.lib.delete_membership("Partial",row["ordinal"],row["membership_token"])
