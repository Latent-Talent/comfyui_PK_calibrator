import json
import unittest
from processing.rewrite import user_message,parse_result,derived

class RewriteTests(unittest.TestCase):
    def test_history(self):
        values=["one","two","three"]
        self.assertEqual(json.loads(user_message("edit","original",values,0))["previous_rewritten_prompts"],[])
        self.assertEqual(json.loads(user_message("edit","original",values,2))["previous_rewritten_prompts"],["two","three"])
        self.assertEqual(json.loads(user_message("edit","original",["a"*12001,"last"],2))["previous_rewritten_prompts"],["last"])
    def test_output(self):
        self.assertEqual(parse_result('{"prompt":"new"}'),"new")
        for invalid in ('','{"prompt":""}','{"prompt":"x","extra":1}','not json'):
            with self.assertRaises(ValueError):parse_result(invalid)
    def test_provenance(self):
        row={"prompt":"original","rating_bits":1,"stats":{"likeCount":10},"source":"civitai"}
        result=derived(row,"modified")
        self.assertEqual(result["source"],"llm_rewrite")
        self.assertNotIn("rating_bits",result)
        self.assertEqual(result["rewrite_original_rating_bits"],1)
        self.assertEqual(row["prompt"],"original")
