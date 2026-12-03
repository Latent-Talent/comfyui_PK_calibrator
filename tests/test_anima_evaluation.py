import json
import unittest
from processing.anima_evaluation import parse_plan,parse_judgment,metrics,aggregate

class EvaluationTests(unittest.TestCase):
    def test_unknown_and_missing_answers(self):
        req=parse_plan(json.dumps({"requirements":[{"category":"count","question":"Is there one cat?"},{"category":"action","question":"Is it sitting?"}]}),4)
        raw={"answers":[{"id":2,"answer":"unknown","evidence":"Occluded."},{"id":1,"answer":"yes","evidence":"One visible cat."}],"quality":4,"quality_reason":"Coherent."}
        j=parse_judgment(json.dumps(raw),req)
        self.assertEqual(metrics(j)["adherence"],50)
        self.assertEqual(metrics(j)["known_accuracy"],100)
        self.assertEqual(metrics(j)["coverage"],50)
        raw["answers"][1]["id"]=2
        with self.assertRaises(ValueError):parse_judgment(json.dumps(raw),req)

    def test_matched_aggregate(self):
        req=[dict(id=1,category="count",question="One cat?")]
        j=dict(answers=[dict(id=1,answer="yes",evidence="One.")],quality=4,quality_reason="Fine.")
        entry=dict(status="complete",plan_id="p",requirements=req,judgment=j,metrics=metrics(j))
        rows=[dict(index=1,status="complete",images={"a":{},"b":{}})]
        self.assertEqual(aggregate(rows,{"1:a":entry})["matched"],0)
        summary=aggregate(rows,{"1:a":entry,"1:b":entry})
        self.assertEqual(summary["matched"],1)
        self.assertEqual(summary["variants"]["a"]["win_rate"],50)
