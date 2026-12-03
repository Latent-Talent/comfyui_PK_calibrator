import unittest
import tempfile
from prompt_library import PromptLibrary
from processing.prepare import prepare, quotas, inspect_words, overlap_assignment
from prepared_calibrate import prepared_prompts

class PrepareTests(unittest.TestCase):
    def test_quota(self):
        self.assertEqual(quotas(11,{"a":2,"b":1}),{"a":7,"b":4})

    def test_snapshot_and_split(self):
        with tempfile.TemporaryDirectory() as root:
            lib=PromptLibrary(root)
            lib.publish("A",[{"prompt":f"red object {i}"} for i in range(50)])
            lib.publish("B",[{"prompt":f"blue object {i}"} for i in range(50)])
            data={"sources":[{"name":"A","weight":3},{"name":"B","weight":1}],
                  "total":40,"validation":4,"seed":12}
            rows,report=prepare(lib,data)
            self.assertTrue(report["ready"])
            self.assertEqual(report["selected"],{"A":30,"B":10})
            self.assertEqual(rows[:4],[r for r in rows if r["prepared_split"]=="validation"])
            self.assertEqual(prepare(lib,data)[0],rows)
            lib.publish("Ready",rows,kind="prepared",metadata=report)
            self.assertEqual(prepared_prompts(40,prompts_file=lib.export("Ready"))[0],[r["prompt"] for r in rows])

    def test_shortfall(self):
        with tempfile.TemporaryDirectory() as root:
            lib=PromptLibrary(root)
            lib.publish("A",[{"prompt":f"red {i}"} for i in range(12)])
            lib.publish("B",[{"prompt":f"red {i}"} for i in range(12)])
            rows,r=prepare(lib,{"sources":[{"name":"A","weight":1},{"name":"B","weight":1}],"total":20,"validation":2})
            self.assertFalse(r["ready"])
            self.assertEqual(len(rows),12)


    def test_word_filter_pool_and_snapshot(self):
        with tempfile.TemporaryDirectory() as root:
            lib=PromptLibrary(root)
            good=[{"prompt":f"red cat {i}", "rating_bits":1} for i in range(30)]
            lib.publish("A",good+[{"prompt":"red dog","rating_bits":1},
                                    {"prompt":"red cat dog","rating_bits":1},
                                    {"prompt":"red cat restricted","rating_bits":2}])
            lib.publish("B",good[:5]+[{"prompt":f"red cat painting {i}","rating_bits":1} for i in range(30)])
            data={"sources":[{"name":"A","weight":1},{"name":"B","weight":1}],
                  "total":20,"validation":2,"ratings":1,"word_tags":[
                      {"word":"cat","polarity":"include"},{"word":"dog","polarity":"exclude"}]}
            scan=inspect_words(lib,dict(data,word_query="paint"))
            self.assertEqual(scan["word_search"]["counts"],{"cat":66,"dog":2})
            self.assertEqual(scan["word_search"]["suggestions"],[{"word":"painting","count":30}])
            self.assertEqual(scan["word_filter"]["before_unique"],62)
            self.assertEqual(scan["word_filter"]["after_unique"],60)
            rows,report=prepare(lib,data)
            self.assertTrue(report["ready"])
            self.assertEqual(report["selected"],{"A":10,"B":10})
            self.assertEqual(report["word_filter"],scan["word_filter"])
            self.assertEqual(len(rows),20)
            self.assertTrue(all("cat" in row["prompt"] and "dog" not in row["prompt"] for row in rows))
            self.assertEqual([r["prepared_split"] for r in rows[:2]],["validation"]*2)
            self.assertEqual(rows,prepare(lib,data)[0])

    def test_word_filter_shortfall_and_no_tags(self):
        with tempfile.TemporaryDirectory() as root:
            lib=PromptLibrary(root)
            lib.publish("A",[{"prompt":f"cat {i}"} for i in range(25)])
            data={"sources":[{"name":"A","weight":1}],"total":20,"validation":2}
            rows,report=prepare(lib,data)
            self.assertTrue(report["ready"])
            self.assertEqual(report["word_filter"]["retained_pct"],100)
            rows,report=prepare(lib,dict(data,word_tags=[{"word":"cat","polarity":"exclude"}]))
            self.assertFalse(report["ready"])
            self.assertEqual(rows,[])
            self.assertEqual(report["word_filter"]["after_unique"],0)


    def test_capacity_counts_and_explicit_allocation(self):
        with tempfile.TemporaryDirectory() as root:
            lib=PromptLibrary(root)
            lib.publish("A",[{"prompt":f"cat {i}"} for i in range(8)])
            lib.publish("B",[{"prompt":f"dog {i}"} for i in range(30)])
            data={"sources":[{"name":"A"},{"name":"B"}],"total":20,"validation":2,
                  "allocation":{"A":8,"B":12}}
            scan=inspect_words(lib,data)
            self.assertEqual(scan["eligible_by_set"],{"A":8,"B":30})
            rows,report=prepare(lib,data)
            self.assertTrue(report["ready"])
            self.assertEqual(report["selected"],data["allocation"])
            self.assertEqual(len(rows),20)
            for bad in ({"A":8}, {"A":-1,"B":21},{"A":10,"B":11}):
                with self.assertRaises(ValueError):
                    prepare(lib,dict(data,allocation=bad))
            rows,report=prepare(lib,dict(data,allocation={"A":0,"B":20}))
            self.assertTrue(report["ready"])
            self.assertEqual(report["selected"],{"A":0,"B":20})

    def test_overlap_assignment_repairs_greedy_conflict(self):
        pools={"A":{"shared":{"prompt":"shared"},"exclusive":{"prompt":"exclusive"}},
               "B":{"shared":{"prompt":"shared"}}}
        result=overlap_assignment(pools,{"A":1,"B":1})
        self.assertEqual([r["prompt"] for r in result["A"]],["exclusive"])
        self.assertEqual([r["prompt"] for r in result["B"]],["shared"])
        result=overlap_assignment(pools,{"A":2,"B":1})
        self.assertEqual(sum(map(len,result.values())),2)

    def test_explicit_shortfall_not_filled_silently(self):
        with tempfile.TemporaryDirectory() as root:
            lib=PromptLibrary(root)
            lib.publish("A",[{"prompt":f"cat {i}"} for i in range(5)])
            lib.publish("B",[{"prompt":f"dog {i}"} for i in range(30)])
            data={"sources":[{"name":"A"},{"name":"B"}],"total":20,"validation":2,
                  "allocation":{"A":10,"B":10}}
            rows,report=prepare(lib,data)
            self.assertFalse(report["ready"])
            self.assertEqual(report["selected"],{"A":5,"B":10})
            self.assertEqual(report["shortfall"],5)
