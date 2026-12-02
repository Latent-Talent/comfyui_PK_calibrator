import unittest
from processing.pipeline import process, options, remove_near

class ProcessingTests(unittest.TestCase):
    def test_clean_merge_and_preserve_originals(self):
        raw=[{"prompt":"  A red car <lora:test:1>  ","source":"a"},
             {"prompt":"a red car","source":"b"},{"prompt":" "}]
        result, report=process(raw, {"near":False,"balance":False})
        self.assertEqual(len(result),1)
        self.assertEqual(report["removed"]["exact"],1)
        self.assertEqual(report["removed"]["invalid"],1)
        self.assertIn("<lora",raw[0]["prompt"])
        self.assertEqual(report["before"]["count"],3)
        self.assertEqual(report["after"]["count"],1)

    def test_deterministic_balance(self):
        raw=[{"prompt":f"car {i}"} for i in range(30)]
        raw += [{"prompt":"long "*50+"unique"}]
        a,_=process(raw,{"near":False,"target":5})
        b,_=process(raw,{"near":False,"target":5})
        self.assertEqual(a,b)
        self.assertEqual(len(a),5)
        self.assertTrue(any("long" in r["prompt"] for r in a))

    def test_near_identical(self):
        rows=[{"prompt":"a red car parked next to the old oak tree"},
              {"prompt":"A red car parked next to the old oak tree"}]
        self.assertEqual(len(remove_near(rows,.85)),1)

    def test_invalid_options(self):
        for raw in ({"threshold":0.1},{"target":-1},{"exact":1},{"min_words":10,"max_words":2}):
            with self.assertRaises(ValueError):options(raw)

if __name__=="__main__":
    unittest.main()
