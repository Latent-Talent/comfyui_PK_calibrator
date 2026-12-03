import tempfile
import unittest
from prompt_library import PromptLibrary
from processing.rewrite import derived
from processing.semantic_pairs import validated, student_row
from processing.prepare import prepare, inspect_words
from prepared_calibrate import prepared_prompts
from tools.anima_teacher_benchmark import cases


class SemanticPairsTests(unittest.TestCase):
    def test_pair_provenance_and_stale_edits(self):
        row=derived({"prompt":"two cats","rating_bits":1},"two separate cats",semantic=True)
        self.assertEqual(validated(row)["original"],"two cats")
        self.assertEqual(student_row(row)["rating_bits"],1)
        self.assertIsNone(validated(dict(row,prompt="different")))
        self.assertIsNone(validated(dict(row,rewrite_failed=True)))
        self.assertIsNone(validated(derived(row,"ordinary edit")))
        self.assertIsNotNone(validated(derived({"prompt":"same"},"same",semantic=True)))
        earlier=derived({"prompt":"source","rating_bits":1},"unrated edit")
        new=derived(earlier,"semantic edit",semantic=True)
        self.assertNotIn("rating_bits",student_row(new))

    def test_prepare_uses_student_identity_and_excludes_fallback(self):
        with tempfile.TemporaryDirectory() as root:
            lib=PromptLibrary(root)
            rows=[derived({"prompt":f"cat {i}","rating_bits":1},f"individual animal {i}",semantic=True) for i in range(25)]
            lib.publish("A",rows+[{"prompt":"cat unpaired"}])
            lib.publish("B",[derived({"prompt":"cat 0","rating_bits":1},"another description",semantic=True)])
            cfg=dict(sources=[{"name":"A"},{"name":"B"}],total=20,validation=2,semantic_pairs=True,allocation={"A":19,"B":1},ratings=1,include_unknown=False,
                     word_tags=[{"word":"cat","polarity":"include"}])
            scan=inspect_words(lib,cfg)
            self.assertEqual(scan["word_filter"]["after_unique"],25)
            result,report=prepare(lib,cfg)
            self.assertTrue(report["ready"])
            self.assertEqual(report["semantic_pairs"]["excluded"],1)
            self.assertEqual(len({r["prompt"] for r in result}),20)
            self.assertTrue(all(validated(r) and r["prompt"].startswith("cat ") for r in result))
            self.assertEqual(prepare(lib,cfg)[0],result)
            lib.publish("Pairs",result,kind="prepared",metadata=report)
            with self.assertRaisesRegex(ValueError,"semantic-pair"):
                prepared_prompts(20,prompts_file=lib.export("Pairs"))
            manifest=list(cases(result,seeds=(42,43)))
            self.assertEqual(len(manifest),8)
            self.assertEqual({r["variant"] for r in manifest},{"original","enhanced"})
            self.assertEqual(manifest,list(cases(result,seeds=(42,43))))
