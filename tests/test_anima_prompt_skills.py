import unittest
from processing.prompt_skills import compose, DEFAULT, BASELINE, sha
from processing.semantic_pairs import INSTRUCTION, validated, student_row
from processing.rewrite import derived

class AnimaSkillTests(unittest.TestCase):
    def test_versions_and_digests(self):
        legacy,base=compose(INSTRUCTION,BASELINE)
        self.assertEqual(legacy,INSTRUCTION)
        official,meta=compose(INSTRUCTION)
        hybrid,h=compose(INSTRUCTION,"anima-hybrid-v3")
        self.assertEqual(meta["id"],DEFAULT)
        self.assertTrue(official.startswith(INSTRUCTION))
        self.assertIn("preservation instructions take precedence",official)
        self.assertIn("Gelbooru",official)
        self.assertIn("Illustrative original/enhanced examples",hybrid)
        self.assertEqual(meta["instruction_sha256"],sha(official))
        self.assertNotEqual(meta["skill_sha256"],h["skill_sha256"])
        self.assertLessEqual(len(hybrid),12000)
        self.assertNotEqual(base["instruction_sha256"],meta["instruction_sha256"])
        with self.assertRaises(ValueError):compose(INSTRUCTION,"../../README.md")

    def test_pair_provenance_roundtrip(self):
        _,meta=compose(INSTRUCTION)
        row=derived({"prompt":"one red cat"},"one red cat",semantic=True,semantic_skill=meta)
        self.assertEqual(validated(row)["skill"],meta)
        self.assertEqual(validated(student_row(row))["skill"],meta)
        self.assertNotIn("skill",validated(derived({"prompt":"cat"},"cat",semantic=True)))
        self.assertIsNone(validated(derived(row,"ordinary edit")))
        row["semantic_pair"]["skill"]["skill_sha256"]="bad"
        self.assertIsNone(validated(row))
