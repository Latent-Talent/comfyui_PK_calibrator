import unittest
from unittest.mock import Mock

from prompt_mix import mix_prompts


class PromptMixTests(unittest.TestCase):
    def setUp(self):
        self.corpus = Mock()
        self.corpus.build_domain_prompts.return_value = ["domain", ""]
        self.corpus.load_prompts_from_file.return_value = ["custom", "custom"]
        self.corpus.stream_hf_prompts.return_value = (["hf1", "hf2"], ["hf(2)"])

    def mix(self, n, **kwargs):
        return mix_prompts(self.corpus, n, prompts_file="prompts.txt", **kwargs)

    def test_fills_remaining_unique_budget(self):
        result, label = self.mix(5)
        self.assertEqual(set(result), {"domain", "", "custom", "hf1", "hf2"})
        self.corpus.stream_hf_prompts.assert_called_once_with(2, seed=42)
        self.assertIn("hf-added(2)", label)

    def test_full_budget_skips_network(self):
        result, _ = self.mix(3)
        self.assertEqual(set(result), {"domain", "", "custom"})
        self.corpus.stream_hf_prompts.assert_not_called()

    def test_cap_and_determinism(self):
        self.corpus.load_prompts_from_file.return_value = ["a", "b", "c", "d"]
        first, _ = self.mix(4, seed=7)
        second, _ = self.mix(4, seed=7)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 4)
        self.assertTrue({"domain", ""}.issubset(first))
        self.corpus.stream_hf_prompts.assert_not_called()

    def test_shortfall_and_cross_source_duplicates(self):
        self.corpus.stream_hf_prompts.return_value = (["custom", "hf1"], [])
        result, label = self.mix(5)
        self.assertEqual(set(result), {"domain", "", "custom", "hf1"})
        self.assertIn("hf-added(1)", label)

    def test_no_local_file_delegates_to_upstream(self):
        self.corpus.gather_calibration_prompts.return_value = (["original"], "original")
        self.assertEqual(mix_prompts(self.corpus, 10), (["original"], "original"))
        self.corpus.gather_calibration_prompts.assert_called_once_with(
            num_prompts=10, prompts_file=None, include_domain_mix=True, seed=42)

    def test_no_domain_mix(self):
        result, _ = self.mix(3, include_domain_mix=False)
        self.assertEqual(set(result), {"custom", "hf1", "hf2"})
        self.corpus.build_domain_prompts.assert_not_called()


if __name__ == "__main__":
    unittest.main()
