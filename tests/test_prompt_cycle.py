"""Tests for queue-position selection and the real SQLite membership reader."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prompt_cycle import select_index, load_prompt
from prompt_library import PromptLibrary


class CycleTests(unittest.TestCase):
    def test_forward_reverse_and_range(self):
        self.assertEqual([select_index(6, p, start=2, end=4)[0] for p in range(5)], [2, 3, 4, 2, 3])
        self.assertEqual([select_index(6, p, "reverse", 2, 4)[0] for p in range(5)], [4, 3, 2, 4, 3])

    def test_shuffle(self):
        first = [select_index(12, p, "shuffle", 2, 10, 123)[0] for p in range(9)]
        self.assertEqual(sorted(first), list(range(2, 11)))
        self.assertEqual(first, [select_index(12, p + 9, "shuffle", 2, 10, 123)[0] for p in range(9)])

    def test_random_reproducible(self):
        first = [select_index(9, p, "random", 2, 4, 99)[0] for p in range(20)]
        self.assertEqual(first, [select_index(9, p, "random", 2, 4, 99)[0] for p in range(20)])
        self.assertTrue(all(2 <= n <= 4 for n in first))

    def test_ping_pong_and_hold(self):
        self.assertEqual([select_index(4, p, "ping-pong")[0] for p in range(9)], [1, 2, 3, 4, 3, 2, 1, 2, 3])
        self.assertEqual(select_index(4, 99, boundary="hold")[0], 4)
        self.assertEqual(select_index(4, 99, "reverse", boundary="hold")[0], 1)
        self.assertEqual(select_index(1, 99, "ping-pong")[0], 1)
        self.assertEqual(select_index(5, 2, stride=2)[0], 5)

    def test_invalid(self):
        for args in ((0, 0), (3, -1), (3, 0, "unknown"), (3, 0, "forward", 4, 0)):
            with self.assertRaises(ValueError):
                select_index(*args)

    def test_sqlite_order_and_missing_set(self):
        with tempfile.TemporaryDirectory() as root:
            lib = PromptLibrary(root)
            lib.publish("sample", ["one", "two", "three"])
            self.assertEqual(load_prompt(lib, "sample", 4), ("two", 2, 3, 3, "sample"))
            self.assertEqual(load_prompt(lib, "sample", 0, "reverse"), ("three", 3, 3, 3, "sample"))
            lib.delete("sample")
            with self.assertRaises(ValueError):
                load_prompt(lib, "sample", 0)


    def test_preview_metadata_matches_cycled_membership(self):
        with tempfile.TemporaryDirectory() as root:
            lib = PromptLibrary(root)
            lib.publish("sample", [{"prompt": "one", "source": "civitai", "image_id": 101},
                                   {"prompt": "two", "source": "huggingface"},
                                   {"prompt": "three", "source": "civitai", "image_id": 103}])
            result, metadata = load_prompt(lib, "sample", 0, "reverse", include_metadata=True)
            self.assertEqual(result, ("three", 3, 3, 3, "sample"))
            self.assertEqual(metadata["image_id"], 103)
            result, metadata = load_prompt(lib, "sample", 1, "reverse", include_metadata=True)
            self.assertEqual(result[0], "two")
            self.assertNotIn("image_id", metadata)

    def test_cycler_identity_survives_position_change(self):
        with tempfile.TemporaryDirectory() as root:
            lib = PromptLibrary(root)
            lib.publish("sample", ["one","two","three"])
            _, first = load_prompt(lib,"sample",0,include_metadata=True)
            _, second = load_prompt(lib,"sample",1,include_metadata=True)
            lib.delete_membership("sample",first["ordinal"],first["membership_token"])
            result, now = load_prompt(lib,"sample",0,include_metadata=True)
            self.assertEqual(result[0],"two")
            self.assertEqual(now["ordinal"],1)
            self.assertEqual(now["membership_token"],second["membership_token"])

    def test_preview_edit_is_bound_to_selection_and_original(self):
        from prompt_cycle import preview_token, apply_preview
        args = (0, "forward", 1, 0, 42, "wrap", 1)
        original = ("original", 1, 3, 3, "sample")
        token = preview_token(original, *args)
        self.assertEqual(apply_preview(original, "edited", token, *args)[0], "edited")
        self.assertEqual(apply_preview(original, "", token, *args)[0], "")
        self.assertEqual(apply_preview(original, "edited", "", *args), original)
        next_args = (1, *args[1:])
        self.assertEqual(apply_preview(original, "edited", token, *next_args), original)
        changed = ("replacement", *original[1:])
        self.assertEqual(apply_preview(changed, "edited", token, *args), changed)


if __name__ == "__main__":
    unittest.main()
