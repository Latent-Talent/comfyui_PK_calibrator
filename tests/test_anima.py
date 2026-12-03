import unittest
import torch
from pk_calibration import anima


class AnimaTests(unittest.TestCase):
    def test_dual_stream_and_weights(self):
        source, meta = anima.split_tokens({"qwen":[[(7,1.0),(8,1.0)]],
                                         "t5xxl":[[(11,0.5),(1,1.0)]]})
        self.assertEqual(source, {"qwen":[[(7,1.0),(8,1.0)]]})
        self.assertEqual(meta["t5xxl_ids"].tolist(), [11,1])
        self.assertEqual(meta["t5xxl_weights"].tolist(), [0.5,1.0])
        # Qwen and T5 sequence lengths are independent.
        x = torch.zeros(1,3,1024)
        meta["attention_mask"] = torch.ones(1,3)
        anima.finalize(x,meta)
        self.assertNotIn("attention_mask",meta)
        self.assertIsNone(meta["pooled_output"])

    def test_reject_invalid(self):
        with self.assertRaises(ValueError):
            anima.split_tokens({"qwen":[[(7,1.0)]]})
        with self.assertRaises(ValueError):
            anima.split_tokens({"qwen":[[(7,1.0)]],"t5xxl":[[(32128,1.0)]]})
        with self.assertRaises(ValueError):
            anima.split_tokens({"qwen":[[(7,0.5)]],"t5xxl":[[(1,1.0)]]})
        with self.assertRaises(ValueError):
            anima.finalize(torch.zeros(1,2,1024),{})
        with self.assertRaises(ValueError):
            anima.finalize(torch.zeros(1,2,2048),{})
