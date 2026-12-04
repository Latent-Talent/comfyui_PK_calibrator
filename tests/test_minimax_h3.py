import unittest
from unittest.mock import patch
from types import SimpleNamespace
import torch
from pk_calibration import minimax_h3 as h3
from pk_calibration.registry import architecture_options, validate_target_loader, resolve_target


class H3Tests(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(validate_target_loader("minimax_h3", "auto", ["minimax"]), "minimax")
        self.assertIn("minimax_h3", [a["value"] for a in architecture_options(["minimax"])])
        self.assertNotIn("minimax_h3", [a["value"] for a in architecture_options(["qwen_image"])])
        with self.assertRaises(ValueError):
            validate_target_loader("minimax_h3", "qwen_image", ["qwen_image", "minimax"])
        key = SimpleNamespace(meta=SimpleNamespace(target_preset="minimax_h3", flatten_layers=False),
                              weight=torch.zeros(5120, 4))
        self.assertEqual(resolve_target(key), "minimax_h3")
        with self.assertRaises(ValueError):
            resolve_target(key, "Generic")
        key.weight = torch.zeros(1024, 4)
        with self.assertRaises(ValueError):
            resolve_target(key)

    def test_reference_rejection(self):
        for args in ({"images": [object()]}, {"minimax_ref_items": [{"type": "audio"}]},
                     {"videos": [object()]}, {"image": torch.zeros(1)}):
            with self.assertRaises(ValueError):
                h3.reject_references("text", args)
        for prompt in ("embedding:foo", "<|vision_start|>", "<|image_pad|>"):
            with self.assertRaises(ValueError):
                h3.reject_references(prompt, {})
        h3.reject_references("A character says (hello:1.2).", {"images": []})

    def test_tokens(self):
        self.assertEqual(h3.validate_tokens({"q": [[(7, 1.0), (8, 1.0, 3)]]}, "q"),
                         [(7, 1.0), (8, 1.0, 3)])
        for invalid in ({}, {"q": [[]]}, {"q": [[(1, 0.9)]]},
                        {"q": [[({"type": "image"}, 1.0)]]}, {"q": [[(1,1.0)],[(2,1.0)]]}):
            with self.assertRaises(ValueError):
                h3.validate_tokens(invalid)

    def test_token_identity_not_numeric_ids(self):
        class HF:
            def __init__(self, vocab):
                self.vocab = vocab
            def convert_ids_to_tokens(self, ids):
                if isinstance(ids, list):
                    return [self.vocab.get(i) for i in ids]
                return self.vocab.get(ids)
            def convert_tokens_to_ids(self, token):
                return next((i for i, word in self.vocab.items() if word == token), -1)
        a = HF({1: "word", 2: "<|vision_start|>"})
        b = HF({1: "other", 3: "word"})
        self.assertFalse(h3.identical_tokens(a, b, [1], [1]))
        self.assertTrue(h3.identical_tokens(a, b, [1], [3]))
        self.assertEqual(h3.special_id(a, "<|vision_start|>"), 2)
        self.assertIsNone(h3.special_id(b, "<|vision_start|>"))

    def test_raw_source_tokenizer(self):
        class HF:
            def convert_tokens_to_ids(self, token):
                return {"<|image_pad|>": 99}.get(token, -1)
            def convert_ids_to_tokens(self, value):
                return "<|image_pad|>" if value == 99 else None
        class Inner:
            tokenizer = HF()
            def tokenize_with_weights(self, text, **kwargs):
                self.call = (text, kwargs)
                return [[(7, 1.0)]]
        inner = Inner()
        with patch.object(h3, "validate_source", return_value=("q", inner)):
            tokens = h3.source_tokens(object(), "(hello:1.4)")
            self.assertEqual(tokens, {"q": [[(7, 1.0)]]})
            self.assertEqual(inner.call[0], "(hello:1.4)")
            self.assertTrue(inner.call[1]["disable_weights"])
            self.assertEqual(inner.call[1]["min_length"], 1)
            with self.assertRaises(ValueError):
                h3.token_count(object(), {"q": [[(99, 1.0)]]})

    def test_modality_tags_and_shape(self):
        meta = {"attention_mask": torch.ones(1, 3), "pooled_output": torch.zeros(1, 4), "other": "keep"}
        h3.finalize(torch.zeros(1, 3, 5120), meta, 3)
        self.assertEqual(meta["minimax_token_tags"].tolist(), [1, 1, 1])
        self.assertEqual(meta["minimax_token_tags"].dtype, torch.long)
        self.assertEqual(meta["minimax_token_tags"].device.type, "cpu")
        self.assertNotIn("attention_mask", meta)
        self.assertIsNone(meta["pooled_output"])
        self.assertEqual(meta["other"], "keep")
        for tensor, length in ((torch.zeros(1,3,5120), None), (torch.zeros(1,3,5120), 2),
                               (torch.zeros(1,3,1024), 3), (torch.zeros(2,3,5120), 3),
                               (torch.full((1,3,5120), float("nan")), 3)):
            with self.assertRaises(ValueError):
                h3.finalize(tensor, {}, length)


    def test_alignment_checks_decoded_prefixes(self):
        class HF:
            def __init__(self, vocab):
                self.vocab = vocab
            def decode(self, ids, **kwargs):
                return "".join(self.vocab[i] for i in ids)
            def convert_ids_to_tokens(self, ids):
                return [self.vocab[i] for i in ids]
        a, b = HF({1: "a", 2: "b"}), HF({3: "ab", 4: "xx"})
        align = lambda *args, **kwargs: ([0,1], [0,0], [True,True])
        self.assertEqual(h3.alignment(a,b,[1,2],[3],align), ([1],[0],[True]))
        self.assertEqual(h3.alignment(a,b,[1],[4],align,empty=True), ([0],[0],[False]))
        with self.assertRaises(ValueError):
            h3.alignment(a,b,[1,2],[4],align)
        with self.assertRaises(ValueError):
            h3.alignment(a,b,[1,2],[3],align,empty=True)

    def test_native_conditioning_checks(self):
        z = torch.zeros(1,2,5120)
        meta = {"minimax_token_tags": torch.ones(2,dtype=torch.long)}
        self.assertIs(h3.check_native_conditioning([[z,meta]],2,target=True),z)
        with self.assertRaises(ValueError):
            h3.check_native_conditioning([[z,{}]],2,target=True)
        with self.assertRaises(ValueError):
            h3.check_native_conditioning([[z,{"minimax_token_tags":torch.zeros(2,dtype=torch.long)}]],2,target=True)
        with self.assertRaises(ValueError):
            h3.check_native_conditioning([[z,meta]],3)
        with self.assertRaises(ValueError):
            h3.check_native_conditioning([[z,meta],[z,meta]],2)


    def test_native_anchors_and_content_projection(self):
        from pk_calibration.format import PlatoKey, PlatoKeyMeta, save_key, load_key
        from pk_calibration.apply import apply_conditioning
        import tempfile
        from pathlib import Path
        sink = torch.full((5120,), 200.)
        empty = torch.full((5120,), 123.)
        key = PlatoKey(torch.ones(5120,2), torch.zeros(2), torch.zeros(5120),
                       meta=PlatoKeyMeta(target_preset="minimax_h3"),
                       h3_sink=sink, h3_empty=empty)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"h3.safetensors"
            save_key(key,path)
            key = load_key(path)
            self.assertTrue(torch.equal(key.h3_sink,sink))
            self.assertTrue(torch.equal(key.h3_empty,empty))
        x = torch.tensor([[[10000.,10000.],[1.,2.]]])
        cond = apply_conditioning([[x,{}]],key,h3_text_length=2)[0]
        self.assertTrue(torch.equal(cond[0][0,0],sink))
        self.assertTrue(torch.equal(cond[0][0,1],torch.full((5120,),3.)))
        self.assertEqual(cond[1]["minimax_token_tags"].tolist(),[1,1])
        one = apply_conditioning([[x[:,:1],{}]],key,h3_text_length=1,h3_empty=True)[0][0]
        self.assertTrue(torch.equal(one[0,0],empty))
        one = apply_conditioning([[x[:,:1],{}]],key,h3_text_length=1)[0][0]
        self.assertTrue(torch.equal(one[0,0],sink))
        key.h3_sink = None
        with self.assertRaises(ValueError):
            apply_conditioning([[x,{}]],key,h3_text_length=2)

    def test_sink_statistics(self):
        sink = torch.full((5120,),200.)
        v, metrics = h3.measure_sink([sink,sink+0.1],[sink-0.1])
        self.assertTrue(torch.allclose(v,sink+0.05))
        self.assertGreater(metrics["sink_validation_min_cosine"],0.999)
        with self.assertRaises(ValueError):
            h3.measure_sink([sink],[-sink])
        self.assertEqual(h3.content_alignment([0,1,2],[0,1,2],[True,True,True]),
                         [(1,1,True),(2,2,True)])


    def test_video_corpus_filter_and_language_sampling(self):
        from pk_calibration.h3_prompt_corpus import sample_rows
        rows = [{"prompt":f"Scene {i}","language":"en"} for i in range(10)]
        rows += [{"prompt":f"场景 {i}","language":"zh"} for i in range(10)]
        rows += [{"prompt":"<Picture 1> edit","language":"en"},
                 {"prompt":"Remove the vase","style":"edit_ref","language":"en"}]
        result=sample_rows(rows,6,42)
        self.assertEqual(len(result),6)
        self.assertEqual(sum(x.startswith("场景") for x in result),3)
        self.assertEqual(result,sample_rows(rows,6,42))


if __name__ == "__main__":
    unittest.main()
