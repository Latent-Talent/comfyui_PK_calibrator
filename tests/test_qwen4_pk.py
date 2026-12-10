import unittest
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from pathlib import Path

import torch
from pk_calibration import qwen4
from pk_calibration.format import PlatoKeyMeta
from pk_calibration.registry import validate_target_loader
from pk_calibration.engine import proportional_source_layers


class Qwen4PKTests(unittest.TestCase):
    def test_krea_taps(self):
        self.assertEqual(proportional_source_layers(list(range(2,36,3)),36,40),
                         [2,6,9,12,16,19,22,26,29,32,36,39])

    def test_raw_template_and_prefix(self):
        class Backend:
            def encode(self,text,**kwargs):
                return list(text.encode("utf8"))
        class Clip:
            tokenizer=SimpleNamespace(backend=Backend())
            def tokenize(self,text,**kwargs):
                assert kwargs=={"skip_template":True}
                return qwen4.pack_ids(self.tokenizer.backend.encode(text))
        prefix="<|im_start|>system\nx<|im_end|>\n<|im_start|>user\n"
        text=prefix+"test"
        ids,cut=qwen4.source_ids(Clip(),text,"krea2_user",1000)
        self.assertEqual(cut,len(prefix))
        self.assertEqual(bytes(ids[cut:]),b"test")
        with self.assertRaises(ValueError):
            qwen4.source_ids(Clip(),text,"krea2_user",10)

    def test_source_contract_roundtrip(self):
        meta=PlatoKeyMeta(source_contract=qwen4.CONTRACT,source_checkpoint_signature="sampled-sha256:abc")
        restored=PlatoKeyMeta.from_header(meta.to_header())
        self.assertEqual(restored.source_contract,qwen4.CONTRACT)
        self.assertEqual(restored.source_checkpoint_signature,"sampled-sha256:abc")

    def test_native_moss_preferred(self):
        self.assertEqual(validate_target_loader("moss_image","auto",["moss_image","qwen_image"]),"moss_image")
        self.assertEqual(validate_target_loader("moss_image","auto",["qwen_image"]),"qwen_image")

    def test_native_batch_extraction(self):
        from contextlib import contextmanager
        class Clip:
            @contextmanager
            def pk_hidden_state_session(self,tokens):
                self.admitted=len(tokens["qwen4"][0])
                def extract(tokens,layers):
                    ids=torch.tensor([p[0] for p in tokens["qwen4"][0]],dtype=torch.float32)
                    return torch.stack([ids,ids+10]).reshape(1,2,-1,1)
                yield extract
        clip=Clip()
        with TemporaryDirectory() as tmp:
            self.assertEqual(qwen4.encode_batches(clip,[[1,2,3],[4,5]],[1,0],[[0,1],[1]],
                layer_spec=[1,2],batch_size=2,cache_dir=Path(tmp),tag="src"),(2,1))
            self.assertEqual(clip.admitted,3)
            saved=torch.load(Path(tmp)/"src_000000.pt",weights_only=True)
            self.assertEqual(saved[0].dtype,torch.bfloat16)
            torch.testing.assert_close(saved[0].float(),torch.tensor([[[2.],[3.]],[[12.],[13.]]]))
            torch.testing.assert_close(saved[1].float(),torch.tensor([[[5.]],[[15.]]]))


    def test_native_adapter_registration_and_encoding(self):
        from unittest.mock import patch
        from pk_calibration.format import PlatoKey
        key=PlatoKey(weight=torch.eye(2),mu_x=torch.zeros(2),mu_y=torch.zeros(2),
                    meta=PlatoKeyMeta(source_layer="last",target_preset="moss_image",
                                     source_contract=qwen4.CONTRACT,source_template="",
                                     strip_prompt=False,strip_prefix_mode=""),
                    scale=1.,source_token_rms=1.,target_token_rms=1.)
        class Clip:
            def pk_raw_tokenize(self,text):
                return qwen4.pack_ids([len(text)])
            def tokenize(self,*args,**kwargs):
                raise AssertionError("Raw tokenization must bypass adapter dispatch")
            def pk_hidden_states(self,tokens,layers):
                assert layers=="last"
                return torch.tensor([[[[2.,3.]]]])
            def with_pk_conditioning_adapter(self,adapter):
                return SimpleNamespace(adapter=adapter)
        clip=Clip()
        with patch.object(qwen4,"validate_key"):
            result=qwen4.patch_native(clip,key)
        tokens=result.adapter.tokenize(clip,"hello")
        self.assertEqual(tokens,qwen4.pack_ids([5]))
        cond,pooled,extra=result.adapter.encode(clip,tokens)
        torch.testing.assert_close(cond,torch.tensor([[[2.,3.]]]))
        self.assertIsNone(pooled)
        self.assertNotIn("pooled_output",extra)

    def test_old_native_interface_fails_with_update_instruction(self):
        from unittest.mock import patch
        with patch.object(qwen4,"validate_key"):
            with self.assertRaisesRegex(RuntimeError,"Update ComfyUI-Native-LLM-API"):
                qwen4.patch_native(SimpleNamespace(),SimpleNamespace())
