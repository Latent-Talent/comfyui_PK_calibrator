"""Unit tests for native runner's scoped adapters (no GPU required)."""
import importlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

pkg=types.ModuleType("_pk_native_test")
pkg.__path__=[str(Path(__file__).resolve().parents[1])]
comfy=types.ModuleType("comfy")
comfy.__path__=[]
mm=types.ModuleType("comfy.model_management")
utils=types.ModuleType("comfy.utils")
utils.PROGRESS_BAR_HOOK=None
def set_hook(hook):utils.PROGRESS_BAR_HOOK=hook
utils.set_progress_bar_global_hook=set_hook
comfy.utils=utils
comfy.model_management=mm
lora=types.ModuleType("_pk_native_test.lora_calibrate")
with patch.dict(sys.modules,{"_pk_native_test":pkg,"comfy":comfy,"comfy.model_management":mm,
                             "comfy.utils":utils,"_pk_native_test.lora_calibrate":lora}):
    native=importlib.import_module("_pk_native_test.native_calibrate")

class NativeAdapterTests(unittest.TestCase):
    def test_scratch_is_local(self):
        with tempfile.TemporaryDirectory() as root:
            scratch=native.Scratch(root)
            path=scratch.mkdtemp(prefix="test_")
            self.assertEqual(Path(path).parent,Path(root))
            with scratch.TemporaryDirectory() as other:
                self.assertEqual(Path(other).parent,Path(root))
    def test_progress_hook_restored_after_error(self):
        calls=[]
        prior=lambda *args,**kwargs:calls.append("public")
        utils.PROGRESS_BAR_HOOK=prior
        with self.assertRaises(RuntimeError):
            with native.quiet_progress(lambda:calls.append("check")):
                utils.PROGRESS_BAR_HOOK(1,2,None)
                raise RuntimeError("test")
        self.assertIs(utils.PROGRESS_BAR_HOOK,prior)
        self.assertEqual(calls,["check"])
