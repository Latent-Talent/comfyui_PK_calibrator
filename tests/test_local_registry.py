import unittest
from types import SimpleNamespace
from pk_calibration.registry import resolve_target

class LocalRegistryTests(unittest.TestCase):
    def key(self,preset,shape,flatten):
        return SimpleNamespace(weight=SimpleNamespace(shape=shape,ndim=len(shape)),
            meta=SimpleNamespace(target_preset=preset,flatten_layers=flatten))
    def test_auto(self):
        self.assertEqual(resolve_target(self.key("krea2",(12,2560,5120),True)),"krea2")
        self.assertEqual(resolve_target(self.key("moss_image",(4096,5120),False)),"moss_image")
        self.assertEqual(resolve_target(self.key("anima",(1024,5120),False)),"anima")
        with self.assertRaises(ValueError): resolve_target(self.key("anima",(4096,5120),False))
        self.assertEqual(resolve_target(self.key("unknown",(2560,5120),False)),"Generic")
    def test_mismatch(self):
        key=self.key("krea2",(12,2560,5120),True)
        with self.assertRaises(ValueError):resolve_target(key,"moss_image")
        with self.assertRaises(ValueError):resolve_target(self.key("krea2",(8,2560,5120),True))
        self.assertEqual(resolve_target(key,"Generic"),"Generic")
