import unittest
from pk_calibration import flux3
from pk_calibration.registry import architecture_options,validate_target_loader

class Flux3Tests(unittest.TestCase):
    def test_padding_preserves_input_and_word_ids(self):
        tokens={"qwen":[[(1,1.,1),(2,1.,2),(99,1.,0)]]}
        out=flux3.pad_tokens(tokens,99)
        self.assertEqual(len(out["qwen"][0]),80)
        self.assertEqual(out["qwen"][0][-1],(99,1.,0))
        self.assertEqual(len(tokens["qwen"][0]),3)
        self.assertEqual(flux3.pad_tokens(out,99),out)

    def test_padding_boundary_and_reject(self):
        self.assertEqual(len(flux3.pad_tokens({"q":[[(1,1.)]*81]},99)["q"][0]),160)
        with self.assertRaises(ValueError):flux3.pad_tokens({"q":[[(1,1.)]*81]},99,80)
        with self.assertRaises(ValueError):flux3.pad_tokens({"q":[[(1,0.5)]]},99)
        with self.assertRaises(ValueError):flux3.pad_tokens({"q":[[(1,1.),(99,1.),(2,1.)]]},99)

    def test_pad_alignment(self):
        def align(a,b):
            self.assertEqual(a,[1,2])
            self.assertEqual(b,[3,4,5])
            return [0,1],[0,2],[True,True]
        si,ti,cm=flux3.alignment_with_padding([1,2]+[99]*78,[3,4,5]+[98]*77,99,98,align)
        self.assertEqual(len(si),10)
        self.assertEqual((si[-1],ti[-1]),(79,79))
        self.assertEqual(cm,[True,True]+[False]*8)

    def test_availability(self):
        self.assertEqual(validate_target_loader("flux3","auto",["flux3"]),"flux3")
        with self.assertRaises(ValueError):validate_target_loader("flux3","auto",["qwen_image"])
        self.assertNotIn("flux3",[x["value"] for x in architecture_options(["qwen_image"])])
