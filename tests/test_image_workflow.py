"""Regression coverage for embedded editable workflows."""
import importlib.util
import io
import json
from pathlib import Path
import unittest

from PIL import Image, PngImagePlugin, features

spec = importlib.util.spec_from_file_location("pk_image_workflow", Path(__file__).resolve().parents[1] / "image_workflow.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

GRAPH = json.dumps({"nodes": [{"id": 1, "type": "KSampler"}], "links": [], "version": 0.4})


def png(metadata):
    output = io.BytesIO()
    Image.new("RGB", (1, 1)).save(output, format="PNG", pnginfo=metadata)
    return output.getvalue()


class WorkflowTests(unittest.TestCase):
    def test_png_text(self):
        for compressed in (False, True):
            metadata = PngImagePlugin.PngInfo()
            metadata.add_text("workflow", GRAPH, zip=compressed)
            self.assertEqual(module.workflow_from_bytes(png(metadata)), GRAPH)

    def test_png_international_text(self):
        for compressed in (False, True):
            metadata = PngImagePlugin.PngInfo()
            metadata.add_itxt("workflow", GRAPH, zip=compressed)
            self.assertEqual(module.workflow_from_bytes(png(metadata)), GRAPH)

    def test_no_graph_or_invalid_graph(self):
        for value in (None, "{broken", '{"1":{"class_type":"KSampler"}}', '{"nodes":[]}', "txt2img"):
            metadata = PngImagePlugin.PngInfo()
            metadata.add_text("prompt", GRAPH)
            if value is not None:
                metadata.add_text("workflow", value)
            self.assertIsNone(module.workflow_from_bytes(png(metadata)))

    @unittest.skipUnless(features.check("webp"), "Pillow has no WebP support")
    def test_webp_exif(self):
        output = io.BytesIO()
        exif = Image.Exif()
        exif[270] = "workflow:" + GRAPH
        Image.new("RGB", (1, 1)).save(output, format="WEBP", exif=exif)
        self.assertEqual(module.workflow_from_bytes(output.getvalue()), GRAPH)

    def test_civitai_meta_comfy(self):
        graph = json.loads(GRAPH)
        for value in ({"comfy": {"workflow": graph}}, {"comfy": json.dumps({"workflow": GRAPH})}, {"workflow": GRAPH}, graph):
            self.assertEqual(json.loads(module.workflow_from_metadata(value)), graph)
        self.assertIsNone(module.workflow_from_metadata({"workflow": "txt2img", "comfy": {"prompt": {"1": {"class_type": "KSampler"}}}}))

    def test_legacy_user_comment(self):
        payload = json.dumps({"workflow": GRAPH})
        for comment in (b"ASCII\0\0\0" + payload.encode(), b"UNICODE\0" + payload.encode("utf-16-be")):
            self.assertEqual(json.loads(module.workflow_from_metadata(comment)), json.loads(GRAPH))

    def test_comfy_private_chunk(self):
        metadata = PngImagePlugin.PngInfo()
        metadata.add(b"comf", b"workflow\0" + GRAPH.encode("utf-8"))
        detected = module.import_from_bytes(png(metadata))
        self.assertEqual(detected["workflow_kind"], "graph")
        self.assertEqual(json.loads(detected["workflow"]), json.loads(GRAPH))

    def test_api_prompt_only(self):
        metadata = PngImagePlugin.PngInfo()
        api = {"1": {"class_type": "KSampler", "inputs": {"seed": 123}}}
        metadata.add_text("prompt", json.dumps(api))
        detected = module.import_from_bytes(png(metadata))
        self.assertEqual(detected["workflow_kind"], "api")
        self.assertEqual(json.loads(detected["workflow"]), api)

    def test_parameters_only(self):
        import base64
        metadata = PngImagePlugin.PngInfo()
        params = "portrait\nNegative prompt: blurry\nSteps: 20, Sampler: Euler, Seed: 42"
        metadata.add_text("parameters", params)
        detected = module.import_from_bytes(png(metadata))
        self.assertEqual(detected["workflow_kind"], "parameters")
        with Image.open(io.BytesIO(base64.b64decode(detected["workflow"]))) as image:
            self.assertEqual(image.info["parameters"], params)

    def test_plain_prompt_is_not_a_workflow(self):
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("prompt", "a portrait")
        self.assertIsNone(module.import_from_bytes(png(metadata)))

    def test_nullable_links_and_nonfinite_values(self):
        graph = {"nodes": [{"type": "KSampler", "widgets_values": [float("nan")]}], "links": None}
        detected = module.import_from_metadata({"workflow": graph})
        self.assertEqual(detected["workflow_kind"], "graph")
        self.assertIn("NaN", detected["workflow"])

    def test_bad_bytes(self):
        self.assertIsNone(module.workflow_from_bytes(b"not an image"))

    def test_oversized_workflow(self):
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("workflow", " " * (module.MAX_WORKFLOW_BYTES + 1), zip=True)
        self.assertIsNone(module.workflow_from_bytes(png(metadata)))


if __name__ == "__main__":
    unittest.main()
