import unittest
import tempfile
from prompt_library import PromptLibrary
from processing.prepare import prepare, quotas
from prepared_calibrate import prepared_prompts

class PrepareTests(unittest.TestCase):
    def test_quota(self):
        self.assertEqual(quotas(11,{"a":2,"b":1}),{"a":7,"b":4})

    def test_snapshot_and_split(self):
        with tempfile.TemporaryDirectory() as root:
            lib=PromptLibrary(root)
            lib.publish("A",[{"prompt":f"red object {i}"} for i in range(50)])
            lib.publish("B",[{"prompt":f"blue object {i}"} for i in range(50)])
            data={"sources":[{"name":"A","weight":3},{"name":"B","weight":1}],
                  "total":40,"validation":4,"seed":12}
            rows,report=prepare(lib,data)
            self.assertTrue(report["ready"])
            self.assertEqual(report["selected"],{"A":30,"B":10})
            self.assertEqual(rows[:4],[r for r in rows if r["prepared_split"]=="validation"])
            self.assertEqual(prepare(lib,data)[0],rows)
            lib.publish("Ready",rows,kind="prepared",metadata=report)
            self.assertEqual(prepared_prompts(40,prompts_file=lib.export("Ready"))[0],[r["prompt"] for r in rows])

    def test_shortfall(self):
        with tempfile.TemporaryDirectory() as root:
            lib=PromptLibrary(root)
            lib.publish("A",[{"prompt":f"red {i}"} for i in range(12)])
            lib.publish("B",[{"prompt":f"red {i}"} for i in range(12)])
            rows,r=prepare(lib,{"sources":[{"name":"A","weight":1},{"name":"B","weight":1}],"total":20,"validation":2})
            self.assertFalse(r["ready"])
            self.assertEqual(len(rows),12)
