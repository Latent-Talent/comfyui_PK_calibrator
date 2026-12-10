import tempfile
import unittest
from pathlib import Path
import torch
from lora_calibrate import TrainingBatchRecorder
from pk_calibration.gpu_fit import GPUStats
from pk_calibration.math import SufficientStats


class ResidualRecorderTests(unittest.TestCase):
    def test_gpu_cpu_and_fallback_recording(self):
        from unittest.mock import patch
        for stats in (SufficientStats(4,5),GPUStats(4,5,"cpu")):
            with self.subTest(backend=type(stats).__name__),tempfile.TemporaryDirectory() as tmp:
                recorder=TrainingBatchRecorder(tmp)
                x=torch.arange(40,dtype=torch.float32).reshape(10,4).bfloat16()*4096
                y=torch.randn(10,5).half()
                stats.update(x[:5],y[:5],num_prompts=1)
                recorder(0,x[:5],y[:5])
                if isinstance(stats,GPUStats):
                    with patch.object(stats,"_partials",side_effect=torch.OutOfMemoryError("mock")):
                        stats.update(x[5:],y[5:],num_prompts=1)
                else:
                    stats.update(x[5:],y[5:],num_prompts=1)
                recorder(0,x[5:],y[5:])
                recorder.validate([stats])
                self.assertEqual(len(recorder.files[0]),2)
                parts=[torch.load(p,weights_only=True) for p in recorder.files[0]]
                self.assertEqual(parts[0][0].dtype,torch.bfloat16)
                torch.testing.assert_close(torch.cat([a for a,b in parts]),x,rtol=0,atol=0)
                torch.testing.assert_close(torch.cat([b for a,b in parts]),y,rtol=0,atol=0)

    def test_all_layers_and_missing_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            recorder=TrainingBatchRecorder(tmp)
            stats=[SufficientStats(2,3) for _ in range(12)]
            for i,st in enumerate(stats):
                x=torch.randn(4,2)
                y=torch.randn(4,3)
                st.update(x,y)
                if i!=11:
                    recorder(i,x,y)
            with self.assertRaisesRegex(RuntimeError,"layer 12"):
                recorder.validate(stats)
            recorder(11,x,y)
            recorder.validate(stats)

    def test_recovery_publishes_only_completed_ridge(self):
        from pk_calibration.format import PlatoKey,PlatoKeyMeta,save_key
        from pk_calibration.recovery import recover_ridge
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            export=root/"export";export.mkdir()
            log=root/"log";log.write_text("refinement failed")
            meta=PlatoKeyMeta(target_preset="moss_image",method="ridge",d_source=2,d_target=4096,
                              num_layers=1,metrics={"token_cosine":.9})
            key=PlatoKey(weight=torch.zeros(4096,2),mu_x=torch.zeros(2),mu_y=torch.zeros(4096),
                         meta=meta,scale=1.,source_token_rms=1.,target_token_rms=1.)
            save_key(key,export/"test_ridge.safetensors",dtype=torch.float16)
            (export/"test_ridge_lora.safetensors").write_text("incomplete")
            dest=root/"recovered"
            path=recover_ridge(export,dest,"test","moss_image",log)
            self.assertTrue(path.is_file())
            self.assertFalse((dest/"test_ridge_lora.safetensors").exists())
            self.assertTrue((dest/"test_metrics.json").is_file())
