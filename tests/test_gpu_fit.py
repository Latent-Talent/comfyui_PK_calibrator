import unittest
from unittest.mock import patch
import torch
from pk_calibration import gpu_fit as gf
from pk_calibration.math import SufficientStats,fit_ridge,evaluate_key


class GPUFitTests(unittest.TestCase):
    def parity(self,device):
        g=torch.Generator().manual_seed(912)
        x=torch.randn(384,23,generator=g)+100
        y=x@torch.randn(23,31,generator=g)+.1*torch.randn(384,31,generator=g)
        x=x.bfloat16()
        y=y.bfloat16()
        reference=SufficientStats(23,31)
        actual=gf.GPUStats(23,31,device)
        for i in range(0,300,37):
            a,b=x[i:min(i+37,300)],y[i:min(i+37,300)]
            reference.update(a,b,num_prompts=1)
            actual.update(a,b,num_prompts=1)
        actual.finish()
        self.assertEqual(reference.token_count,actual.token_count)
        self.assertEqual(reference.prompt_count,actual.prompt_count)
        for a,b in zip(reference.centered(),actual.centered()):
            self.assertEqual(b.dtype,torch.float64)
            torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-4)
        a=fit_ridge(reference,val_x=x[300:],val_y=y[300:])
        b=fit_ridge(actual,val_x=x[300:],val_y=y[300:])
        self.assertEqual(a.meta.ridge_alpha,b.meta.ridge_alpha)
        torch.testing.assert_close(a.weight,b.weight,rtol=2e-4,atol=2e-5)
        return reference,x[300:],y[300:]

    def test_mixed_precision_statistics_cpu_math(self):
        self.parity("cpu")

    def test_oom_fallback_does_not_duplicate_batches(self):
        x=torch.randn(20,4)
        y=torch.randn(20,5)
        st=gf.GPUStats(4,5,"cpu")
        st.update(x[:10],y[:10])
        with patch.object(st,"_partials",side_effect=torch.OutOfMemoryError("mock")):
            st.update(x[10:],y[10:])
        ref=SufficientStats(4,5)
        ref.update(x,y)
        self.assertEqual(st.token_count,20)
        torch.testing.assert_close(st.sum_xy,ref.sum_xy,rtol=1e-6,atol=1e-5)

    def test_cpu_budget_fallback(self):
        with patch.object(gf,"cuda_budget",return_value=None):
            stats=gf.make_stats(SufficientStats,2,4,5,True)
        self.assertTrue(all(type(s) is SufficientStats for s in stats))

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA unavailable")
    def test_cuda_stats_and_validation(self):
        st,x,y=self.parity("cuda")
        result=gf.ridge_cuda_pair(st,val_x=x,val_y=y)
        self.assertIsNotNone(result)
        for norm,actual in zip((False,True),result):
            ref=fit_ridge(st,val_x=x,val_y=y,match_variance=norm)
            self.assertEqual(actual.meta.ridge_alpha,ref.meta.ridge_alpha)
            torch.testing.assert_close(actual.weight,ref.weight,rtol=1e-5,atol=1e-6)
            a,b=evaluate_key(ref,x,y),gf.evaluate_auto(actual,x,y)
            for name in vars(a):
                self.assertAlmostEqual(getattr(a,name),getattr(b,name),places=4)
