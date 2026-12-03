"""CPU numerical parity tests. Set PLATO_UPSTREAM to your upstream checkout."""
import os
from pathlib import Path
import sys
import unittest

UPSTREAM=Path(os.environ.get("PLATO_UPSTREAM",str(Path(__file__).resolve().parents[2]/"ComfyUI-PlatoKeys")))
if UPSTREAM.is_dir():
    sys.path.insert(0,str(UPSTREAM))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
try:
    import fit_optimizations as fit
except ImportError:
    fit=None

@unittest.skipIf(fit is None,"Install torch and upstream PlatoKeys or set PLATO_UPSTREAM.")
class FitOptimizationTests(unittest.TestCase):
    def test_reference_parity(self):
        ok,reason=fit.parity_check()
        self.assertTrue(ok,reason)
    def test_timings(self):
        t=fit.Timings()
        self.assertEqual(t.timed("work",lambda:42),42)
        self.assertEqual(t.report()["calls"]["work"],1)
    def test_selective_export(self):
        import types
        pm=fit.pm
        seen=[]
        def export(stats,*args,methods=("procrustes","procrustes_norm","ridge","ridge_norm"),**kwargs):
            seen.extend(methods)
            return {}
        stub=types.SimpleNamespace(_fit_multilayer_and_export=export,
            SufficientStats=pm.SufficientStats,fit_ridge=pm.fit_ridge,fit_procrustes=pm.fit_procrustes,
            _encode_comfy_batches=lambda *a,**kw:None)
        fit.install(stub,("ridge",),fit.Timings())
        stub._fit_multilayer_and_export([])
        self.assertEqual(seen,["ridge"])

    def test_unknown_exporter_uses_reference(self):
        import types
        pm=fit.pm
        calls=[]
        def export(stats,*args,methods=(),**kwargs):
            calls.extend(methods)
            return {}
        stub=types.SimpleNamespace(_fit_multilayer_and_export=export,
            SufficientStats=pm.SufficientStats,fit_ridge=pm.fit_ridge,fit_procrustes=pm.fit_procrustes,
            _encode_comfy_batches=lambda *a,**kw:None)
        timing=fit.Timings()
        fit.install(stub,("procrustes","procrustes_norm","ridge","ridge_norm"),timing)
        self.assertFalse(timing.notes["shared_solutions"])
        stub._fit_multilayer_and_export([])
        self.assertEqual(len(calls),4)

    def test_shared_exporter_uses_one_solve_per_family(self):
        import torch
        import types
        from unittest.mock import patch
        pm=fit.pm
        g=torch.Generator().manual_seed(34)
        x=torch.randn(48,8,generator=g,dtype=torch.float64)
        y=x @ torch.randn(8,5,generator=g,dtype=torch.float64)
        st=pm.SufficientStats(8,5)
        st.update(x[:32],y[:32])
        vx,vy=x[32:],y[32:]
        expected=(pm.fit_procrustes(st,scale_mode="ls"),
                  pm.fit_procrustes(st,scale_mode="variance"),
                  pm.fit_ridge(st,val_x=vx,val_y=vy),
                  pm.fit_ridge(st,val_x=vx,val_y=vy,match_variance=True))
        def export(stats,*args,methods=(),**kwargs):
            return [stub.fit_procrustes(st,scale_mode="variance" if method.endswith("_norm") else "ls")
                    if method.startswith("procrustes") else
                    stub.fit_ridge(st,val_x=vx,val_y=vy,match_variance=method.endswith("_norm"))
                    for method in methods]
        stub=types.SimpleNamespace(_fit_multilayer_and_export=export,
            SufficientStats=pm.SufficientStats,fit_ridge=pm.fit_ridge,fit_procrustes=pm.fit_procrustes,
            _encode_comfy_batches=lambda *a,**kw:None)
        timing=fit.Timings()
        with patch.object(fit,"EXPORT_FINGERPRINT",fit.fingerprint(export)):
            fit.install(stub,("procrustes","procrustes_norm","ridge","ridge_norm"),timing)
        if not timing.notes["shared_solutions"]:
            self.skipTest(timing.notes["shared_solution_check"])
        actual=stub._fit_multilayer_and_export([st])
        self.assertEqual(timing.calls["ridge_shared_solve"],1)
        self.assertEqual(timing.calls["procrustes_shared_solve"],1)
        self.assertEqual(timing.calls["ridge_shared_reuse"],1)
        self.assertEqual(timing.calls["procrustes_shared_reuse"],1)
        for a,b in zip(actual,expected):
            torch.testing.assert_close(a.weight,b.weight,rtol=1e-6,atol=1e-7)
            self.assertEqual(a.meta.ridge_alpha,b.meta.ridge_alpha)
