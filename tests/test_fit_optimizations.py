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
