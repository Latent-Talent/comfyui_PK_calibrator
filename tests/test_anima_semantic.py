import unittest
import torch
from pk_calibration.anima_semantic import adapter_prefix,shared_queries,adapted,aligned_metrics


class FakeAdapter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor=torch.nn.Parameter(torch.tensor(1.0),requires_grad=False)
    def forward(self,states,ids):
        return states.mean(1,keepdim=True).expand(-1,ids.shape[1],-1)*self.anchor


def cond(hidden,ids,weights):
    return [[hidden,dict(t5xxl_ids=torch.tensor(ids,dtype=torch.int32),t5xxl_weights=torch.tensor(weights,dtype=torch.float32))]]


class SemanticTests(unittest.TestCase):
    def test_prefix(self):
        self.assertEqual(adapter_prefix(["model.diffusion_model.llm_adapter.embed.weight"]),"model.diffusion_model.llm_adapter.")
        for keys in ([],["llm_adapter.embed.weight","x.llm_adapter.embed.weight"]):
            with self.assertRaises(ValueError):adapter_prefix(keys)

    def test_shared_query_preserves_original_weights(self):
        a=cond(torch.ones(1,2,1024),[1,2],[1.,0.5])
        b=cond(torch.zeros(1,4,1024),[3,4,5],[1.,1.,1.])
        c=shared_queries(a,b)
        self.assertIs(c[0][0],b[0][0])
        self.assertTrue(torch.equal(c[0][1]["t5xxl_ids"],a[0][1]["t5xxl_ids"]))
        self.assertTrue(torch.equal(c[0][1]["t5xxl_weights"],a[0][1]["t5xxl_weights"]))
        self.assertEqual(b[0][1]["t5xxl_ids"].numel(),3)

    def test_adapter_padding_weights_and_gradients(self):
        x=torch.ones(1,3,1024,requires_grad=True)
        adapter=FakeAdapter()
        y=adapted(adapter,x,torch.tensor([1,2]),torch.tensor([1.,0.5]))
        self.assertEqual(tuple(y.shape),(1,512,1024))
        self.assertTrue(torch.all(y[:,1]==0.5))
        self.assertTrue(torch.all(y[:,2:]==0))
        y.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertIsNone(adapter.anchor.grad)
        self.assertAlmostEqual(aligned_metrics(y[:,:2],y[:,:2])["cosine"],1.,places=5)
        with self.assertRaises(ValueError):aligned_metrics(y,y[:,:2])
