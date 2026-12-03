import unittest
from processing.anima_benchmark import graph, select_pairs
from processing.semantic_pairs import pair,FORMAT


class BenchmarkTests(unittest.TestCase):
    def test_graph_has_identical_sampling_and_distinct_conditioning(self):
        cfg=dict(model="anima",clip="qwen",vae="vae",width=768,height=768,negative="",steps=30,cfg=4.,sampler="euler",scheduler="simple")
        g,out=graph(cfg,{"original":"red cat","enhanced":"red cat sitting"},42,"a"*32,1)
        self.assertEqual(set(out),{"native_original","native_enhanced","shared_query"})
        samplers=[n["inputs"] for n in g.values() if n["class_type"]=="KSampler"]
        self.assertEqual(len(samplers),3)
        self.assertEqual([s["positive"] for s in samplers],[["6",0],["6",1],["6",2]])
        self.assertTrue(all({k:v for k,v in s.items() if k!="positive"}=={k:v for k,v in samplers[0].items() if k!="positive"} for s in samplers))
        self.assertTrue(all(g[v]["inputs"]["filename_prefix"].startswith("pk_anima_benchmark/"+"a"*32+"/") for v in out.values()))

    def test_optional_plato_baseline_supplies_all_required_inputs(self):
        cfg=dict(model="anima",clip="qwen",vae="vae",width=768,height=768,negative="",steps=30,
                 cfg=4.,sampler="euler",scheduler="simple",key="anima-key.safetensors",
                 source="large-qwen.safetensors",source_type="qwen_image")
        g,out=graph(cfg,{"original":"red cat","enhanced":"red cat sitting"},42,"a"*32,1)
        self.assertEqual(len(out),4)
        self.assertEqual(g["11"]["inputs"],dict(clip=["9",0],plato_key=["10",0],text="red cat",
                              contrast=1.0,scale_multiplier=1.0,norm_match="off",
                              honor_key_template=True,honor_key_layer=True))
        samplers=[n["inputs"] for n in g.values() if n["class_type"]=="KSampler"]
        self.assertEqual(len(samplers),4)
        self.assertEqual(samplers[-1]["positive"],["11",0])
        self.assertTrue(all({k:v for k,v in s.items() if k!="positive"}=={k:v for k,v in samplers[0].items() if k!="positive"} for s in samplers))

    def test_split_and_deterministic_sampling(self):
        rows=[dict(prompt=f"cat {i}",semantic_pair=pair(f"cat {i}",f"animal {i}"),prepared_semantic_pair=True,
                   prepared_split="validation" if i<5 else "train") for i in range(20)]
        a=select_pairs(rows,"validation",3,42)
        self.assertEqual(a,select_pairs(rows,"validation",3,42))
        self.assertEqual(len(a),3)
        self.assertTrue(all(int(p["original"].split()[-1])<5 for p in a))
