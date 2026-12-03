"""Pure benchmark planning: fixed native graph, deterministic sample selection."""
import random
import re
from .semantic_pairs import validated

VARIANTS=("native_original","native_enhanced","shared_query")
RUN_ID=re.compile(r"^[0-9a-f]{32}$")
NEGATIVE="worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts, sepia"


def select_pairs(rows,split,limit,sample_seed):
    if split not in ("train","validation"):raise ValueError("Invalid split.")
    pairs={}
    for row in rows:
        if row.get("prepared_split")!=split:continue
        if row.get("prepared_semantic_pair") is not True:raise ValueError("Expected prepared semantic pairs.")
        p=validated(row)
        if p is None:raise ValueError("Invalid semantic pair.")
        if p["original_sha256"] in pairs:raise ValueError("Duplicate student prompt.")
        pairs[p["original_sha256"]]=p
    result=list(pairs.values())
    if not result:raise ValueError("No pairs in selected split.")
    random.Random(sample_seed).shuffle(result)
    return result[:limit]


def graph(cfg,pair,seed,run_id,index):
    if not RUN_ID.fullmatch(run_id):raise ValueError("Invalid benchmark run ID.")
    def node(kind,**inputs):return dict(class_type=kind,inputs=inputs)
    nodes={
        "1":node("UNETLoader",unet_name=cfg["model"],weight_dtype="default"),
        "2":node("CLIPLoader",clip_name=cfg["clip"],type="stable_diffusion",device="default"),
        "3":node("VAELoader",vae_name=cfg["vae"]),
        "4":node("EmptyLatentImage",width=cfg["width"],height=cfg["height"],batch_size=1),
        "5":node("CLIPTextEncode",clip=["2",0],text=cfg["negative"]),
        "6":node("pk_calibrator.AnimaSemanticTeacher",native_anima_clip=["2",0],original=pair["original"],enhanced=pair["enhanced"]),
        "7":node("pk_calibrator.AnimaBenchmarkModel",model=["1",0]),
    }
    model=["7",0]
    if cfg.get("lora"):
        nodes["8"]=node("LoraLoaderModelOnly",model=model,lora_name=cfg["lora"],strength_model=cfg["lora_strength"])
        model=["8",0]
    positives={v:["6",i] for i,v in enumerate(VARIANTS)}
    if cfg.get("key"):
        nodes["9"]=node("CLIPLoader",clip_name=cfg["source"],type=cfg["source_type"],device="default")
        nodes["10"]=node("pk_calibrator.Load",key_name=cfg["key"])
        # API graphs must supply advanced widget inputs explicitly; Python
        # execute() defaults do not satisfy ComfyUI prompt validation.
        nodes["11"]=node("pk_calibrator.Encode",clip=["9",0],plato_key=["10",0],text=pair["original"],
                         contrast=1.0,scale_multiplier=1.0,norm_match="off",
                         honor_key_template=True,honor_key_layer=True)
        positives["baseline_plato"]=["11",0]
    outputs={}
    for i,(variant,positive) in enumerate(positives.items()):
        sampler,decode,save=map(str,range(20+i*3,23+i*3))
        nodes[sampler]=node("KSampler",model=model,seed=seed,steps=cfg["steps"],cfg=cfg["cfg"],
                            sampler_name=cfg["sampler"],scheduler=cfg["scheduler"],
                            positive=positive,negative=["5",0],latent_image=["4",0],denoise=1.0)
        nodes[decode]=node("VAEDecode",samples=[sampler,0],vae=["3",0])
        nodes[save]=node("SaveImage",images=[decode,0],filename_prefix=f"pk_anima_benchmark/{run_id}/{index:04d}_{variant}")
        outputs[variant]=save
    return nodes,outputs
