import {fieldTip,tip} from "./setting_help.js";
import {builtins,readPresets,writePresets} from "./calibration_presets.js";
const session={source:"",target:"",preset:"krea2",source_clip_type:"qwen_image",target_clip_type:"auto",
    prompt_set:"(none)",quality:"quick test",method:"ridge",num_prompts:2000,val_prompts:150,batch_size:1,
    max_length:256,save_dtype:"fp16",seed:42,output_name:"",source_layers:"",target_layers:"",concat_source_layers:false,
    lora_rank:64,lora_epochs:3,lora_lr:.0001,lora_batch:256,lora_device:"auto",
    custom_prompts:"",prompts_file:"",cache_directory:"",append_hf_prompts:false};
export function createCalibrate(panel,{el,field,request,toolbar}){
    el("h3","Calibrate Plato Keys",panel);
    el("p","Fit a replacement text encoder to the original encoder's conditioning space. No workflow is needed.",panel);
    const controls={},sets=new Map();
    let closed=false,busy=false,starting=false,polling=false,cancelling=false,epoch=0,available=false,current={status:"idle"},outputSignature="";
    function select(parent,k,label,options,help){
        const input=controls[k]=field(parent,label,"select",String(session[k]),options);fieldTip(input,help);return input;
    }
    function str(parent,k,label,help,tag="input"){
        const input=controls[k]=field(parent,label,tag,session[k]);fieldTip(input,help);return input;
    }
    function num(parent,k,label,min,max,step,help){
        const input=str(parent,k,label,help);input.type="number";input.min=min;input.max=max;input.step=step;return input;
    }
    function check(parent,k,label,help){
        const wrap=el("label","",parent);wrap.style.cssText="flex-direction:row;align-items:center";
        const input=controls[k]=el("input","",wrap);input.type="checkbox";input.checked=session[k];el("span",label,wrap);fieldTip(input,help);return input;
    }
    function grid(parent){const x=el("div","",parent);x.className="pk-grid";return x;}
    const profile=el("fieldset","",panel);el("legend","Calibration presets",profile);
    const presetSelect=field(profile,"Profile","select","Built-in:Quick test",[]);
    const name=field(profile,"Saved profile name","input","");name.maxLength=80;name.placeholder="Name for current settings";
    const presetActions=el("div","",profile);presetActions.className="pk-actions";
    const apply=el("button","Apply profile",presetActions),savePreset=el("button","Save profile",presetActions),remove=el("button","Delete profile",presetActions);
    const profileStatus=el("p","",profile);
    const modelsBox=el("fieldset","",panel);el("legend","Models and architecture",modelsBox);
    select(modelsBox,"source","Replacement source encoder",[],"Larger compatible encoder to align.");
    select(modelsBox,"target","Original target encoder",[],"Original encoder expected by the diffusion model.");
    const modelGrid=grid(modelsBox);
    select(modelGrid,"preset","Architecture",["krea2","moss_image","flux3","anima","minimax_h3"],"Diffusion model architecture, not the source LLM architecture.");
    select(modelGrid,"source_clip_type","Source CLIP type",[],"Native loader type for source.");
    select(modelGrid,"target_clip_type","Target CLIP type",[],"Auto uses architecture default.");
    const refresh=el("button","Refresh models and datasets",modelsBox);
    const corpus=el("fieldset","",panel);el("legend","Calibration dataset",corpus);
    select(corpus,"prompt_set","Saved prompt set",["(none)"],"Prepared sets use exact membership and validation split. Other sets use legacy sampling.");
    const corpusInfo=el("p","",corpus);
    const legacy=el("div","",corpus);
    select(legacy,"quality","Quality profile",["quick test","production","extended","custom"],"Built-in prompt budgets or manual count.");
    const counts=grid(legacy);
    num(counts,"num_prompts","Total prompts",20,50000,1,"Custom corpus size, including validation.");
    num(counts,"val_prompts","Validation prompts",1,5000,1,"At most 10% of total.");
    const manual=el("details","",legacy);el("summary","Optional custom prompt input",manual);
    str(manual,"custom_prompts","Inline prompts","One prompt per line; use instead of a saved set or file.","textarea").rows=4;
    str(manual,"prompts_file","Server prompt file","Local TXT or JSONL path.");
    check(legacy,"append_hf_prompts","Fill remaining budget with Hugging Face prompts","Legacy sampling only; prepared sets are unchanged.");
    const fit=el("fieldset","",panel);el("legend","Fitting",fit);
    select(fit,"method","Selected key method",["ridge","ridge_norm","procrustes","procrustes_norm","all","ridge_lora"],"Fit only the selected method. All exports four methods using shared FP64 solutions when verified. Ridge LoRA fits the Ridge baseline plus residual.");
    const fg=grid(fit);
    num(fg,"batch_size","Encoding batch size",1,32,1,"Larger batches may require more VRAM.");
    num(fg,"max_length","Maximum sequence length",64,4096,1,"Encoding token cap.");
    select(fg,"save_dtype","Key precision",["fp16","bf16","fp32"],"Export tensor dtype.");
    num(fg,"seed","Seed",0,2147483647,1,"Sampling and fitting seed.");
    const lora=el("fieldset","",fit);el("legend","Ridge LoRA refinement",lora);const lg=grid(lora);
    num(lg,"lora_rank","Rank",1,512,1,"Residual projection rank.");
    num(lg,"lora_epochs","Epochs",1,50,1,"Residual training passes.");
    num(lg,"lora_lr","Learning rate",.000001,.01,.000001,"Residual fitting learning rate.");
    num(lg,"lora_batch","Token batch",16,4096,1,"Token batch size for fitting.");
    select(lg,"lora_device","Fit device",["auto","cuda","cpu"],"Residual fitting device.");
    const advanced=el("details","",panel);el("summary","Advanced layer and storage settings",advanced);
    str(advanced,"source_layers","Source layer taps","Blank/auto, last, integer or JSON integer list.");
    str(advanced,"target_layers","Target layer taps","Blank/auto or compatible override.");
    check(advanced,"concat_source_layers","Concatenate source layer taps","Only compatible single-layer targets; not Krea 2 or FLUX.3.");
    str(advanced,"cache_directory","Temporary cache directory","Server scratch path; temporary, not persistent activations.");
    str(panel,"output_name","Output key prefix","Optional safe output prefix; unique output directory is automatic.");
    const actions=el("div","",panel);actions.className="pk-actions";
    const start=el("button","Start calibration",actions),stop=el("button","Cancel calibration",actions);
    stop.className="pk-rewrite-stop";stop.hidden=true;
    const status=el("p","Ready",panel);status.setAttribute("role","status");
    const progress=el("progress","",panel);progress.max=100;progress.value=0;
    const output=el("div","",panel);
    const logDetails=el("details","",panel);el("summary","Calibration log",logDetails);
    const lines=el("pre","",logDetails);lines.style.cssText="max-height:300px;overflow-y:auto;white-space:pre-wrap";
    const ti=el("div","",toolbar),ts=el("div","",ti),tp=el("progress","",ti);tp.max=100;
    const topStop=el("button","Cancel calibration",toolbar);topStop.className="pk-rewrite-stop";
    for(const b of [stop,topStop])tip(b,"Stop the calibration subprocess and release the GPU worker. Completed published keys are retained.");
    function remember(){for(const [k,v] of Object.entries(controls)){
        if(v.type==="checkbox")session[k]=v.checked;
        else if(v.type==="number")session[k]=v.value;
        else session[k]=v.value;
    }}
    function options(input,items,value){
        input.replaceChildren();for(const item of items){const o=el("option",item.label||item,input);o.value=item.value||item;}
        if(Array.from(input.options).some(o=>o.value===value))input.value=value;
    }
    function sync(){
        const meta=sets.get(controls.prompt_set.value),prepared=meta?.kind==="prepared";
        legacy.hidden=!!prepared;
        manual.hidden=controls.prompt_set.value!=="(none)";
        counts.hidden=controls.quality.value!=="custom";
        lora.hidden=controls.method.value!=="ridge_lora";
        corpusInfo.textContent=prepared?meta.count+" prompts · "+meta.validation+" validation · fixed prepared snapshot":meta?meta.count+" prompts · legacy sampling (domain prompts may be included)":"Use built-in corpus or optional inline/file input.";
        start.disabled=busy||starting||!available||controls.source.value===controls.target.value;
    }
    function presets(preferred){
        options(presetSelect,[...Object.keys(builtins).map(k=>({value:"Built-in:"+k,label:k})),
            ...Object.keys(readPresets()).sort().map(k=>({value:"Saved:"+k,label:k+" (saved)"}))],preferred||presetSelect.value);
    }
    presets("Built-in:Quick test");
    apply.onclick=()=>{
        const [group,...rest]=presetSelect.value.split(":"),k=rest.join(":");
        const p=(group==="Built-in"?builtins:readPresets())[k];if(!p)return;
        const skipped=[];
        for(const [key,value] of Object.entries(p)){
            const input=controls[key];if(!input)continue;
            if(input.tagName==="SELECT"&&!Array.from(input.options).some(o=>o.value===String(value))){skipped.push(key);continue;}
            if(input.type==="checkbox")input.checked=!!value;else input.value=value;
        }
        remember();sync();profileStatus.textContent=skipped.length?"Applied; unavailable fields skipped: "+skipped.join(", "):"Applied.";
    };
    savePreset.onclick=()=>{
        const key=name.value.trim();if(!key||["__proto__","constructor","prototype"].includes(key)){profileStatus.textContent="Enter a valid profile name.";return;}
        const p=readPresets();if(Object.hasOwn(p,key)&&!confirm("Replace saved profile?"))return;
        remember();p[key]=Object.fromEntries(Object.entries(session).filter(([k])=>!["custom_prompts","prompts_file"].includes(k)));
        try{writePresets(p);presets("Saved:"+key);profileStatus.textContent="Profile saved.";}catch(e){profileStatus.textContent=e.message;}
    };
    remove.onclick=()=>{if(!presetSelect.value.startsWith("Saved:"))return;const p=readPresets();delete p[presetSelect.value.slice(6)];
        try{writePresets(p);presets();profileStatus.textContent="Profile deleted.";}catch(e){profileStatus.textContent=e.message;}};
    async function reload(){
        try{
            const d=await request("/calibrate/options");if(closed)return;
            options(controls.source,d.models,session.source||d.models.find(n=>/qwen.*27b/i.test(n)));
            options(controls.target,d.models,session.target||d.models.find(n=>/qwen.*4b/i.test(n)));
            options(controls.preset,d.architectures,session.preset);
            options(controls.source_clip_type,d.clip_types,session.source_clip_type);
            options(controls.target_clip_type,d.target_types,session.target_clip_type);
            sets.clear();for(const item of d.sets)sets.set(item.name,item);
            options(controls.prompt_set,[{value:"(none)",label:"Built-in / custom corpus"},...d.sets.map(x=>({value:x.name,label:x.name+" · "+x.count+(x.kind==="prepared"?" (prepared)":"")}))],session.prompt_set);
            available=d.models.length>1;remember();sync();
        }catch(e){if(!closed){status.textContent=e.message;available=false;sync();}}
    }
    refresh.onclick=reload;
    for(const input of Object.values(controls))input.addEventListener("input",()=>{remember();sync();});
    function render(s){
        current=s;busy=["queued","running","stopping","publishing"].includes(s.status);
        for(const input of [...Object.values(controls),presetSelect,name,apply,savePreset,remove,refresh])input.disabled=busy||starting;
        sync();
        toolbar.hidden=!busy;stop.hidden=!busy;
        const stopping=cancelling||["stopping","publishing"].includes(s.status);
        for(const button of [stop,topStop]){button.disabled=!busy||stopping;button.textContent=s.status==="publishing"?"Publishing…":stopping?"Stopping…":"Cancel calibration";}
        status.textContent=s.message||"Ready";ts.textContent="Calibration · "+(s.progress||0)+"% · "+(s.message||s.status);
        tp.value=progress.value=s.progress||0;
        const tail=(s.lines||[]).join("\n");
        if(lines.textContent!==tail){const atEnd=lines.scrollHeight-lines.scrollTop-lines.clientHeight<30;lines.textContent=tail;if(atEnd)lines.scrollTop=lines.scrollHeight;}
        const signature=JSON.stringify([s.id,s.log_path,s.key_path,s.key_files,s.report,s.performance]);
        if(signature===outputSignature)return;
        outputSignature=signature;output.replaceChildren();
        if(s.log_path)el("p","Log: "+s.log_path,output);
        if(s.key_path){
            el("h3","Exported keys",output);
            for(const [method,path] of Object.entries(s.key_files||{})){
                const row=el("div","",output);row.className="pk-head";el("span",method+": "+path,row);
                const copy=el("button","Copy path",row);copy.onclick=async()=>{try{await navigator.clipboard.writeText(path);copy.textContent="Copied";}catch{copy.textContent="Copy unavailable";}};
            }
            const metrics=el("details","",output);el("summary","Calibration metrics",metrics);el("pre",s.report||"",metrics);
            if(s.performance){
                const perf=el("details","",output);el("summary","Performance breakdown",perf);
                el("p","Elapsed: "+s.performance.elapsed_seconds+" seconds. Nested timings overlap.",perf);
                for(const [stage,seconds] of Object.entries(s.performance.seconds||{}))el("p",stage.replaceAll("_"," ")+": "+seconds+" s",perf);
                el("pre",JSON.stringify(s.performance.notes||{},null,2),perf);
            }
        }
    }
    async function poll(){if(closed||polling||starting||cancelling)return;polling=true;const v=epoch;
        try{const s=await request("/calibrate/status");if(!closed&&v===epoch)render(s);}
        catch(e){if(!closed&&v===epoch)status.textContent=e.message;}
        finally{polling=false;}}
    start.onclick=async()=>{
        if(busy||starting)return;remember();
        const payload={...session};
        if(payload.source===payload.target){status.textContent="Choose different source and target encoders.";return;}
        for(const [k,input] of Object.entries(controls))if(input.type==="number"){
            if(!input.value||!input.checkValidity()){status.textContent="Check "+k+".";return;}payload[k]=Number(input.value);
        }
        if(payload.prompt_set!=="(none)"){payload.custom_prompts="";payload.prompts_file="";}
        starting=true;epoch++;start.disabled=true;status.textContent="Requesting worker reservation…";
        try{const s=await request("/calibrate/start",payload);if(!closed)render(s);}
        catch(e){if(!closed)status.textContent=e.message;}
        finally{starting=false;if(!closed){for(const input of [...Object.values(controls),presetSelect,name,apply,savePreset,remove,refresh])input.disabled=busy;sync();poll();}}
    };
    async function cancel(){if(!busy||cancelling)return;cancelling=true;epoch++;render(current);
        try{const s=await request("/calibrate/cancel",{id:current.id});cancelling=false;if(!closed)render(s);}
        catch(e){cancelling=false;if(!closed){render(current);status.textContent=e.message;}}
    }
    stop.onclick=topStop.onclick=cancel;
    sync();const timer=setInterval(poll,1000);poll();
    return {refresh:reload,close(){closed=true;clearInterval(timer);}};
}
