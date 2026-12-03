import {fieldTip,tip} from "./setting_help.js";
const session={enabled:false,model:"",clip_type:"qwen_image",device:"default",instruction:"",
    max_tokens:"512",temperature:"0.5",seed:"42",preview_count:"5",previous_count:"0",mtp:"auto",failure:"abort"};
export function createRewrite(parent,{el,field,request,onActive,onSaved,onMode}){
    const box=el("fieldset","",parent);
    box.style.cssText="margin:16px 0;padding:12px;border:1px solid var(--border-color,#666);border-radius:6px";
    el("legend","LLM prompt modification",box);
    const label=el("label","",box);label.style.cssText="flex-direction:row;align-items:center";
    const enabled=el("input","",label);enabled.type="checkbox";enabled.checked=session.enabled;
    el("span","Modify prompts using a local LLM",label);
    fieldTip(enabled,"Apply an instruction to each prompt after CPU processing; originals remain unchanged.");
    const details=el("div","",box), model=field(details,"LLM model","select","");
    const reload=el("button","Refresh models",details);
    const grid=el("div","",details);grid.className="pk-grid";
    const type=field(grid,"CLIP type","select",""),device=field(grid,"Device","select","");
    const instruction=field(details,"Modification instruction","textarea",session.instruction);
    instruction.rows=4;instruction.maxLength=12000;instruction.placeholder="Add an accessory to each person's outfit. Preserve everything else.";
    instruction.style.cssText="width:100%;box-sizing:border-box;resize:vertical;font:inherit;color:inherit;background:var(--comfy-input-bg,#343434);border:1px solid var(--border-color,#666);border-radius:5px;padding:8px";
    const numbers={};
    for(const [k,title,min,max,step,description] of [
        ["max_tokens","Max output tokens",32,8192,1,"Maximum generated tokens per prompt, including JSON. Increase for long prompts."],
        ["temperature","Temperature",0,2,0.05,"Zero is greedy decoding; higher values increase variation."],
        ["seed","LLM seed",0,2147483647,1,"Base generation seed; offset by prompt index."],
        ["preview_count","Preview prompts",1,20,1,"Rewrite this many sample prompts without saving."],
        ["previous_count","Previous processed prompts",0,20,1,"Include up to this many recent successful rewrites as reference for diversity. Zero disables history. A 12,000-character budget limits history; it is reset for each job."]]){
        const i=field(grid,title,"input",session[k]);i.type="number";i.min=min;i.max=max;i.step=step;
        fieldTip(i,description);numbers[k]=i;
    }
    const mtp=field(grid,"MTP","select",session.mtp,["auto","off","2","3","4","5"]);
    const failure=field(grid,"Invalid output","select",session.failure,["abort","keep"]);
    fieldTip(model,"Installed ComfyUI text encoder with text generation capability. Some encoders cannot generate.");
    fieldTip(type,"Select the native CLIP loader type compatible with the model.");
    fieldTip(device,"Default uses ComfyUI device management; CPU loads on CPU.");
    fieldTip(instruction,"Apply this edit independently to each prompt. Preserve other details; leave unchanged if not applicable.");
    fieldTip(mtp,"Native multi-token prediction, when supported by the model.");
    fieldTip(failure,"Abort without saving on invalid JSON, or keep the original prompt and count the failure.");
    const hint=el("p","",details),progress=el("progress","",details);progress.max=1;progress.value=0;
    const status=el("p","",details);status.setAttribute("role","status");
    const cancel=el("button","Cancel LLM processing",details);cancel.disabled=true;
    tip(cancel,"Cancel the Dataset Manager worker reservation without interrupting an unrelated workflow or saving a partial set.");
    const examples=el("div","",details);examples.className="pk-scroll-list";examples.style.cssText="max-height:420px;overflow-y:auto;display:grid;gap:12px";
    let active=false,starting=false,loading=false,closed=false,polling=false,version=0,lastSaved=null,timer,externalDisabled=false;
    const controls=[enabled,model,type,device,instruction,mtp,failure,reload,...Object.values(numbers)];
    function remember(){
        Object.assign(session,{enabled:enabled.checked,model:model.value||session.model,clip_type:type.value||session.clip_type,
            device:device.value||session.device,instruction:instruction.value,mtp:mtp.value,failure:failure.value,
            ...Object.fromEntries(Object.entries(numbers).map(([k,v])=>[k,v.value]))});
        details.hidden=!enabled.checked&&!active;
    }
    for(const c of controls)c.addEventListener("input",remember);
    enabled.onchange=()=>{remember();onMode?.(enabled.checked);if(enabled.checked&&!model.options.length)loadModels();};
    function options(select,items,value){select.replaceChildren();for(const item of items){const o=el("option",item,select);o.value=item;}if(items.includes(value))select.value=value;}
    async function loadModels(){
        if(loading)return;
        loading=true;reload.disabled=true;
        try{
            const d=await request("/rewrite/models");
            if(closed)return;
            options(model,d.models,session.model);options(type,d.clip_types,session.clip_type);options(device,d.devices,session.device);
            remember();hint.textContent=d.models.length?"CPU processing first; generation reserves the native worker between workflows.":"No local text encoders found.";
        }catch(e){hint.textContent=e.message;}
        finally{loading=false;reload.disabled=active||starting;}
    }
    reload.onclick=loadModels;
    function lock(state){
        if(active!==state){active=state;onActive(state);}
        for(const c of controls)c.disabled=active||externalDisabled;
        reload.disabled=active||loading||externalDisabled;
        details.hidden=!enabled.checked&&!active;
    }
    function render(s){
        const running=["queued","running","saving"].includes(s.status);
        if(running&&!enabled.checked){enabled.checked=true;session.enabled=true;onMode?.(true);}
        lock(running);
        cancel.disabled=!running||s.status==="saving";
        progress.max=Math.max(1,s.total||0);progress.value=s.done||0;
        status.textContent=s.status==="idle"?"Ready":s.status+" · "+(s.done||0)+"/"+(s.total||0)+" · "+(s.changed||0)+" changed · "+(s.failed||0)+" invalid · "+(s.message||"");
        if(s.selection)status.textContent+=" · Input "+s.selection.input+" → matched "+s.selection.matched+" → selected "+s.selection.selected+" → after CPU "+s.selection.after_cpu;
        examples.replaceChildren();
        for(const [i,pair] of (s.examples||[]).entries()){
            const row=el("div","",examples);row.style.cssText="border:1px solid var(--border-color,#666);padding:8px;border-radius:5px";
            el("strong","Prompt "+(i+1)+" — original",row);
            const a=el("p",pair.before,row);a.style.whiteSpace="pre-wrap";a.style.overflowWrap="anywhere";
            el("strong","Modified",row);
            const b=el("p",pair.after,row);b.style.whiteSpace="pre-wrap";b.style.overflowWrap="anywhere";
        }
        if(s.saved&&s.id!==lastSaved){lastSaved=s.id;onSaved();}
    }
    async function poll(){
        if(closed||starting||polling)return;
        polling=true;const epoch=version;
        try{const s=await request("/rewrite/status");if(!closed&&!starting&&epoch===version)render(s);}
        catch(e){if(!closed&&!starting&&epoch===version)hint.textContent="Status unavailable: "+e.message;}
        finally{polling=false;}
    }
    async function run(data,commit){
        if(active||starting)return;
        remember();
        if(!model.value||!type.value||!instruction.value.trim()){hint.textContent="Select a model and CLIP type, and enter a modification instruction.";return;}
        if(!Object.values(numbers).every(i=>i.value!==""&&i.checkValidity())){hint.textContent="Check numeric generation settings.";return;}
        starting=true;version++;lock(true);hint.textContent="Requesting native worker reservation…";
        try{
            const llm={model:model.value,clip_type:type.value,device:device.value,instruction:instruction.value,mtp:mtp.value,
                failure:failure.value,...Object.fromEntries(Object.entries(numbers).map(([k,v])=>[k,Number(v.value)]))};
            const s=await request("/rewrite/start",{...data,llm,mode:commit?"save":"preview"});
            if(!closed){hint.textContent="Exclusive native worker reservation";render(s);}
        }catch(e){if(!closed){lock(false);hint.textContent="Rewrite not started: "+e.message;}}
        finally{starting=false;}
    }
    cancel.onclick=async()=>{try{render(await request("/rewrite/cancel",{}));}catch(e){hint.textContent=e.message;}};
    remember();if(enabled.checked)loadModels();
    timer=setInterval(poll,1000);poll();
    return {enabled:()=>enabled.checked,run,setDisabled(value){externalDisabled=value;lock(active);},close(){closed=true;clearInterval(timer);}};
}
