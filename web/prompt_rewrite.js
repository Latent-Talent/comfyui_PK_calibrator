import {fieldTip,tip} from "./setting_help.js";
const session={enabled:false,model:"",clip_type:"qwen_image",device:"default",instruction:"",
    max_tokens:"512",temperature:"0.5",seed:"42",preview_count:"5",previous_count:"0",mtp:"auto",failure:"skip",retries:"2"};
export function createRewrite(parent,{el,field,request,onActive,onSaved,onMode,stop,rewriteToolbar}){
    const box=el("fieldset","",parent);
    box.style.cssText="margin:16px 0;padding:12px;border:1px solid var(--border-color,#666);border-radius:6px";
    el("legend","LLM prompt modification",box);
    const enabled={checked:session.enabled};
    const details=el("div","",box), model=field(details,"LLM model","select","");
    const reload=el("button","Refresh models",details);
    const grid=el("div","",details);grid.className="pk-grid";
    const type=field(grid,"CLIP type","select",""),device=field(grid,"Device","select","");
    const instruction=field(details,"Modification instruction","textarea",session.instruction);
    instruction.rows=4;instruction.maxLength=12000;instruction.placeholder="Add an accessory to each person's outfit. Preserve everything else.";
    instruction.style.cssText="width:100%;box-sizing:border-box;resize:vertical;font:inherit;color:inherit;background:var(--pk-input);border:1px solid var(--pk-border);border-radius:5px;padding:8px";
    const numbers={};
    for(const [k,title,min,max,step,description] of [
        ["max_tokens","Max output tokens",32,8192,1,"Maximum generated tokens per prompt, including JSON. Increase for long prompts."],
        ["temperature","Temperature",0,2,0.05,"Zero is greedy decoding; higher values increase variation."],
        ["seed","LLM seed",0,2147483647,1,"Base generation seed; offset by prompt index."],
        ["preview_count","Preview prompts",1,20,1,"Rewrite this many sample prompts without saving."],
        ["previous_count","Previous processed prompts",0,20,1,"Include recent successful rewrites as reference for diversity. Zero disables history. Restored on resume from committed results."],
        ["retries","Automatic retries",0,5,1,"Retry invalid JSON with a larger token budget (up to 8192) and a different seed before applying the failure policy."]]){
        const i=field(grid,title,"input",session[k]);i.type="number";i.min=min;i.max=max;i.step=step;
        fieldTip(i,description);numbers[k]=i;
    }
    const mtp=field(grid,"MTP","select",session.mtp,["auto","off","2","3","4","5"]);
    const failure=field(grid,"After retries fail","select",session.failure,["skip","abort","keep"]);
    for(const o of failure.options)o.textContent={skip:"Skip and continue (retry later)",abort:"Pause job",keep:"Keep original (retry later)"}[o.value];
    fieldTip(model,"Installed ComfyUI text encoder with text generation capability. Some encoders cannot generate.");
    fieldTip(type,"Select the native CLIP loader type compatible with the model.");
    fieldTip(device,"Default uses ComfyUI device management; CPU loads on CPU.");
    fieldTip(instruction,"Apply this edit independently to each prompt. Preserve other details; leave unchanged if not applicable.");
    fieldTip(mtp,"Native multi-token prediction, when supported by the model.");
    fieldTip(failure,"Skip the failed prompt and continue, pause the job, or save a flagged original as a fallback. Resume retries failed rows and never repeats successful ones.");
    const hint=el("p","",details),progress=el("progress","",details);progress.max=1;progress.value=0;
    const status=el("p","",details);status.setAttribute("role","status");
    const toolbarInfo=el("div","",rewriteToolbar);
    const toolbarStatus=el("div","",toolbarInfo);toolbarStatus.setAttribute("role","status");
    const toolbarProgress=el("progress","",toolbarInfo);toolbarProgress.max=1;toolbarProgress.value=0;
    const toolbarActions=el("div","",rewriteToolbar);toolbarActions.className="pk-rewrite-actions";
    const pause=el("button","Pause processing",toolbarActions);pause.type="button";pause.className="pk-rewrite-stop";pause.disabled=true;
    const cancel=el("button","Cancel",toolbarActions);cancel.type="button";cancel.className="pk-rewrite-stop";cancel.disabled=true;
    const localCancel=el("button","Cancel",stop.parentElement);localCancel.type="button";localCancel.className="pk-rewrite-stop";localCancel.hidden=true;localCancel.disabled=true;
    for(const button of [pause,stop])tip(button,"Pause the current rewrite and resume later. Committed prompts are retained.");
    for(const button of [cancel,localCancel])tip(button,"Permanently stop this job. Saved prompts are kept; unsaved work is abandoned.");
    const examples=el("div","",details);examples.className="pk-scroll-list";examples.style.cssText="max-height:420px;overflow-y:auto;display:grid;gap:12px";
    const jobsBox=el("div","",box);jobsBox.hidden=true;
    el("h3","Saved rewrite jobs",jobsBox);
    const jobsNote=el("p","Resume uses the original input snapshot and settings, including rolling history. Finalize accepts only the prompts already saved.",jobsBox);
    const jobsList=el("div","",jobsBox);jobsList.className="pk-scroll-list";jobsList.style.cssText="max-height:240px;overflow-y:auto;display:grid;gap:8px";
    const jobsError=el("p","",jobsBox);jobsError.setAttribute("role","status");
    let active=false,starting=false,loading=false,closed=false,polling=false,version=0,lastSaved=null,timer,externalDisabled=false,lastJobs="",lastJobsRead=0,cancelling=false,currentState={status:"idle"};
    const controls=[model,type,device,instruction,mtp,failure,reload,...Object.values(numbers)];
    function remember(){
        Object.assign(session,{enabled:enabled.checked,model:model.value||session.model,clip_type:type.value||session.clip_type,
            device:device.value||session.device,instruction:instruction.value,mtp:mtp.value,failure:failure.value,
            ...Object.fromEntries(Object.entries(numbers).map(([k,v])=>[k,v.value]))});
        details.hidden=!enabled.checked&&!active;
    }
    for(const c of controls)c.addEventListener("input",remember);
    function setMode(value){enabled.checked=value;remember();if(value&&!model.options.length)loadModels();}
    function options(select,items,value){select.replaceChildren();for(const item of items){const o=el("option",item,select);o.value=item;}if(items.includes(value))select.value=value;}
    async function loadModels(){
        if(loading)return;
        loading=true;reload.disabled=true;
        try{
            const d=await request("/rewrite/models");
            if(closed)return;
            options(model,d.models,session.model);options(type,d.clip_types,session.clip_type);options(device,d.devices,session.device);
            remember();hint.textContent=d.models.length?"Selected prompts go directly to the LLM; generation reserves the native worker between workflows.":"No local text encoders found.";
        }catch(e){hint.textContent=e.message;}
        finally{loading=false;reload.disabled=active||starting;}
    }
    reload.onclick=loadModels;
    function lock(state){
        if(active!==state){active=state;onActive(state);}
        for(const c of controls)c.disabled=active||externalDisabled;
        reload.disabled=active||loading||externalDisabled;
        jobsList.querySelectorAll("button").forEach(b=>b.disabled=active||externalDisabled);
        details.hidden=!enabled.checked&&!active;
    }
    function render(s){
        currentState=s;
        const running=["queued","running","saving"].includes(s.status);
        if(running&&!enabled.checked){enabled.checked=true;session.enabled=true;onMode?.(true);}
        lock(running);
        const stopping=cancelling||s.cancel_requested===true;
        rewriteToolbar.hidden=!running;
        for(const button of [pause,stop]){
            button.hidden=!running||s.mode!=="save";
            button.disabled=!running||stopping||s.status==="saving";
            button.textContent=s.status==="saving"?"Finalizing…":stopping?"Stopping…":"Pause processing";
        }
        for(const button of [cancel,localCancel]){
            button.hidden=!running;
            button.disabled=!running||stopping||s.status==="saving";
            button.textContent=s.mode==="save"?"Cancel job":"Cancel preview";
        }
        toolbarStatus.textContent=(s.mode==="save"?"LLM rewrite":"LLM preview")+" · "+(s.done||0)+"/"+(s.total||0)+(s.mode==="save"?" · "+(s.saved_count||0)+" saved":"")+" · "+(stopping?"Stopping…":s.message||s.status);
        toolbarProgress.max=Math.max(1,s.total||0);toolbarProgress.value=s.done||0;
        progress.max=Math.max(1,s.total||0);progress.value=s.done||0;
        status.textContent=s.status==="idle"?"Ready":s.status+" · "+(s.done||0)+"/"+(s.total||0)+" · "+(s.changed||0)+" changed · "+(s.failed||0)+" failed · "+(s.message||"");
        if(s.mode==="save")status.textContent+=" · "+(s.saved_count||0)+" saved · "+(s.pending||0)+" pending · "+(s.kept||0)+" fallback";
        if(s.selection)status.textContent+=" · Input "+s.selection.input+" → matched "+s.selection.matched+" → selected "+s.selection.selected+(s.selection.eligible_gpu===undefined?" → after CPU "+s.selection.after_cpu:" → GPU "+s.selection.eligible_gpu);
        examples.replaceChildren();
        for(const [i,pair] of (s.examples||[]).entries()){
            const row=el("div","",examples);row.style.cssText="border:1px solid var(--border-color,#666);padding:8px;border-radius:5px";
            el("strong","Prompt "+(pair.index||i+1)+" — original",row);
            const a=el("p",pair.before,row);a.style.whiteSpace="pre-wrap";a.style.overflowWrap="anywhere";
            el("strong","Modified",row);
            const b=el("p",pair.after,row);b.style.whiteSpace="pre-wrap";b.style.overflowWrap="anywhere";
        }
        if(s.mode==="save"&&!running&&s.id&&s.id+":"+s.status!==lastSaved){
            lastSaved=s.id+":"+s.status;onSaved();
            void loadJobs(true);
        }
    }
    async function loadJobs(force=false){
        if(closed||(!force&&Date.now()-lastJobsRead<3000))return;
        lastJobsRead=Date.now();
        try{
            const jobs=await request("/rewrite/jobs");
            if(closed)return;
            const resumable=jobs.filter(j=>["paused","partial","error","queued","running","saving"].includes(j.status));
            jobsBox.hidden=!resumable.length;
            const signature=JSON.stringify(resumable);
            if(!force&&signature===lastJobs)return;
            lastJobs=signature;jobsList.replaceChildren();
            for(const job of resumable){
                const row=el("div","",jobsList);row.style.cssText="padding:8px;border:1px solid var(--border-color,#666);border-radius:5px";
                el("strong",job.name,row);
                el("p",job.status+" · "+job.saved_count+"/"+job.total+" saved · "+job.done+" successful · "+job.failed+" failed · "+job.pending+" pending",row);
                if(job.message)el("p",job.message,row);
                if(job.failed_indices?.length)el("p","Failed prompt positions: "+job.failed_indices.join(", ")+(job.failed>job.failed_indices.length?" …":""),row);
                if(!["paused","partial","error"].includes(job.status))continue;
                const actions=el("div","",row);actions.className="pk-actions";
                const resume=el("button","Resume / retry failed",actions);resume.disabled=active||externalDisabled;
                tip(resume,"Continue this saved job. Only remaining or failed prompts are generated.");
                resume.onclick=async()=>{
                    if(active||starting||externalDisabled)return;
                    starting=true;version++;lock(true);jobsError.textContent="";
                    enabled.checked=true;session.enabled=true;onMode?.(true);
                    try{const s=await request("/rewrite/resume",{id:job.id});if(!closed)render(s);}
                    catch(e){if(!closed){lock(false);jobsError.textContent=e.message;}}
                    finally{starting=false;await loadJobs(true);}
                };
                const abandon=el("button","Cancel job",actions);abandon.className="pk-rewrite-stop";abandon.disabled=active||externalDisabled;
                tip(abandon,"Permanently cancel the remaining work. Saved prompts become a usable set; empty output is removed.");
                abandon.onclick=async()=>{
                    if(active||starting||externalDisabled||cancelling)return;
                    if(!confirm("Cancel "+job.name+" permanently? Saved prompts will be retained; remaining work cannot be resumed."))return;
                    cancelling=true;version++;lock(true);jobsError.textContent="";
                    try{const s=await request("/rewrite/cancel",{id:job.id,action:"cancel",confirm:true});if(!closed){render(s);onSaved();}}
                    catch(e){if(!closed)jobsError.textContent=e.message;}
                    finally{cancelling=false;if(!closed){lock(false);await loadJobs(true);poll();}}
                };
                if(job.saved_count){
                    const finalize=el("button","Finalize saved prompts",actions);finalize.disabled=active||externalDisabled;
                    tip(finalize,"Accept the current partial dataset permanently. Pending or failed edits will no longer be resumed.");
                    finalize.onclick=async()=>{
                        if(active||starting||externalDisabled)return;
                        if(!confirm("Finalize "+job.name+" with "+job.saved_count+" saved prompts? Remaining and failed edits will not be resumed."))return;
                        starting=true;version++;lock(true);jobsError.textContent="";
                        try{await request("/rewrite/finalize",{id:job.id,confirm:true});onSaved();}
                        catch(e){jobsError.textContent=e.message;}
                        finally{starting=false;lock(false);await loadJobs(true);poll();}
                    };
                }
            }
        }catch(e){if(!closed){jobsBox.hidden=false;jobsError.textContent=e.message;}}
    }
    async function poll(){
        if(closed||starting||polling||cancelling)return;
        polling=true;const epoch=version;
        try{const s=await request("/rewrite/status");if(!closed&&!starting&&epoch===version){render(s);await loadJobs();}}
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
            if(!closed){hint.textContent="Exclusive native worker reservation";render(s);if(commit)onSaved();await loadJobs(true);}
        }catch(e){if(!closed){lock(false);hint.textContent="Rewrite not started: "+e.message;}}
        finally{starting=false;}
    }
    async function cancelCurrent(action){
        if(cancelling||!["queued","running"].includes(currentState.status)||currentState.cancel_requested)return;
        if(action==="cancel"&&currentState.mode==="save"&&!confirm("Cancel this rewrite permanently? Saved prompts will be retained; remaining work cannot be resumed."))return;
        cancelling=true;version++;
        const id=currentState.id;
        render(currentState);
        try{
            const state=await request("/rewrite/cancel",{id,action,confirm:action==="cancel"});
            cancelling=false;
            if(!closed){render(state);await loadJobs(true);}
        }catch(e){
            cancelling=false;
            if(!closed){render(currentState);hint.textContent="Stop failed: "+e.message;toolbarStatus.textContent=hint.textContent;}
        }
    }
    pause.onclick=stop.onclick=()=>cancelCurrent("pause");
    cancel.onclick=localCancel.onclick=()=>cancelCurrent("cancel");
    remember();if(enabled.checked)loadModels();
    timer=setInterval(poll,1000);poll();
    return {enabled:()=>enabled.checked,setMode,run,setDisabled(value){externalDisabled=value;lock(active);},close(){closed=true;clearInterval(timer);}};
}
