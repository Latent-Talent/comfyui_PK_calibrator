// Backend-owned benchmark jobs persist independently of the modal.
const session={dataset:"",model:"",clip:"",vae:"",lora:"",lora_strength:"1",key:"",source:"",source_type:"qwen_image",
    split:"validation",limit:"5",sample_seed:"42",seed:"42",seed_count:"1",width:"768",height:"768",steps:"30",cfg:"4",
    sampler:"euler",scheduler:"simple",negative:null,run:"",page:0,eval_model:"",eval_type:"qwen_image",eval_questions:"16",auto_eval:false};
const names={native_original:"Native original",native_enhanced:"Native enhanced",shared_query:"Shared query",baseline_plato:"Current Plato Key"};
export function createAnimaBenchmark(panel,{el,field,request,imageURL,apiURL}){
    el("p","Compare native Anima, semantic rewriting and shared T5 queries under identical sampling conditions. Runs use the native ComfyUI queue; the canvas is unchanged.",panel);
    const header=el("div","",panel);header.className="pk-head";
    el("h3","Benchmark settings",header);
    const refreshButton=el("button","Refresh models and datasets",header);
    const downloadBar=el("div","",panel);downloadBar.className="pk-head";
    const download=el("button","Download missing official Anima models",downloadBar);
    const cancelDownload=el("button","Cancel download",downloadBar);cancelDownload.hidden=true;
    const downloadProgress=el("progress","",panel);downloadProgress.hidden=true;downloadProgress.max=1;
    const downloadStatus=el("p","",panel);downloadStatus.setAttribute("role","status");
    const license=el("a","Official Anima model license (non-commercial)",panel);
    license.href="https://huggingface.co/circlestone-labs/Anima/blob/main/LICENSE.md";license.target="_blank";license.rel="noopener noreferrer";
    const form=el("div","",panel);form.className="pk-grid";
    const inputs={};
    for(const [k,label] of [["dataset","Prepared semantic dataset"],["model","Anima diffusion model"],["clip","Native Qwen 0.6B CLIP"],["vae","VAE"],["lora","Optional model LoRA"],["source","Optional Plato source CLIP"],["key","Optional Anima Plato Key"],["source_type","Source CLIP type"],["sampler","Sampler"],["scheduler","Scheduler"],["split","Dataset split"]]){
        inputs[k]=field(form,label,"select",session[k],k==="split"?["validation","train"]:[]);
    }
    const numeric={limit:[1,100,1],sample_seed:[0,2147483647,1],seed:[0,9007199254740991,1],seed_count:[1,5,1],
        width:[256,2048,16],height:[256,2048,16],steps:[1,150,1],cfg:[0,20,.1],lora_strength:[-2,2,.05]};
    for(const [k,label] of [["limit","Prompt pairs"],["sample_seed","Pair selection seed"],["seed","First image seed"],["seed_count","Seeds per pair"],["width","Width"],["height","Height"],["steps","Steps"],["cfg","CFG"],["lora_strength","LoRA strength"]]){
        const i=inputs[k]=field(form,label,"input",session[k]);i.type="number";[i.min,i.max,i.step]=numeric[k];
    }
    inputs.negative=field(panel,"Negative prompt (shared)", "textarea",session.negative??"");inputs.negative.rows=3;
    for(const [k,i] of Object.entries(inputs))i.addEventListener("input",()=>{session[k]=i.value;});
    const actions=el("div","",panel);actions.className="pk-actions";
    const start=el("button","Run benchmark",actions);start.disabled=true;
    const stop=el("button","Stop after current comparison",actions);stop.disabled=true;
    const progress=el("progress","",panel);progress.max=1;progress.value=0;
    const status=el("p","Select models and a prepared semantic dataset.",panel);status.setAttribute("role","status");
    const error=el("p","",panel);error.setAttribute("role","alert");
    const evalBox=el("fieldset","",panel);el("legend","Automatic vision evaluation",evalBox);
    el("p","Local vision LLM · same original-prompt checklist for every variant · no manual ranking required.",evalBox);
    const evalGrid=el("div","",evalBox);evalGrid.className="pk-grid";
    const evalModel=field(evalGrid,"Vision evaluator","select",session.eval_model,[]);
    const evalType=field(evalGrid,"Evaluator CLIP type","select",session.eval_type,[]);
    const evalQuestions=field(evalGrid,"Max visual requirements","input",session.eval_questions);
    evalQuestions.type="number";evalQuestions.min=4;evalQuestions.max=32;evalQuestions.step=1;evalQuestions.required=true;
    const autoLabel=el("label","",evalBox);const autoEval=el("input","",autoLabel);autoEval.type="checkbox";autoEval.checked=session.auto_eval;
    el("span","Automatically evaluate after generation",autoLabel);
    const evalActions=el("div","",evalBox);evalActions.className="pk-actions";
    const evaluate=el("button","Auto-evaluate selected run",evalActions);
    const evalStop=el("button","Stop evaluation",evalActions);
    const evalStatus=el("p","Select a full vision-capable Qwen model.",evalBox);evalStatus.setAttribute("role","status");
    const evalProgress=el("progress","",evalBox);evalProgress.max=1;evalProgress.value=0;
    for(const [key,input] of [["eval_model",evalModel],["eval_type",evalType],["eval_questions",evalQuestions]])input.onchange=()=>session[key]=input.value;
    autoEval.onchange=()=>session.auto_eval=autoEval.checked;
    const resultHead=el("div","",panel);resultHead.className="pk-head";
    el("h3","Saved benchmark results",resultHead);
    const runSelect=field(panel,"Benchmark run","select","");
    const controls=el("div","",panel);controls.className="pk-head";
    const previous=el("button","Previous",controls),position=el("span","",controls),next=el("button","Next",controls);
    previous.disabled=next.disabled=true;
    const summary=el("p","",panel);summary.className="pk-word-hint";
    const autoSummary=el("div","",panel);
    const exports=el("div","",panel);exports.className="pk-head";
    const results=el("div","",panel);
    let closed=false,opened=false,loading=false,polling=false,busy=false,ready=false,activeId=null,view=null,timer=null,lastRender="",downloadBusy=false,downloadPolling=false,official={},lastDownloadStatus="",evalJob=null,evalBusy=false,evalPolling=false,evalReport=null,evalReportRun=null,evalRequest=0;
    function fill(select,values,current,optional=false,prefer=null){
        select.replaceChildren();
        if(optional){const o=el("option","None",select);o.value="";}
        else if(!values.length){const o=el("option","No available options",select);o.value="";}
        for(const value of values){const o=el("option",value,select);o.value=value;}
        if(values.includes(current))select.value=current;
        else if(prefer&&values.includes(prefer))select.value=prefer;
        else if(optional)select.value="";
        return select.value;
    }
    function lock(){
        const running=!!activeId;
        for(const i of Object.values(inputs))i.disabled=busy||running;
        const evaluating=evalBusy||["queued","running","stopping"].includes(evalJob?.status);
        start.disabled=busy||running||downloadBusy||evaluating||!ready;
        evaluate.disabled=busy||running||downloadBusy||evaluating||!evalModel.value||!evalQuestions.checkValidity()||!view?.results?.some(r=>r.status==="complete");
        evalStop.disabled=!["queued","running"].includes(evalJob?.status);
        for(const i of [evalModel,evalType,evalQuestions,autoEval])i.disabled=running||evaluating||busy;stop.disabled=busy||!running;
        download.disabled=busy||running||downloadBusy||Object.keys(official).length===3;
        download.disabled=download.disabled||evaluating;
        cancelDownload.hidden=!downloadBusy;
        refreshButton.disabled=busy||loading;
    }
    async function refresh(){
        if(closed||loading)return;
        opened=true;loading=true;lock();
        try{
            const opts=await request("/anima-benchmark/options");if(closed)return;
            official=opts.official||{};
            if(!downloadBusy)downloadStatus.textContent=Object.keys(official).length+"/3 official files installed (existing files reused by name).";
            for(const [key,list,optional,prefer] of [
                ["dataset",opts.datasets.map(x=>x.name),false],["model",opts.models,false,official.model||opts.models.find(x=>/anima/i.test(x))],
                ["clip",opts.clips,false,official.clip||opts.clips.find(x=>/qwen.*0[._]?6b/i.test(x))],
                ["vae",opts.vaes,false,official.vae||opts.vaes.find(x=>/qwen_image_vae/i.test(x))],
                ["lora",opts.loras,true],["source",opts.clips,true],["key",opts.keys,true],
                ["source_type",opts.clip_types,false,"qwen_image"],["sampler",opts.samplers,false,"euler"],["scheduler",opts.schedulers,false,"simple"]]){
                session[key]=fill(inputs[key],list,session[key],optional,prefer);
            }
            session.eval_model=fill(evalModel,opts.clips,session.eval_model,true);
            session.eval_type=fill(evalType,opts.clip_types,session.eval_type,false,"qwen_image");
            if(session.negative===null){session.negative=opts.negative;inputs.negative.value=opts.negative;}
            ready=!!(opts.datasets.length&&opts.models.length&&opts.clips.length&&opts.vaes.length);
            if(!ready)status.textContent="Prepare a semantic-pair dataset and install the native Anima model, CLIP and VAE first.";
            await loadRuns();
        }catch(e){if(!closed)error.textContent=e.message;}
        finally{loading=false;lock();}
        await poll();
    }
    async function loadRuns(){
        const d=await request("/anima-benchmark/runs");if(closed)return;
        activeId=d.active;
        const old=session.run||runSelect.value;
        runSelect.replaceChildren();
        if(!d.runs.length){const o=el("option","No saved runs",runSelect);o.value="";}
        for(const r of d.runs){const o=el("option",r.dataset+" · "+r.created+" · "+r.status+" ("+r.done+"/"+r.total+")",runSelect);o.value=r.id;}
        if(d.runs.some(r=>r.id===old))runSelect.value=old;
        else if(activeId)runSelect.value=activeId;
        session.run=runSelect.value;lock();
        if(session.run&&view?.id!==session.run)await loadView(session.run);
    }
    async function loadView(id){
        const s=await request("/anima-benchmark/load",{id});
        if(closed||runSelect.value!==id)return;
        if(view?.id!==s.id)session.page=0;
        view=s;render();lock();void loadEvaluation(id);
    }
    function render(){
        if(!view)return;
        const rows=view.results||[];
        session.page=Math.max(0,Math.min(session.page,rows.length-1));
        const row=rows[session.page];
        previous.disabled=!row||session.page===0;next.disabled=!row||session.page>=rows.length-1;
        position.textContent=row?"Comparison "+(session.page+1)+" / "+rows.length:"No completed comparisons";
        const totals={};
        for(const r of rows)for(const [variant,s] of Object.entries(r.scores||{})){
            const t=totals[variant]??={a:0,an:0,q:0,qn:0};
            if(s.adherence){t.a+=s.adherence;t.an++;}if(s.quality){t.q+=s.quality;t.qn++;}
        }
        summary.textContent=Object.entries(totals).map(([k,t])=>names[k]+": adherence "+(t.an?(t.a/t.an).toFixed(2)+" ("+t.an+")":"—")+", quality "+(t.qn?(t.q/t.qn).toFixed(2)+" ("+t.qn+")":"—")).join(" · ");
        // Polls must not reset scroll or rating selectors for unchanged rows.
        const report=evalReportRun===view.id?evalReport:null;
        autoSummary.replaceChildren();exports.replaceChildren();
        if(report?.summary?.matched){
            el("h4","Automatic evaluation · "+report.summary.matched+" matched comparisons",autoSummary);
            const table=el("table","",autoSummary);table.className="pk-anima-eval-table";
            const head=el("tr","",table);
            for(const label of ["Variant","Adherence","Coverage","Quality","Win share"])el("th",label,head);
            for(const [v,m] of Object.entries(report.summary.variants)){
                const tr=el("tr","",table);
                for(const value of [names[v]||v,m.adherence.toFixed(1)+"%",m.coverage.toFixed(1)+"%",m.quality.toFixed(2)+"/5",m.win_rate.toFixed(1)+"%"])el("td",value,tr);
            }
            el("small","Unknown answers earn no adherence credit; coverage reports certainty. Tied wins split credit. Quality is a VLM estimate.",autoSummary);
            const categories=el("details","",autoSummary);el("summary","Adherence by requirement category",categories);
            const ct=el("table","",categories);ct.className="pk-anima-eval-table";
            const ch=el("tr","",ct);
            const variants=Object.entries(report.summary.variants);
            for(const label of ["Category",...variants.map(([v])=>names[v]||v)])el("th",label,ch);
            const cats=[...new Set(variants.flatMap(([,m])=>Object.keys(m.categories||{})))].sort();
            for(const cat of cats){
                const tr=el("tr","",ct);el("td",cat,tr);
                for(const [,m] of variants){
                    const c=m.categories?.[cat],n=c?c.yes+c.no+c.unknown:0;
                    el("td",n?(100*c.yes/n).toFixed(1)+"% ("+c.yes+"/"+n+")":"—",tr);
                }
            }
        }
        if(report?.config){
            el("small","Evaluator: "+report.config.model,exports);
            for(const fmt of ["json","csv"]){const a=el("a","Export "+fmt.toUpperCase(),exports);a.href=apiURL("/anima-benchmark/evaluation/export/"+view.id+"/"+fmt);a.download="anima-"+view.id+"."+fmt;}
        }
        const entries=report?.entries||{};
        const key=JSON.stringify([view.id,session.page,row,row?Object.keys(row.images).map(v=>entries[row.index+":"+v]):null]);
        if(key===lastRender)return;
        lastRender=key;results.replaceChildren();
        if(!row)return;
        el("p","Seed "+row.seed+" · "+row.status,results);
        const prompts=el("details","",results);el("summary","Original / enhanced prompts",prompts);prompts.open=true;
        el("strong","Original",prompts);el("p",row.original,prompts).className="pk-review-text";
        el("strong","Enhanced",prompts);el("p",row.enhanced,prompts).className="pk-review-text";
        const gallery=el("div","",results);gallery.className="pk-anima-gallery";
        for(const [variant,label] of Object.entries(names)){
            if(variant==="baseline_plato"&&!view.config.key)continue;
            const card=el("article","",gallery);card.className="pk-anima-result";
            el("h4",label,card);
            const ref=row.images[variant];
            if(!ref){el("p","No image saved.",card);continue;}
            const link=el("a","",card);link.href=imageURL(ref);link.target="_blank";link.rel="noopener noreferrer";
            const img=el("img","",link);img.src=link.href;img.alt=label+" comparison image";img.loading="lazy";
            const auto=entries[row.index+":"+variant];
            if(auto?.status==="complete"){
                const m=auto.metrics;
                el("strong","Adherence "+m.adherence.toFixed(1)+"% · Quality "+m.quality+"/5",card);
                el("small",m.yes+" yes · "+m.no+" no · "+m.unknown+" unknown",card);
                const details=el("details","",card);el("summary","Visual requirement results",details);
                for(const [i,req] of auto.requirements.entries()){
                    const answer=auto.judgment.answers[i];
                    el("p",answer.answer.toUpperCase()+" · "+req.question+" — "+answer.evidence,details);
                }
                el("small","Quality: "+auto.judgment.quality_reason,details);
            }else if(auto?.status==="error")el("p","Evaluation failed: "+auto.error,card);
            const manual=el("details","",card);el("summary","Optional manual rating",manual);
            const rating=row.scores?.[variant]||{};
            const a=field(manual,"Prompt adherence","select",String(rating.adherence||0),["0","1","2","3","4","5"]);
            const q=field(manual,"Image quality","select",String(rating.quality||0),["0","1","2","3","4","5"]);
            a.options[0].textContent=q.options[0].textContent="Unrated";
            const save=el("button","Save scores",manual);
            save.onclick=async()=>{
                const id=view.id;save.disabled=true;
                try{
                    const s=await request("/anima-benchmark/score",{id,index:row.index,variant,adherence:Number(a.value),quality:Number(q.value)});
                    if(!closed&&view?.id===id){view=s;render();}
                }catch(e){if(!closed)error.textContent=e.message;}
                finally{save.disabled=false;}
            };
        }
    }
    previous.onclick=()=>{session.page--;render();};
    next.onclick=()=>{session.page++;render();};
    runSelect.onchange=async()=>{session.run=runSelect.value;try{if(session.run)await loadView(session.run);}catch(e){error.textContent=e.message;}};
    async function poll(){
        if(closed||!opened||polling||busy)return;
        polling=true;
        try{
            const s=await request("/anima-benchmark/status");if(closed)return;
            const was=activeId;
            activeId=["queued","running","stopping"].includes(s.status)?s.id:null;
            if(s.id){
                status.textContent=s.status+" · "+s.done+"/"+s.total+" · "+s.message;
                progress.max=Math.max(1,s.total);progress.value=s.done;
                if(view?.id===s.id){view=s;render();}
                if(was!==activeId||(!view&&s.id))await loadRuns();
            }
            lock();
        }catch(e){if(!closed)error.textContent=e.message;}
        finally{polling=false;}
    }
    function evaluatorConfig(){return {model:evalModel.value,clip_type:evalType.value,device:"default",max_questions:Number(evalQuestions.value),max_tokens:2048};}
    start.onclick=async()=>{
        if(busy||activeId||downloadBusy||evalBusy||["queued","running","stopping"].includes(evalJob?.status)||!ready)return;
        if(!Object.keys(numeric).every(k=>inputs[k].value!==""&&inputs[k].checkValidity())){error.textContent="Check numeric settings.";return;}
        const data=Object.fromEntries(Object.entries(inputs).map(([k,i])=>[k,k in numeric?Number(i.value):i.value]));
        if(autoEval.checked&&(!evalModel.value||!evalQuestions.checkValidity())){error.textContent="Select a vision evaluator and valid checklist size.";return;}
        data.auto_evaluate=autoEval.checked;data.evaluation=evaluatorConfig();
        if(!confirm("Run up to "+(data.limit*data.seed_count*(data.key?4:3))+" images through ComfyUI's backend queue?"))return;
        busy=true;error.textContent="";lock();
        try{
            const s=await request("/anima-benchmark/start",data);if(closed)return;
            activeId=s.id;view=s;session.run=s.id;session.page=0;
            await loadRuns();runSelect.value=s.id;session.run=s.id;view=s;render();
        }catch(e){if(!closed)error.textContent=e.message;}
        finally{busy=false;lock();void poll();}
    };
    stop.onclick=async()=>{
        if(!activeId||busy)return;
        busy=true;lock();
        try{await request("/anima-benchmark/stop",{id:activeId});}
        catch(e){if(!closed)error.textContent=e.message;}
        finally{busy=false;lock();void poll();}
    };
    async function pollDownload(){
        if(closed||!opened||downloadPolling)return;
        downloadPolling=true;
        try{
            const s=await request("/anima-benchmark/download/status");if(closed)return;
            downloadBusy=s.status==="running";
            downloadProgress.hidden=!downloadBusy;
            downloadProgress.max=Math.max(1,s.total_bytes||1);downloadProgress.value=s.received||0;
            if(s.status!=="idle")downloadStatus.textContent=downloadBusy?(s.file||s.message)+" · "+((s.received||0)/1e6).toFixed(0)+" / "+((s.total_bytes||0)/1e6).toFixed(0)+" MB":s.message;
            if(s.status==="complete"&&lastDownloadStatus!=="complete"){
                for(const [role,value] of Object.entries(s.installed||{}))session[role]=value;
                await refresh();
            }
            lastDownloadStatus=s.status;
        }catch(e){if(!closed)downloadStatus.textContent=e.message;}
        finally{downloadPolling=false;lock();}
    }
    download.onclick=async()=>{
        if(downloadBusy||activeId||busy)return;
        if(!confirm("Download missing official Anima base model, Qwen encoder and VAE from Hugging Face (up to 5.6 GB)? By continuing, you accept the official non-commercial model license."))return;
        downloadBusy=true;lock();
        try{await request("/anima-benchmark/download",{confirm:true});}
        catch(e){downloadBusy=false;downloadStatus.textContent=e.message;}
        finally{lock();void pollDownload();}
    };
    cancelDownload.onclick=async()=>{try{await request("/anima-benchmark/download/cancel",{});}catch(e){downloadStatus.textContent=e.message;}};
    async function loadEvaluation(id){
        const revision=++evalRequest;
        try{
            const report=await request("/anima-benchmark/evaluation/report",{id});
            if(!closed&&revision===evalRequest&&view?.id===id){evalReport=report;evalReportRun=id;render();}
        }catch(e){if(!closed&&revision===evalRequest)evalStatus.textContent=e.message;}
    }
    async function pollEvaluation(){
        if(closed||!opened||evalPolling)return;
        evalPolling=true;
        try{
            const s=await request("/anima-benchmark/evaluation/status");if(closed)return;
            const before=evalJob;evalJob=s;
            if(s.id){
                evalStatus.textContent=s.status+" · "+s.done+"/"+s.total+" images · "+s.message+(s.failed?" · "+s.failed+" failed":"");
                evalProgress.max=Math.max(1,s.total);evalProgress.value=s.done;
                if(view?.id===s.run_id&&(before?.id!==s.id||before?.done!==s.done||before?.status!==s.status))await loadEvaluation(s.run_id);
            }
        }catch(e){if(!closed)evalStatus.textContent=e.message;}
        finally{evalPolling=false;lock();}
    }
    evaluate.onclick=async()=>{
        if(!view||!evalModel.value||!evalQuestions.checkValidity())return;
        evalBusy=true;lock();
        try{evalJob=await request("/anima-benchmark/evaluation/start",{id:view.id,config:evaluatorConfig()});}
        catch(e){evalStatus.textContent=e.message;}
        finally{evalBusy=false;lock();void pollEvaluation();}
    };
    evalStop.onclick=async()=>{
        try{evalJob=await request("/anima-benchmark/evaluation/stop",{id:evalJob.id});}
        catch(e){evalStatus.textContent=e.message;}
        finally{lock();void pollEvaluation();}
    };
    evalModel.addEventListener("change",lock);
    evalQuestions.addEventListener("input",lock);
    refreshButton.onclick=()=>{void refresh();void pollDownload();void pollEvaluation();};
    timer=setInterval(()=>{void poll();void pollDownload();void pollEvaluation();},1500);
    return {refresh,close(){closed=true;clearInterval(timer);}};
}
