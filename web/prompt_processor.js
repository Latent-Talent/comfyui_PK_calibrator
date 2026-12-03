import { help, fieldTip } from "./setting_help.js";
import { createRewrite } from "./prompt_rewrite.js?v=anima2";
import { createScope } from "./prompt_scope.js";
// Independent, CPU-only processing panel.
const session = {
    mode:"cpu", sets: [], output_name: "", preset: "Diverse", import_text: "", import_format: "txt",
    options: {normalize:true,cleanup:true,exact:true,near:true,balance:true,popularity:false,
              min_words:1,max_words:0,target:0,threshold:0.85,seed:42},
};

export function createProcessPanel(panel, {el, field, request, onLibraryChanged, rewriteToolbar}) {
    const mode=field(panel,"Processing mode","select",session.mode,["cpu","gpu"]);
    for(const o of mode.options)o.textContent=o.value==="cpu"?"CPU — clean and organize":"GPU — LLM modification";
    fieldTip(mode,"Choose an independent operation. GPU mode does not run CPU cleanup or deduplication.");
    el("p", "Both modes create new sets without changing the originals.", panel);
    const header = el("div", "", panel); header.className = "pk-head";
    el("h3", "Input sets", header);
    const reload = el("button", "Refresh", header);
    const sets = el("div", "", panel);
    sets.className="pk-scroll-list";sets.style.cssText = "max-height:160px;overflow-y:auto;display:grid;gap:5px";
    const file = field(panel, "Optional TXT / JSONL import", "input", "");
    file.type = "file"; file.accept = ".txt,.jsonl";
    const imported = el("p", session.import_text ? "Import retained in session." : "No imported file.", panel);
    const clearImport = el("button", "Clear import", panel);
    const scopeHost = el("div","",panel);
    const cpuPanel=el("div","",panel);
    el("h3","CPU processing",cpuPanel);
    const preset = field(cpuPanel, "Processing preset", "select", session.preset, ["Clean","Diverse","Popular + diverse","Custom"]);
    const controls = el("div", "", cpuPanel); controls.className = "pk-grid";
    const labels = {normalize:"Normalize whitespace",cleanup:"Remove model invocation tags",
                    exact:"Exact deduplication",near:"Lexical near deduplication",
                    balance:"Balance word lengths",popularity:"Prefer popular representatives"};
    const toggles = {};
    for (const [key, label] of Object.entries(labels)) {
        const wrap = el("label", "", controls);
        wrap.style.cssText = "flex-direction:row;align-items:center";
        const input = el("input", "", wrap); input.type="checkbox";
        input.checked = session.options[key]; el("span", label, wrap);
        fieldTip(input, help[label]);
        toggles[key] = input;
    }
    const numbers = {};
    for (const [key,label,min,max,step] of [
        ["min_words","Minimum words",0,50000,1],["max_words","Maximum words (0 = unlimited)",0,50000,1],
        ["target","Output count (0 = all)",0,50000,1],["threshold","Near-duplicate similarity",0.5,1,0.01],
        ["seed","Seed",0,2147483647,1]]) {
        const input = field(controls,label,"input",String(session.options[key]));
        input.type="number";input.min=min;input.max=max;input.step=step;numbers[key]=input;
    }
    const rewriteHost = el("div","",panel);
    const output = field(panel, "New set name", "input", session.output_name);
    output.maxLength = 80;
    const actions = el("div", "", panel); actions.className="pk-actions";
    const analyze = el("button","Analyze / preview",actions);
    const save = el("button","Process and save",actions);
    const stop = el("button","Pause processing",actions);stop.className="pk-rewrite-stop";stop.type="button";stop.hidden=true;stop.disabled=true;
    const status = el("p","",panel); status.setAttribute("role","status");
    const report = el("pre","",panel);
    report.style.cssText="white-space:pre-wrap;overflow-wrap:anywhere;max-height:320px;overflow:auto";
    let presets = {}, busy = false, llmBusy = false;
    function inputs(){return {sets:[...session.sets],import_text:session.import_text,import_format:session.import_format};}
    function payload(){return {...inputs(),...scope.settings(),output_name:session.output_name.trim(),options:{...session.options},processing_mode:mode.value};}
    const scope=createScope(scopeHost,{el,field,request,getInputs:inputs,getOptions:()=>{remember();return {...session.options};},isLLM:()=>mode.value==="gpu"});
    function updateMode(enabled){
        mode.value=enabled?"gpu":"cpu";session.mode=mode.value;
        cpuPanel.hidden=enabled;rewriteHost.hidden=!enabled;report.hidden=enabled;
        analyze.textContent=enabled?"Preview rewritten prompts":"Analyze / preview";
        save.textContent=enabled?"Rewrite and save":"Process and save";
        save.classList.remove("pk-secondary");
        analyze.title=enabled?"Rewrite the preview sample using the native LLM; no dataset saved.":help["Analyze / preview"];
        save.title=enabled?"Rewrite the selected prompts using the native LLM and save a new set.":help["Process and save"];
        scope.schedule();
    }
    const rewrite=createRewrite(rewriteHost,{el,field,request,stop,rewriteToolbar,onMode:enabled=>updateMode(enabled),onActive(active){
        llmBusy=active;analyze.disabled=save.disabled=busy||llmBusy;
        scope.setLocked(busy||llmBusy);
        for(const c of [mode,preset,output,file,clearImport,reload,...Object.values(toggles),...Object.values(numbers),...sets.querySelectorAll("input")])c.disabled=llmBusy;
    },onSaved:()=>{if(onLibraryChanged)onLibraryChanged();else refresh();}});
    rewrite.setMode(mode.value==="gpu");updateMode(mode.value==="gpu");
    mode.onchange=()=>{rewrite.setMode(mode.value==="gpu");updateMode(mode.value==="gpu");};

    function remember() {
        for (const [k,input] of Object.entries(toggles)) session.options[k]=input.checked;
        for (const [k,input] of Object.entries(numbers)) session.options[k]=Number(input.value);
        session.output_name=output.value;
        session.preset=preset.value;
    }
    for (const input of [...Object.values(toggles),...Object.values(numbers)]) {
        input.addEventListener("change",()=>{preset.value="Custom";remember();scope.schedule();});
    }
    output.addEventListener("input",remember);
    preset.onchange=async()=>{
        if (!Object.keys(presets).length) {
            try { presets=await request("/process/presets"); }
            catch(error){status.textContent=error.message;return;}
        }
        for(const [k,v] of Object.entries(presets[preset.value]||{}))
            if(toggles[k])toggles[k].checked=v;
        remember();scope.schedule();
    };
    function updateSets(items){
        sets.replaceChildren();
        if(!items.length)el("p","No saved sets yet.",sets);
        items=items.filter(x=>!x.incomplete);
        const valid=new Set(items.map(x=>x.name));
        const prior=session.sets.join("\u0000");
        session.sets=session.sets.filter(x=>valid.has(x));
        if(prior!==session.sets.join("\u0000"))scope.schedule(true);
        for(const item of items){
            const wrap=el("label","",sets);wrap.style.cssText="flex-direction:row;align-items:center";
            const input=el("input","",wrap);input.type="checkbox";input.checked=session.sets.includes(item.name);
            fieldTip(input, "Include this saved set in the processing input. Multiple sets are merged; original records are retained.");
            input.disabled=busy||llmBusy;
            input.onchange=()=>{session.sets=input.checked?[...new Set([...session.sets,item.name])]:session.sets.filter(x=>x!==item.name);scope.schedule(true);};
            el("span",item.name+" — "+item.count+" prompts",wrap);
        }
    }
    async function refresh(){
        try{const data=await request("/sets");updateSets(data.sets);}
        catch(error){status.textContent=error.message;}
    }
    reload.onclick=refresh;
    file.onchange=async()=>{
        const selected=file.files[0];if(!selected)return;
        if(selected.size>512*1024){status.textContent="Browser import limit is 512 KiB; place larger JSONL sets in models/plato_prompt_sets.";file.value="";return;}
        try{
            session.import_text=await selected.text();
            session.import_format=selected.name.toLowerCase().endsWith(".jsonl")?"jsonl":"txt";
            imported.textContent=selected.name+" retained for this session.";
            scope.schedule(true);
        }catch(error){status.textContent=error.message;}
    };
    clearImport.onclick=()=>{session.import_text="";file.value="";imported.textContent="No imported file.";scope.schedule(true);};
    function render(r){
        const b=r.before,a=r.after;
        const s=r.selection;
        const lines=[...(s?["Input: "+s.input+" · Matched: "+s.matched+" · Selected: "+s.selected+" · After CPU: "+s.after_cpu,""]:[]),"Before → after",
            "Prompts: "+b.count+" → "+a.count,
            "Unique normalized prompts: "+b.unique_exact+" → "+a.unique_exact,
            "Vocabulary: "+b.vocabulary+" → "+a.vocabulary,
            "Mean words: "+b.mean_words+" → "+a.mean_words,
            "Median words: "+b.median_words+" → "+a.median_words,
            "", "Removed: "+Object.entries(r.removed).map(([k,v])=>k+" "+v).join(", "),
            "", "Word lengths: "+Object.entries(a.length_bins).map(([k,v])=>k+": "+v).join(" | "),
            "", "Ratings: "+JSON.stringify(a.ratings), "Sources: "+JSON.stringify(a.sources),
            "", "Frequent words: "+a.frequent_words.map(([k,v])=>k+" ("+v+")").join(", "),
            "", "Lexical analysis only; no semantic inference or tokenizer counts."];
        report.textContent=lines.join("\n");
    }
    async function run(commit){
        if(busy||llmBusy)return;
        remember();
        if(!scope.valid()){status.textContent="Check selection and filter values.";return;}
        if(commit&&!session.output_name.trim()){status.textContent="Enter a new set name.";return;}
        if(mode.value==="gpu"){
            await rewrite.run(payload(),commit);
            return;
        }
        busy=true;mode.disabled=true;analyze.disabled=save.disabled=true;scope.setLocked(true);rewrite.setDisabled(true);
        status.textContent="Processing locally on CPU…";
        try{
            const result=await request(commit?"/process/save":"/process/analyze",payload());
            render(result);
            status.textContent=commit?"Saved "+result.saved+(result.report_saved?"":" (report could not be saved)."):"Preview complete; no files changed.";
            if(commit)await refresh();
        }catch(error){status.textContent=error.message;}
        finally{busy=false;mode.disabled=llmBusy;analyze.disabled=save.disabled=llmBusy;scope.setLocked(llmBusy);rewrite.setDisabled(false);sets.querySelectorAll("input").forEach(x=>x.disabled=llmBusy);}
    }
    analyze.onclick=()=>run(false);save.onclick=()=>run(true);
    scope.schedule(true);
    return {refresh,updateSets,close(){scope.close();rewrite.close();}};
}
