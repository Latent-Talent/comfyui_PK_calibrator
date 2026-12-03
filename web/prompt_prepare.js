import { help, tip, fieldTip } from "./setting_help.js";
import {createWordTags} from "./prompt_word_tags.js";
// Application-wide preparation settings persist in the open browser session.
const session={weights:{},name:"",preset:"Balanced lengths",total:"2000",validation:"150",
               seed:"42",min_words:"1",max_words:"0",ratings:31,include_unknown:true,balance:true,popular:false};

export function createPreparePanel(panel,{el,field,request}){
    el("p","Build an immutable calibration snapshot from your collected or processed sets.",panel);
    const head=el("div","",panel);head.className="pk-head";
    el("h3","Source composition",head);
    const refreshButton=el("button","Refresh",head);
    const list=el("div","",panel);list.className="pk-scroll-list";list.style.cssText="display:grid;gap:6px;max-height:220px;overflow-y:auto";
    el("p","Weights are relative. Duplicate prompts shared by sources are selected only once.",panel);
    const name=field(panel,"Prepared dataset name","input",session.name);name.maxLength=80;
    const preset=field(panel,"Preparation preset","select",session.preset,["Balanced lengths","Random sample","Popular + balanced","Custom"]);
    const grid=el("div","",panel);grid.className="pk-grid";
    const numbers={};
    for(const [key,label,min,max] of [
        ["total","Total prompts",20,50000],["validation","Validation prompts (up to 10%)",1,5000],
        ["seed","Seed",0,2147483647],["min_words","Minimum words",0,50000],["max_words","Maximum words (0 = unlimited)",0,50000]]){
        const input=field(grid,label,"input",session[key]);input.type="number";
        input.min=min;input.max=max;input.step=1;numbers[key]=input;
    }
    const toggles={};
    function checkbox(parent,label,checked){
        const wrap=el("label","",parent);wrap.style.cssText="flex-direction:row;align-items:center";
        const input=el("input","",wrap);input.type="checkbox";input.checked=checked;el("span",label,wrap);return fieldTip(input,help[label]);
    }
    for(const [key,label] of [["balance","Balance word-length buckets"],["popular","Prefer popular prompts"],["include_unknown","Include unrated prompts"]])
        toggles[key]=checkbox(grid,label,session[key]);
    const ratingBox=el("fieldset","",panel);const legend=el("legend","Content ratings",ratingBox);
    tip(legend,"Allow selected saved rating categories in the prepared dataset. Unrated records are controlled separately. All recorded rating bits must be selected for a record to qualify.");
    const ratingRow=el("div","",ratingBox);ratingRow.style.cssText="display:flex;flex-wrap:wrap;gap:12px";
    const ratings=[["PG",1],["PG-13",2],["R",4],["X",8],["XXX",16]].map(([label,bit])=>[checkbox(ratingRow,label,Boolean(session.ratings&bit)),bit]);
    const wordTags=createWordTags(panel,{el,field,session,context:"rating- and length-filtered source pool",
        onChange:()=>{clearPreview();scheduleWords();},onSearch:()=>scheduleWords()});
    const wordCoverage=el("p","",panel);wordCoverage.className="pk-word-hint";wordCoverage.setAttribute("role","status");
    const composition=el("p","",panel);
    const actions=el("div","",panel);actions.className="pk-actions";
    const preview=el("button","Preview coverage",actions),save=el("button","Prepare dataset",actions);
    const status=el("p","",panel);status.setAttribute("role","status");
    const report=el("pre","",panel);report.style.cssText="white-space:pre-wrap;overflow-wrap:anywhere;max-height:300px;overflow:auto";
    let items=[],busy=false,opened=false,closed=false,wordTimer=null,wordRevision=0,wordRunning=false,wordPending=false;
    const fmt=n=>Number(n).toLocaleString();
    function remember(){
        session.name=name.value;session.preset=preset.value;
        for(const [k,input] of Object.entries(numbers))session[k]=input.value;
        for(const [k,input] of Object.entries(toggles))session[k]=input.checked;
        session.ratings=ratings.reduce((mask,[input,bit])=>input.checked?mask|bit:mask,0);
    }
    function clearPreview(){
        report.textContent="";
        status.textContent="";
    }
    function poolPayload(){
        remember();
        return {sources:Object.entries(session.weights).map(([name,weight])=>({name,weight})),
            min_words:Number(numbers.min_words.value),max_words:Number(numbers.max_words.value),
            include_unknown:toggles.include_unknown.checked,ratings:session.ratings,...wordTags.settings()};
    }
    function renderWordCoverage(r){
        wordCoverage.textContent=fmt(r.after_unique)+" / "+fmt(r.before_unique)+
            " eligible unique prompts ("+fmt(r.retained_pct)+"% retained) before weighted sampling.";
        if(session.wordTags.some(t=>t.polarity==="include")){
            wordCoverage.textContent+=" Positive tags narrow concept coverage; use them only when intentionally specializing calibration.";
        }
    }
    function scheduleWords(reset=false){
        if(closed)return;
        if(reset){
            wordTags.invalidate();
            wordCoverage.textContent="";
        }
        wordRevision++;wordPending=true;
        clearTimeout(wordTimer);
        if(opened&&!busy)wordTimer=setTimeout(refreshWords,350);
    }
    async function refreshWords(){
        if(closed||!opened||busy||wordRunning||!wordPending)return;
        wordPending=false;
        const version=wordRevision;
        if(!Object.keys(session.weights).length){
            wordTags.invalidate();wordCoverage.textContent="Select source sets to inspect word coverage.";return;
        }
        if(![numbers.min_words,numbers.max_words].every(i=>i.value!==""&&i.checkValidity())||
            (Number(numbers.max_words.value)>0&&Number(numbers.max_words.value)<Number(numbers.min_words.value))){
            wordTags.error("Check minimum and maximum word settings.");wordCoverage.textContent="";return;
        }
        wordRunning=true;
        wordCoverage.textContent="Checking eligible word coverage…";
        try{
            const r=await request("/prepare/words",{...poolPayload(),word_query:wordTags.query()});
            if(closed||version!==wordRevision||busy)return;
            wordTags.update(r.word_search);
            renderWordCoverage(r.word_filter);
        }catch(e){
            if(!closed&&version===wordRevision&&!busy){
                wordTags.error(e.message);wordCoverage.textContent="";
            }
        }finally{
            wordRunning=false;
            if(wordPending&&!closed&&!busy){clearTimeout(wordTimer);wordTimer=setTimeout(refreshWords,350);}
        }
    }
    function showComposition(){
        const weights=Object.entries(session.weights),sum=weights.reduce((a,[,v])=>a+v,0);
        composition.textContent=sum?weights.map(([k,v])=>k+": "+(100*v/sum).toFixed(1)+"%").join(" · "):"Select source sets.";
    }
    function updateSets(data){
        if(closed)return;
        const prior=Object.keys(session.weights).sort().join("\0");
        items=data.filter(x=>!x.incomplete);list.replaceChildren();
        const valid=new Set(items.map(x=>x.name));
        for(const k of Object.keys(session.weights))if(!valid.has(k))delete session.weights[k];
        if(!items.length)el("p","Collect or process a set first.",list);
        for(const item of items){
            const row=el("div","",list);row.className="pk-set-row";
            const checked=Object.prototype.hasOwnProperty.call(session.weights,item.name);
            const cb=checkbox(row,item.name+" — "+item.count.toLocaleString()+" prompts",checked);
            fieldTip(cb,"Include this saved set in the candidate pool. Its relative weight determines its requested share.");
            const weight=el("input","",row);weight.className="pk-weight";weight.type="number";weight.min=1;weight.max=100;weight.step=1;
            weight.value=checked?String(session.weights[item.name]):"1";weight.style.width="76px";
            weight.setAttribute("aria-label","Weight for "+item.name);weight.disabled=busy||!checked;cb.disabled=busy;
            tip(weight,"Relative source weight (1–100). For example, weights 3 and 1 request 75% and 25%. Duplicate overlap or insufficient eligible prompts can prevent the quota from being met.");
            cb.onchange=()=>{if(cb.checked)session.weights[item.name]=Number(weight.value)||1;else delete session.weights[item.name];weight.disabled=!cb.checked;showComposition();clearPreview();scheduleWords(true);};
            weight.onchange=()=>{const v=Math.max(1,Math.min(100,Math.round(Number(weight.value)||1)));weight.value=String(v);if(cb.checked)session.weights[item.name]=v;showComposition();clearPreview();};
        }
        showComposition();
        if(prior!==Object.keys(session.weights).sort().join("\0")){clearPreview();scheduleWords(true);}
    }
    async function refresh(){
        if(closed)return;opened=true;
        try{const data=await request("/sets");if(!closed){updateSets(data.sets);scheduleWords(true);}}
        catch(error){if(!closed)status.textContent=error.message;}
    }
    refreshButton.onclick=refresh;
    const controls=[name,preset,...Object.values(numbers),...Object.values(toggles),...ratings.map(([input])=>input)];
    for(const input of controls)input.addEventListener("input",remember);
    for(const input of [numbers.min_words,numbers.max_words,toggles.include_unknown,...ratings.map(([i])=>i)])
        input.addEventListener("input",()=>{clearPreview();scheduleWords(true);});
    for(const k of ["balance","popular"])toggles[k].addEventListener("change",()=>{preset.value="Custom";remember();});
    preset.onchange=()=>{
        if(preset.value!=="Custom"){
            toggles.balance.checked=preset.value!=="Random sample";
            toggles.popular.checked=preset.value==="Popular + balanced";
        }
        remember();
    };
    function render(r){
        const lines=["Candidate memberships: "+r.candidate_memberships.toLocaleString(),
            "Eligible unique prompts: "+r.eligible_unique.toLocaleString(),
            "Word-tag pool: "+fmt(r.word_filter.after_unique)+" / "+fmt(r.word_filter.before_unique)+
                " unique prompts retained ("+fmt(r.word_filter.retained_pct)+"%)",
            "Word-tag memberships: "+fmt(r.word_filter.after_memberships)+" / "+fmt(r.word_filter.before_memberships),
            "Selected: "+r.count.toLocaleString()+" | Train: "+r.train+" | Validation: "+r.validation,
            "Source quotas (selected / requested):",
            ...Object.entries(r.requested).map(([k,v])=>"  "+k+": "+r.selected[k]+"/"+v+" (eligible "+r.eligible_by_set[k]+")"),
            "", "Vocabulary: "+r.after.vocabulary+" / "+r.before.vocabulary+" ("+r.vocabulary_retention+"%)",
            "Mean words: "+r.after.mean_words,
            "Length distribution: "+Object.entries(r.after.length_bins).map(([k,v])=>k+": "+v).join(" | "),
            "Source types: "+JSON.stringify(r.after.sources),"Ratings: "+JSON.stringify(r.after.ratings),
            r.shortfall?"Shortfall: "+r.shortfall+" — adjust tags, source weights or total before saving.":"",
            "", "Lexical coverage only; semantic vectors and activation caching are not yet available."];
        report.textContent=lines.join("\n");
    }
    async function run(commit){
        if(busy)return;
        remember();
        if(!Object.keys(session.weights).length){status.textContent="Select at least one source set.";return;}
        if(commit&&!name.value.trim()){status.textContent="Enter a prepared dataset name.";return;}
        if(!Object.values(numbers).every(i=>i.value!==""&&i.checkValidity())){status.textContent="Check numeric settings.";return;}
        if(Number(numbers.validation.value)>Math.floor(Number(numbers.total.value)/10)){status.textContent="Validation count must be no more than 10% of total.";return;}
        const data={name:name.value.trim(),sources:Object.entries(session.weights).map(([name,weight])=>({name,weight})),
            ...Object.fromEntries(Object.entries(numbers).map(([k,v])=>[k,Number(v.value)])),
            ...Object.fromEntries(Object.entries(toggles).map(([k,v])=>[k,v.checked])),ratings:session.ratings,...wordTags.settings()};
        busy=true;wordRevision++;clearTimeout(wordTimer);wordTags.setLocked(true);
        preview.disabled=save.disabled=refreshButton.disabled=true;
        controls.forEach(i=>i.disabled=true);list.querySelectorAll("input").forEach(i=>i.disabled=true);
        status.textContent="Preparing local dataset…";
        try{
            const r=await request(commit?"/prepare/save":"/prepare/preview",data);
            if(closed)return;
            render(r);renderWordCoverage(r.word_filter);
            status.textContent=commit?"Saved "+r.saved+". Refresh prompt_set on the calibrator to select it.":r.ready?"Preview ready. No dataset saved.":"Requested composition cannot be satisfied.";
            if(commit)await refresh();
        }catch(error){if(!closed)status.textContent=error.message;}
        finally{
            busy=false;
            if(!closed){preview.disabled=save.disabled=refreshButton.disabled=false;controls.forEach(i=>i.disabled=false);wordTags.setLocked(false);updateSets(items);scheduleWords();}
        }
    }
    preview.onclick=()=>run(false);save.onclick=()=>run(true);
    return {refresh,updateSets,close(){closed=true;wordRevision++;clearTimeout(wordTimer);}};
}
