import { help, tip, fieldTip } from "./setting_help.js";
import {createWordTags} from "./prompt_word_tags.js";
import {allocate} from "./prepare_allocation.js?v=2";
import {availableDatasets} from "./prepare_dataset_picker.js";
// Application-wide preparation settings persist in the open browser session.
const session={weights:Object.create(null),locks:Object.create(null),preferences:null,name:"",preset:"Balanced lengths",semantic_pairs:false,total:"2000",validation:"150",
               seed:"42",min_words:"1",max_words:"0",ratings:31,include_unknown:true,balance:true,popular:false};

export function createPreparePanel(panel,{el,field,request}){
    el("p","Build an immutable calibration snapshot from your collected or processed sets.",panel);
    const head=el("div","",panel);head.className="pk-head";
    el("h3","Source composition",head);
    const addDataset=el("button","Add dataset",head);addDataset.disabled=true;
    addDataset.setAttribute("aria-expanded","false");addDataset.setAttribute("aria-controls","pk-prepare-dataset-picker");
    const reset=el("button","Reset proportional",head);reset.disabled=true;
    const refreshButton=el("button","Refresh",head);
    tip(reset,"Reset unlocked allocations according to filtered eligible source sizes. Locked counts remain fixed. Shared prompts are verified by Preview coverage.");
    const picker=el("div","",panel);picker.id="pk-prepare-dataset-picker";picker.className="pk-prepare-picker";picker.hidden=true;
    const pickerHead=el("div","",picker);pickerHead.className="pk-head";
    el("strong","Available datasets",pickerHead);
    const done=el("button","Done",pickerHead);
    const search=el("input","",picker);search.type="search";search.placeholder="Search datasets…";
    search.setAttribute("aria-label","Search available datasets");search.autocomplete="off";
    const matches=el("div","",picker);matches.className="pk-scroll-list pk-prepare-picker-list";
    matches.setAttribute("role","group");matches.setAttribute("aria-label","Available datasets");
    const pickerStatus=el("small","",picker);pickerStatus.setAttribute("role","status");
    const list=el("div","",panel);list.className="pk-scroll-list";list.classList.add("pk-prepare-sources");
    el("p","Selected sources share the requested total. Adjust a slider to rebalance unlocked sources. Lock a source to keep its prompt count fixed; duplicate prompts are used only once.",panel).className="pk-word-hint";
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
    for(const [key,label] of [["semantic_pairs","Anima semantic pairs only"],["balance","Balance word-length buckets"],["popular","Prefer popular prompts"],["include_unknown","Include unrated prompts"]])
        toggles[key]=checkbox(grid,label,session[key]);
    fieldTip(toggles.semantic_pairs,"Keep only valid Anima semantic rewrite pairs. All allocation, filtering and deduplication use the original student prompt; the enhanced teacher prompt is retained.");
    const ratingBox=el("fieldset","",panel);const legend=el("legend","Content ratings",ratingBox);
    tip(legend,"Allow selected saved rating categories in the prepared dataset. Unrated records are controlled separately. All recorded rating bits must be selected for a record to qualify.");
    const ratingRow=el("div","",ratingBox);ratingRow.style.cssText="display:flex;flex-wrap:wrap;gap:12px";
    const ratings=[["PG",1],["PG-13",2],["R",4],["X",8],["XXX",16]].map(([label,bit])=>[checkbox(ratingRow,label,Boolean(session.ratings&bit)),bit]);
    const wordTags=createWordTags(panel,{el,field,session,context:"rating- and length-filtered source pool",
        onChange:()=>{clearPreview();invalidateCapacity();scheduleWords();},onSearch:()=>scheduleWords()});
    const wordCoverage=el("p","",panel);wordCoverage.className="pk-word-hint";wordCoverage.setAttribute("role","status");
    const composition=el("p","",head.parentElement);composition.setAttribute("role","status");composition.className="pk-prepare-composition";
    list.after(composition);
    const actions=el("div","",panel);actions.className="pk-actions";
    const preview=el("button","Preview coverage",actions),save=el("button","Prepare dataset",actions);
    const status=el("p","",panel);status.setAttribute("role","status");
    const reportTools=el("div","",panel);reportTools.className="pk-head pk-report-tools";reportTools.hidden=true;
    const copyReport=el("button","Copy report",reportTools);
    const report=el("textarea","",panel);report.className="pk-prepare-report";report.readOnly=true;
    report.spellcheck=false;report.wrap="soft";report.rows=8;report.hidden=true;
    report.setAttribute("aria-label","Preparation preview report");
    tip(copyReport,"Copy the entire preparation preview report.");
    copyReport.onclick=async()=>{
        const value=report.value;
        if(!value)return;
        try{
            if(!navigator.clipboard?.writeText)throw new Error("Clipboard unavailable");
            await navigator.clipboard.writeText(value);
            if(report.value===value)copyReport.textContent="Copied";
        }catch{
            // Plain HTTP LAN deployments may not expose the Clipboard API.
            report.focus({preventScroll:true});report.select();
            try{copyReport.textContent=document.execCommand("copy")?"Copied":"Press Ctrl+C";}
            catch{copyReport.textContent="Press Ctrl+C";}
        }
    };
    let items=[],loaded=false,busy=false,opened=false,closed=false,wordTimer=null,wordRevision=0,wordRunning=false,wordPending=false;
    const fmt=n=>Number(n).toLocaleString();
    const pct=(n,d)=>d?(100*n/d).toFixed(1)+"%":"0.0%";
    const rowsByName=new Map();
    let capacities=null,uniqueCapacity=0,plan=null,verified=null;
    function remember(){
        session.name=name.value;session.preset=preset.value;
        for(const [k,input] of Object.entries(numbers))session[k]=input.value;
        for(const [k,input] of Object.entries(toggles))session[k]=input.checked;
        session.ratings=ratings.reduce((mask,[input,bit])=>input.checked?mask|bit:mask,0);
    }
    function clearPreview(){
        report.value="";report.hidden=true;reportTools.hidden=true;copyReport.textContent="Copy report";
        status.textContent="";verified=null;
    }
    function invalidateCapacity(){capacities=null;uniqueCapacity=0;plan=null;showComposition();}
    function poolPayload(){
        remember();
        return {sources:Object.entries(session.weights).map(([name,weight])=>({name,weight})),
            min_words:Number(numbers.min_words.value),max_words:Number(numbers.max_words.value),
            include_unknown:toggles.include_unknown.checked,semantic_pairs:toggles.semantic_pairs.checked,ratings:session.ratings,...wordTags.settings()};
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
            wordCoverage.textContent="";invalidateCapacity();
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
            if(verified&&(uniqueCapacity!==r.word_filter.after_unique||Object.keys(r.eligible_by_set).some(n=>verified.eligible_by_set[n]!==r.eligible_by_set[n])))clearPreview();
            capacities=r.eligible_by_set;uniqueCapacity=r.word_filter.after_unique;
            renderWordCoverage(r.word_filter);showComposition();
        }catch(e){
            if(!closed&&version===wordRevision&&!busy){
                wordTags.error(e.message);wordCoverage.textContent="";invalidateCapacity();
            }
        }finally{
            wordRunning=false;
            if(wordPending&&!closed&&!busy){clearTimeout(wordTimer);wordTimer=setTimeout(refreshWords,350);}
        }
    }
    function targetCount(){
        const n=Number(numbers.total.value);
        return numbers.total.value!==""&&numbers.total.checkValidity()&&Number.isInteger(n)?n:0;
    }
    function setPicker(open,focus=true){
        if(open&&(busy||!loaded||Object.keys(session.weights).length>=50))return;
        picker.hidden=!open;
        addDataset.setAttribute("aria-expanded",String(open));
        if(open){renderPicker();if(focus)search.focus({preventScroll:true});}
        else if(focus&&!addDataset.disabled)addDataset.focus({preventScroll:true});
    }
    function renderPicker(){
        const selected=Object.keys(session.weights);
        const available=availableDatasets(items,selected,search.value);
        const atLimit=selected.length>=50;
        matches.replaceChildren();
        search.disabled=busy||atLimit;
        for(const item of available){
            const option=el("button","",matches);option.className="pk-secondary pk-prepare-picker-option";
            el("span",item.name,option);
            el("small",fmt(item.count)+" prompts",option);
            option.disabled=busy||atLimit;
            option.setAttribute("aria-label","Add dataset "+item.name+", "+fmt(item.count)+" prompts");
            option.onclick=()=>{
                if(busy||Object.hasOwn(session.weights,item.name)||Object.keys(session.weights).length>=50||
                    !items.some(x=>x.name===item.name))return;
                session.weights[item.name]=1;
                selectionChanged();
                if(Object.keys(session.weights).length>=50){setPicker(false,false);reset.focus({preventScroll:true});}
                else search.focus({preventScroll:true});
            };
        }
        const unadded=availableDatasets(items,selected,"").length;
        pickerStatus.textContent=atLimit?"Maximum of 50 source datasets added.":
            unadded===0?"All available datasets have been added.":available.length===0?"No datasets match your search.":
            fmt(available.length)+" of "+fmt(unadded)+" available · select a dataset to add it.";
    }
    function selectionChanged(){
        session.preferences=null;clearPreview();renderSelected();scheduleWords(true);
        if(!picker.hidden)renderPicker();
    }
    addDataset.onclick=()=>setPicker(picker.hidden);
    done.onclick=()=>setPicker(false);
    search.addEventListener("input",renderPicker);
    picker.addEventListener("keydown",e=>{
        if(e.key==="Escape"){e.preventDefault();e.stopPropagation();setPicker(false);}
    });
    function showComposition(fixed=null){
        const names=Object.keys(session.weights);
        const total=targetCount();
        const ready=!!capacities&&names.every(n=>Object.hasOwn(capacities,n))&&total>0&&names.length>0;
        const cap=ready?Object.fromEntries(names.map(n=>[n,capacities[n]])):{};
        const goal=ready?Math.min(total,uniqueCapacity):0;
        const lockedNames=names.filter(n=>Object.hasOwn(session.locks,n));
        const lockedTotal=lockedNames.reduce((sum,n)=>sum+session.locks[n],0);
        const lockConflict=ready&&(lockedTotal>goal||lockedNames.some(n=>session.locks[n]>cap[n]));
        plan=ready?allocate(goal,cap,session.preferences,fixed,session.locks):null;
        if(fixed&&plan)session.preferences={...plan};
        const allocated=plan?Object.values(plan).reduce((a,b)=>a+b,0):0;
        for(const [n,ui] of rowsByName){
            ui.remove.disabled=busy;
            const locked=Object.hasOwn(session.locks,n);
            ui.lock.checked=locked;ui.lock.disabled=busy||(!locked&&!plan);
            ui.lock.setAttribute("aria-label",(locked?"Unlock":"Lock")+" contribution from "+n);
            if(!plan){
                ui.share.textContent=locked&&total?pct(session.locks[n],total):"—";
                ui.count.textContent=locked?"Locked at "+fmt(session.locks[n])+" prompts"+(ready?" · "+fmt(cap[n])+" eligible":""):
                    lockConflict?"Resolve locked allocations.":capacities?"Set a valid target.":"Waiting for eligible prompt counts…";
                ui.slider.disabled=true;ui.slider.value="0";
                ui.fill.style.width="0%";continue;
            }
            const count=plan[n],available=cap[n];
            const other=names.reduce((sum,k)=>sum+(k===n||Object.hasOwn(session.locks,k)?0:cap[k]),0);
            const remainder=allocated-lockedTotal;
            const min=locked?count:Math.max(0,remainder-other),max=locked?count:Math.min(available,remainder);
            ui.slider.min=String(min);ui.slider.max=String(max);ui.slider.value=String(count);
            ui.slider.disabled=busy||locked||min===max;
            ui.slider.setAttribute("aria-valuetext",pct(count,total)+" of target, "+fmt(count)+" prompts");
            const actual=verified?.requested?.[n]===count?verified.selected[n]:undefined;
            ui.share.textContent=pct(count,total)+(actual!==undefined&&actual!==count?" → "+pct(actual,total):"");
            ui.count.textContent=fmt(count)+" / "+fmt(available)+" eligible · "+pct(count,available)+" used"+(locked?" · locked":"")+
                (actual!==undefined?" · verified "+fmt(actual):"");
            ui.fill.style.width=pct(actual??count,available);
        }
        reset.disabled=busy||!ready||!plan||names.length-lockedNames.length<2;
        addDataset.disabled=busy||!loaded||names.length>=50;
        addDataset.title=names.length>=50?"At most 50 source datasets can be added.":"Search and add saved source datasets.";
        if(!names.length)composition.textContent="No source datasets added.";
        else if(!total)composition.textContent="Enter a valid total prompt count.";
        else if(lockConflict)composition.textContent="Locked counts exceed eligible capacity or the target. Unlock a source, increase the total, or adjust filters.";
        else if(!plan)composition.textContent="Checking filtered source capacities…";
        else{
            const actual=verified&&names.every(n=>verified.requested[n]===plan[n])?verified.count:undefined;
            composition.textContent=fmt(allocated)+" / "+fmt(total)+" allocated ("+pct(allocated,total)+") · "+
                fmt(uniqueCapacity)+" unique available"+
                (lockedNames.length?" · "+lockedNames.length+" locked ("+fmt(lockedTotal)+" prompts)":"")+
                (allocated<total?" · shortfall "+fmt(total-allocated)+(lockedNames.length?" — unlock or adjust sources":""):"")+
                (actual!==undefined?" · verified "+fmt(actual)+" / "+fmt(total):" · estimated until preview");
        }
        preview.disabled=busy||!plan;
        save.disabled=busy||!plan||allocated!==total||(verified?.ready===false);
    }
    reset.onclick=()=>{session.preferences=null;clearPreview();showComposition();};
    function updateSets(data){
        if(closed)return;
        const prior=Object.keys(session.weights).sort().join("\0");
        items=data.filter(x=>!x.incomplete);loaded=true;
        const valid=new Set(items.map(x=>x.name));
        for(const k of Object.keys(session.weights))if(!valid.has(k)){delete session.weights[k];delete session.locks[k];}
        const changed=prior!==Object.keys(session.weights).sort().join("\0");
        if(changed){session.preferences=null;clearPreview();}
        renderSelected();
        if(changed)scheduleWords(true);
        if(!picker.hidden)renderPicker();
    }
    function renderSelected(){
        list.replaceChildren();rowsByName.clear();
        const selected=Object.keys(session.weights);
        const byName=new Map(items.map(x=>[x.name,x]));
        if(!selected.length)el("p",!loaded?"Loading saved datasets…":items.length?"Use Add dataset to choose source sets.":"Collect or process a set first.",list).className="pk-word-hint";
        for(const key of selected){
            const item=byName.get(key);
            if(!item)continue;
            const row=el("div","",list);row.className="pk-prepare-source";
            const heading=el("div","",row);heading.className="pk-prepare-source-heading";
            const title=el("div","",heading);
            el("strong",item.name,title);
            el("small",fmt(item.count)+" prompts",title);
            const remove=el("button","Remove",heading);
            remove.setAttribute("aria-label","Remove dataset "+item.name);
            tip(remove,"Remove this source from the preparation selection (does not delete the saved dataset).");
            const usage=el("div","",row);usage.className="pk-prepare-usage";
            const line=el("div","",usage);line.className="pk-prepare-share";
            const share=el("strong","—",line);
            const count=el("small","",line);
            const sliderRow=el("div","",usage);sliderRow.className="pk-prepare-slider-row";
            const slider=el("input","",sliderRow);slider.type="range";slider.className="pk-prepare-slider";slider.step="1";slider.min="0";slider.max="1";slider.value="0";slider.disabled=true;
            slider.setAttribute("aria-label","Contribution to target from "+item.name);
            tip(slider,"Percentage of the target dataset, limited by available prompts and the other unlocked sources. Moving this slider proportionally rebalances unlocked sources.");
            const lock=checkbox(sliderRow,"Lock",Object.hasOwn(session.locks,item.name));
            lock.parentElement.classList.add("pk-prepare-lock");
            tip(lock,"Keep this exact prompt count fixed when changing other sliders, the target total, or resetting proportions. Unlock to redistribute it.");
            const track=el("div","",usage);track.className="pk-prepare-utilization";
            const fill=el("div","",track);
            rowsByName.set(item.name,{remove,share,count,slider,fill,lock});
            remove.onclick=()=>{
                if(busy)return;
                delete session.weights[item.name];delete session.locks[item.name];
                selectionChanged();
                addDataset.focus({preventScroll:true});
            };
            lock.onchange=()=>{
                if(busy)return;
                if(plan)session.preferences={...plan};
                if(lock.checked&&plan)session.locks[item.name]=plan[item.name];
                else delete session.locks[item.name];
                clearPreview();showComposition();
            };
            slider.oninput=()=>{
                if(busy||!plan||Object.hasOwn(session.locks,item.name))return;
                const requested=Number(slider.value);
                // Hold the other current allocations in proportion while editing.
                session.preferences={...plan};clearPreview();
                showComposition({name:item.name,count:requested});
            };
        }
        showComposition();
    }
    async function refresh(){
        if(closed)return;opened=true;
        try{const data=await request("/sets");if(!closed){updateSets(data.sets);scheduleWords(true);}}
        catch(error){if(!closed)status.textContent=error.message;}
    }
    refreshButton.onclick=refresh;
    const controls=[name,preset,...Object.values(numbers),...Object.values(toggles),...ratings.map(([input])=>input)];
    for(const input of controls)input.addEventListener("input",()=>{remember();if(input!==name){clearPreview();showComposition();}});
    for(const input of [numbers.min_words,numbers.max_words,toggles.include_unknown,toggles.semantic_pairs,...ratings.map(([i])=>i)])
        input.addEventListener("input",()=>{clearPreview();scheduleWords(true);});
    for(const k of ["balance","popular"])toggles[k].addEventListener("change",()=>{preset.value="Custom";remember();});
    preset.onchange=()=>{
        if(preset.value!=="Custom"){
            toggles.balance.checked=preset.value!=="Random sample";
            toggles.popular.checked=preset.value==="Popular + balanced";
        }
        remember();clearPreview();showComposition();
    };
    function render(r){
        const lines=[...(r.semantic_pairs?["Anima semantic pairs · "+fmt(r.semantic_pairs.changed)+" enhanced · "+fmt(r.semantic_pairs.unchanged)+" unchanged · "+fmt(r.semantic_pairs.excluded)+" invalid or unpaired memberships excluded","Filters and deduplication use the original student prompt.",""]:[]),"Candidate memberships: "+r.candidate_memberships.toLocaleString(),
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
            r.shortfall?"Shortfall: "+r.shortfall+" — adjust tags, source allocations or total before saving.":"",
            "", "Lexical coverage only; semantic vectors and activation caching are not yet available."];
        report.value=lines.join("\n");report.rows=Math.min(14,Math.max(5,lines.length));
        report.hidden=false;reportTools.hidden=false;copyReport.textContent="Copy report";report.scrollTop=0;
    }
    async function run(commit){
        if(busy)return;
        remember();
        if(!Object.keys(session.weights).length){status.textContent="Select at least one source set.";return;}
        if(!plan){status.textContent="Wait for eligible source counts or adjust filters.";return;}
        if(commit&&Object.values(plan).reduce((a,b)=>a+b,0)!==targetCount()){status.textContent="Not enough eligible unique prompts. Adjust sources, filters or total.";return;}
        if(commit&&!name.value.trim()){status.textContent="Enter a prepared dataset name.";return;}
        if(!Object.values(numbers).every(i=>i.value!==""&&i.checkValidity())){status.textContent="Check numeric settings.";return;}
        if(Number(numbers.validation.value)>Math.floor(Number(numbers.total.value)/10)){status.textContent="Validation count must be no more than 10% of total.";return;}
        const data={name:name.value.trim(),sources:Object.entries(session.weights).map(([name,weight])=>({name,weight})),
            ...Object.fromEntries(Object.entries(numbers).map(([k,v])=>[k,Number(v.value)])),
            ...Object.fromEntries(Object.entries(toggles).map(([k,v])=>[k,v.checked])),ratings:session.ratings,...wordTags.settings(),allocation:{...plan}};
        busy=true;wordRevision++;clearTimeout(wordTimer);wordTags.setLocked(true);
        setPicker(false,false);
        preview.disabled=save.disabled=refreshButton.disabled=reset.disabled=addDataset.disabled=true;
        controls.forEach(i=>i.disabled=true);list.querySelectorAll("input,button").forEach(i=>i.disabled=true);
        status.textContent="Preparing local dataset…";
        try{
            const r=await request(commit?"/prepare/save":"/prepare/preview",data);
            if(closed)return;
            verified=r;capacities=r.eligible_by_set;uniqueCapacity=r.eligible_unique;render(r);renderWordCoverage(r.word_filter);
            status.textContent=commit?"Saved "+r.saved+(r.semantic_pairs?". Semantic snapshot ready for teacher benchmarking; semantic training is not implemented yet.":". Refresh prompt_set on the calibrator to select it."):r.ready?"Preview ready. No dataset saved.":"Requested composition cannot be satisfied.";
            if(commit){const data=await request("/sets");if(!closed)updateSets(data.sets);}
        }catch(error){if(!closed)status.textContent=error.message;}
        finally{
            busy=false;
            if(!closed){refreshButton.disabled=false;controls.forEach(i=>i.disabled=false);wordTags.setLocked(false);showComposition();scheduleWords();}
        }
    }
    preview.onclick=()=>run(false);save.onclick=()=>run(true);
    renderSelected();
    return {refresh,updateSets,close(){closed=true;wordRevision++;clearTimeout(wordTimer);}};
}
