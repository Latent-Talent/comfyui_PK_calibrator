import {fieldTip,tip} from "./setting_help.js";
import {createWordTags} from "./prompt_word_tags.js";
const processingSession={mode:"all",count:"100",start:"1",seed:"42",filters:[]};
const operators=["equals","not equals","contains","not contains","exists","missing",">=","<=",">","<"];
const labels={source:"Source",input_set:"Input set",dataset_kind:"Dataset kind",base_model:"Base model",
    rating_bits:"Content rating",hf_repo:"Hugging Face repository",hf_split:"Hugging Face split",
    rewrite_changed:"Changed by LLM",rewrite_original_source:"Original source",
    rewrite_original_rating_bits:"Original content rating",word_count:"Word count",character_count:"Character count"};
const ratingFields=new Set(["rating_bits","rewrite_original_rating_bits"]);
const ratingOperators=["equals","not equals","exists","missing"];
const ratingNames=[[1,"PG"],[2,"PG-13"],[4,"R"],[8,"X"],[16,"XXX"]];
function ratingName(value){return ratingNames.filter(([bit])=>Number(value)&bit).map(([,name])=>name).join(" / ");}
function title(key){return labels[key]||key.replace("hf_metadata.","HF · ").replace("stats.","Popularity · ");}
export function createScope(parent,{el,field,request,getInputs,getOptions,isLLM,review=false,wordHost=null,session=processingSession,onResult,onInvalid,onFilterChange,onError}){
    const box=el("fieldset","",parent);box.style.cssText="margin:16px 0;padding:12px;border:1px solid var(--border-color,#666);border-radius:6px";
    el("legend",review?"Filter prompts":"Prompt selection",box);
    const note=el("p",review?"Filter saved prompts for inspection.":"Filter the selected sets, then choose which matching prompts to process. Indexes start at 1.",box);
    const head=el("div","",box);head.className="pk-head pk-filter-heading";
    el("h3","Metadata filters",head);
    const add=el("button","Add filter",head);
    const clear=el("button","Clear filters",head);
    tip(add,"Add a metadata comparison. All rules must match. Only fields present in the selected input are offered.");
    const rules=el("div","",box);rules.style.cssText="display:grid;gap:8px";
    const wordTags=createWordTags(wordHost||box,{el,field,session,
        context:review?"text- and metadata-filtered input":"metadata-filtered input",
        onChange:()=>{onFilterChange?.();schedule();},onSearch:()=>schedule()});
    const grid=el("div","",box);grid.className="pk-grid";grid.hidden=review;
    const mode=field(grid,"Selection mode","select",session.mode,["all","random","range"]);
    for(const o of mode.options)o.textContent={all:"All matching prompts",random:"Random sample",range:"Range by index"}[o.value];
    fieldTip(mode,"All: every match. Random: seeded sample without replacement. Range: contiguous matching rows in stable dataset-name and membership order.");
    const count=field(grid,"Prompt count","input",session.count);count.type="number";count.min=1;count.max=50000;count.step=1;
    const start=field(grid,"Start index (1-based)","input",session.start);start.type="number";start.min=1;start.max=50000;start.step=1;
    const seed=field(grid,"Selection seed","input",session.seed);seed.type="number";seed.min=0;seed.max=2147483647;seed.step=1;
    fieldTip(count,"Maximum number of matching prompts selected before CPU cleanup. Final output may be smaller.");
    fieldTip(start,"Position in the metadata-filtered list; 1 is the first matching prompt. Dataset names are sorted; membership order is preserved.");
    fieldTip(seed,"Seed for random selection without replacement. Same inputs and seed reproduce membership.");
    const status=el("p","Select input sets to discover metadata.",box);status.setAttribute("role","status");
    const countButton=el("button","Count after CPU processing",box);countButton.hidden=review;
    tip(countButton,"Run the CPU pipeline without saving or generating text to obtain the exact number of prompts that would reach the next stage.");
    let available=[],revision=0,timer=null,running=false,pending=false,needDiscovery=true,needExact=false,closed=false,locked=false;
    function settings(){
        return {scope:{mode:mode.value,count:Number(count.value),start:Number(start.value),seed:Number(seed.value)},
                filters:session.filters.map(r=>({...r})),...(wordTags?.settings()||{})};
    }
    function valid(){
        const used=[...(mode.value==="all"?[]:[count]),...(mode.value==="range"?[start]:[]),...(mode.value==="random"?[seed]:[])];
        return used.every(i=>i.value!==""&&i.checkValidity()) && session.filters.every(r=>r.field&&
            (["exists","missing"].includes(r.operator)|| (ratingFields.has(r.field)?ratingOperators.includes(r.operator)&&/^\d+$/.test(r.value)&&Number(r.value)>=1&&Number(r.value)<=31:!["<",">","<=",">="].includes(r.operator)||r.value.trim()!==""&&Number.isFinite(Number(r.value)))));
    }
    function showMode(){
        session.mode=mode.value;session.count=count.value;session.start=start.value;session.seed=seed.value;
        count.parentElement.hidden=mode.value==="all";start.parentElement.hidden=mode.value!=="range";seed.parentElement.hidden=mode.value!=="random";
    }
    for(const c of [mode,count,start,seed])c.addEventListener("input",()=>{showMode();schedule();});
    function selectOptions(select,items,value){
        select.replaceChildren();
        for(const item of items){const o=el("option",item.label,select);o.value=item.value;}
        if(items.some(i=>i.value===value))select.value=value;
    }
    function drawRules(){
        rules.replaceChildren();
        for(const rule of session.filters){
            const row=el("div","",rules);row.className="pk-filter-row";
            const key=el("select","",row);key.className="pk-filter-field";
            key.setAttribute("aria-label","Metadata field");
            const choices=available.map(f=>({value:f.field,label:title(f.field)}));
            if(!choices.some(c=>c.value===rule.field))choices.unshift({value:rule.field,label:title(rule.field)+" (unavailable)"});
            selectOptions(key,choices,rule.field);
            const op=el("select","",row);op.className="pk-filter-operator";op.setAttribute("aria-label","Filter operator");
            const rating=ratingFields.has(rule.field);
            const info=available.find(f=>f.field===rule.field);
            if(rating&&!ratingOperators.includes(rule.operator))rule.operator="equals";
            selectOptions(op,(rating?ratingOperators:operators).map(v=>({value:v,label:rating?({equals:"is", "not equals":"is not",exists:"is rated",missing:"is unrated"})[v]:v})),rule.operator);
            const value=el(rating?"select":"input","",row);value.className="pk-filter-value";value.setAttribute("aria-label","Filter value");
            if(rating){
                const observed=new Map((info?.values||[]).map(item=>[item.value,item]));
                const masks=new Set([...ratingNames.map(([bit])=>String(bit)),...observed.keys()]);
                if(/^\d+$/.test(rule.value)&&Number(rule.value)>=1&&Number(rule.value)<=31)masks.add(rule.value);
                const choices=[{value:"",label:"Choose rating"},...[...masks].sort((a,b)=>Number(a)-Number(b)).map(mask=>{
                    const item=observed.get(mask);
                    const name=item?.label||ratingName(mask);
                    return {value:mask,label:name+(info?" ("+(item?.count||0).toLocaleString()+")":"")};
                })];
                selectOptions(value,choices,rule.value);
            }else{
                value.value=rule.value;
                if(info?.values.length){
                    const dl=el("datalist","",row);dl.id=(review?"pk-review-values-":"pk-filter-values-")+rules.children.length;
                    for(const item of info.values){const o=el("option","",dl);o.value=item.value;o.label=item.count+" prompts";}
                    value.setAttribute("list",dl.id);
                }
                if(info?.type==="number"&&info.min!==null)value.placeholder=info.min+" – "+info.max;
            }
            function syncValue(){
                const hidden=["exists","missing"].includes(rule.operator);
                value.hidden=hidden;
                row.classList.toggle("pk-filter-no-value",hidden);
            }
            syncValue();
            const remove=el("button","×",row);remove.classList.add("pk-filter-remove","pk-secondary");remove.type="button";remove.setAttribute("aria-label","Remove filter");
            tip(key,info?info.present+" prompts have this field; "+info.missing+" are missing.":"This field is not present in the current inputs; the filter remains active.");
            tip(op,rating?"Match the exact stored rating, exclude it from rated records, or select rated/unrated records. Combined ratings are distinct values.":"Case-insensitive text comparison, numeric comparison, or field presence. Missing values never match comparisons.");
            tip(value,rating?"Select a named rating. Counts refer to the selected input sets. Combined labels preserve the original recorded classification.":"Enter a value or choose a suggestion when available.");
            tip(remove,"Remove this metadata rule.");
            key.onchange=()=>{rule.field=key.value;rule.value="";rule.operator=review?"exists":"equals";drawRules();filterChanged();};
            op.onchange=()=>{rule.operator=op.value;syncValue();filterChanged();};
            value.oninput=()=>{rule.value=value.value;filterChanged();};
            if(rating)value.onchange=()=>{rule.value=value.value;filterChanged();};
            remove.onclick=()=>{session.filters=session.filters.filter(r=>r!==rule);drawRules();filterChanged();};
        }
        if(!session.filters.length)el("p","No metadata filters. All input records are eligible.",rules);
        add.disabled=locked||!available.length||session.filters.length>=30;
        clear.disabled=locked||!session.filters.length;
        rules.querySelectorAll("input,select,button").forEach(i=>i.disabled=locked);
    }
    function filterChanged(){wordTags?.invalidate();onFilterChange?.();schedule();}
    clear.onclick=()=>{session.filters=[];drawRules();filterChanged();};
    add.onclick=()=>{if(available.length){session.filters.push({field:available[0].field,operator:review?"exists":"equals",value:""});drawRules();filterChanged();}};
    function schedule(discover=false,exact=false){
        if(closed)return;
        countButton.hidden=review||isLLM();onInvalid?.();
        if(discover)wordTags?.invalidate();
        revision++;needDiscovery=needDiscovery||discover;needExact=exact;pending=true;
        clearTimeout(timer);
        if(!locked)timer=setTimeout(refresh,350);
    }
    async function refresh(){
        if(closed||locked||running||!pending)return;
        const inputs=getInputs();
        if(!inputs.sets.length&&!inputs.import_text){
            available=[];drawRules();wordTags?.invalidate();status.textContent="Select input sets to discover metadata.";pending=false;needDiscovery=true;return;
        }
        if(!valid()){status.textContent="Check selection and filter values.";wordTags?.error(status.textContent);onError?.(status.textContent);pending=false;return;}
        running=true;pending=false;const version=revision;
        const discovery=needDiscovery,exact=needExact;needDiscovery=false;needExact=false;
        status.textContent=exact?"Counting after CPU processing…":"Checking eligible prompts…";
        try{
            const result=await request(review?"/review/browse":"/process/scope",{...inputs,...settings(),...(wordTags?{word_query:wordTags.query()}:{}),options:getOptions(),processing_mode:isLLM()?"gpu":"cpu",discover:discovery,exact_count:exact});
            if(closed)return;
            if(version!==revision){needDiscovery=needDiscovery||discovery;return;}
            if(result.fields){available=result.fields;drawRules();}
            wordTags?.update(result.word_search);
            const n=x=>Number(x).toLocaleString();
            status.textContent="Input: "+n(result.input)+" · Matches: "+n(result.matched)+(review?"": " · Selected: "+n(result.selected)+(isLLM()?" · GPU rewrites: "+n(result.eligible_gpu):result.after_cpu===undefined?" · After CPU: not counted":" · After CPU: "+n(result.after_cpu)));
            onResult?.(result);
        }catch(e){if(!closed&&version===revision){status.textContent=e.message;wordTags?.error(e.message);onInvalid?.();onError?.(e.message);needDiscovery=needDiscovery||discovery;}}
        finally{running=false;if(pending&&!closed&&!locked){clearTimeout(timer);timer=setTimeout(refresh,350);}}
    }
    countButton.onclick=()=>schedule(false,true);
    function setLocked(value){
        locked=value;
        wordTags?.setLocked(value);
        for(const c of [mode,count,start,seed,countButton])c.disabled=value;
        drawRules();
        if(!locked&&pending)schedule(needDiscovery,needExact);
    }
    showMode();drawRules();
    return {settings,valid,schedule,setLocked,invalidateWords:()=>wordTags.invalidate(),close(){closed=true;clearTimeout(timer);}};
}
