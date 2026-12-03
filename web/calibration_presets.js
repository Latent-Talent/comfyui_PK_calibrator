import { tip } from "./setting_help.js";
// Local browser presets; only scalar calibration widget settings, never API keys.
const KEY="plato.calibration.presets.v1";
const fields=new Set(["source","target","preset","source_clip_type","target_clip_type","quality",
    "method","num_prompts","val_prompts","batch_size","max_length","save_dtype","seed",
    "source_layers","target_layers","concat_source_layers","lora_rank","lora_epochs","lora_lr",
    "lora_batch","lora_device","append_hf_prompts","prompt_set","cache_directory","output_name"]);
const builtins={
    "Quick test":{quality:"quick test",method:"ridge"},
    "Production":{quality:"production",method:"ridge"},
    "Extended":{quality:"extended",method:"ridge"},
    "Ridge LoRA":{quality:"production",method:"ridge_lora",lora_rank:64,lora_epochs:3,lora_lr:0.0001},
};
function read(){
    try{
        const value=JSON.parse(localStorage.getItem(KEY)||"{}");
        return value&&typeof value==="object"&&!Array.isArray(value)?value:{};
    }catch{return {};}
}
function write(value){localStorage.setItem(KEY,JSON.stringify(value));}
function elem(tag,text,parent){
    const e=document.createElement(tag);if(text)e.textContent=text;if(parent)parent.append(e);return e;
}
function show(node){
    const d=elem("dialog","",document.body);
    d.style.cssText="background:var(--comfy-menu-bg,#242424);color:var(--input-text,#eee);border:1px solid var(--border-color,#666);border-radius:8px;width:min(480px,90vw);max-width:90vw;max-height:88vh;padding:clamp(12px,3vw,20px);box-sizing:border-box;overflow-y:auto;overflow-x:hidden;overflow-wrap:anywhere";
    elem("h3","Calibration presets",d);
    elem("p","Apply a built-in profile or save the current node settings. Built-in profiles only change the listed calibration choices; models and prompt sets remain unchanged.",d);
    const select=elem("select","",d);select.style.cssText="width:100%;min-width:0;max-width:100%;text-overflow:ellipsis";
    const name=elem("input","",d);name.placeholder="New preset name";name.maxLength=80;name.style.cssText="width:100%;margin:12px 0;box-sizing:border-box";
    const actions=elem("div","",d);actions.style.cssText="display:flex;gap:8px;flex-wrap:wrap";
    const apply=elem("button","Apply",actions),save=elem("button","Save current",actions),
          remove=elem("button","Delete",actions),close=elem("button","Close",actions);
    tip(select,"Select a built-in calibration profile or a named preset saved in this browser.");
    tip(name,"Name for a reusable preset of the current node settings.");
    tip(apply,"Apply the selected preset to this node. Unavailable values are skipped.");
    tip(save,"Save the current scalar calibration settings in this browser. API keys and custom prompt text are not included.");
    tip(remove,"Delete the selected user-saved preset. Built-in presets cannot be deleted.");
    tip(close,"Close the preset manager.");
    const status=elem("p","",d);
    function refresh(preferred){
        select.replaceChildren();
        for(const [group,values] of [["Built-in",builtins],["Saved",read()]]){
            const optgroup=elem("optgroup","",select);optgroup.label=group;
            for(const key of Object.keys(values).sort()){
                const option=elem("option",key,optgroup);option.value=group+":"+key;
            }
        }
        if(preferred)select.value=preferred;
    }
    function selection(){
        const i=select.value.indexOf(":");return [select.value.slice(0,i),select.value.slice(i+1)];
    }
    apply.onclick=()=>{
        const [group,key]=selection();
        const value=(group==="Built-in"?builtins:read())[key];
        if(!value)return;
        const skipped=[];
        for(const [k,v] of Object.entries(value)){
            if(!fields.has(k))continue;
            const widget=node.widgets?.find(w=>w.name===k);
            if(!widget){skipped.push(k);continue;}
            const choices=widget.options?.values;
            if(Array.isArray(choices)&&!choices.includes(v)){skipped.push(k);continue;}
            widget.value=v;
            widget.callback?.(v,undefined,node);
        }
        node.setDirtyCanvas?.(true,true);
        status.textContent=skipped.length?"Applied; unavailable settings skipped: "+skipped.join(", "):"Preset applied.";
    };
    save.onclick=()=>{
        const key=name.value.trim();if(!key||key==="__proto__"||key==="constructor"||key==="prototype"){status.textContent="Enter a valid preset name.";return;}
        const all=read();
        if(Object.prototype.hasOwnProperty.call(all,key)&&!confirm("Replace this saved preset?"))return;
        all[key]=Object.fromEntries((node.widgets||[]).filter(w=>fields.has(w.name)&&["string","boolean","number"].includes(typeof w.value)).map(w=>[w.name,w.value]));
        try{write(all);refresh("Saved:"+key);status.textContent="Saved in this browser.";}catch(error){status.textContent=error.message;}
    };
    remove.onclick=()=>{
        const [group,key]=selection();if(group!=="Saved"){status.textContent="Built-in presets cannot be deleted.";return;}
        const all=read();delete all[key];
        try{write(all);refresh();status.textContent="Deleted.";}catch(error){status.textContent=error.message;}
    };
    close.onclick=()=>d.close();
    d.addEventListener("close",()=>d.remove(),{once:true});
    refresh();d.showModal();
}
export function addCalibrationPresets(node){
    if(node.widgets?.some(w=>w.name==="pk_calibration_presets"))return;
    const link=document.createElement("a");link.href="#";link.textContent="Calibration Presets";
    tip(link,"Apply a calibration profile or manage your saved calibration settings.");
    link.style.cssText="display:flex;align-items:center;justify-content:center;height:24px;font:12px system-ui;color:var(--link-color,#66aaff);text-decoration:underline;cursor:pointer";
    link.addEventListener("pointerdown",event=>event.stopPropagation());
    link.onclick=event=>{event.preventDefault();event.stopPropagation();show(node);};
    if(typeof node.addDOMWidget==="function"){
        const w=node.addDOMWidget("pk_calibration_presets","custom",link,{serialize:false,hideOnZoom:true});
        w.computeSize=width=>[width,24];
    }else node.addWidget("button","Calibration Presets",null,()=>show(node),{serialize:false});
}
