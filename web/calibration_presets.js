// Browser-local named profiles. Preserve the storage key used by the old node.
const KEY="plato.calibration.presets.v1";
export const builtins={
    "Quick test":{quality:"quick test",method:"ridge"},
    "H3 video — quick test":{preset:"minimax_h3",quality:"quick test",method:"ridge",target_clip_type:"auto",source_layers:"",target_layers:"",batch_size:1,max_length:1024,save_dtype:"fp32"},
    "H3 video — production":{preset:"minimax_h3",quality:"production",method:"ridge",target_clip_type:"auto",source_layers:"",target_layers:"",batch_size:1,max_length:1024,save_dtype:"fp32"},
    "Production":{quality:"production",method:"ridge"},
    "Extended":{quality:"extended",method:"ridge"},
    "Ridge LoRA":{quality:"production",method:"ridge_lora",lora_rank:64,lora_epochs:3,lora_lr:0.0001},
};
export function readPresets(){
    try{const v=JSON.parse(localStorage.getItem(KEY)||"{}");return v&&typeof v==="object"&&!Array.isArray(v)?v:{};}
    catch{return {};}
}
export function writePresets(value){localStorage.setItem(KEY,JSON.stringify(value));}
