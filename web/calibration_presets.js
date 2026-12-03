// Browser-local named profiles. Preserve the storage key used by the old node.
const KEY="plato.calibration.presets.v1";
export const builtins={
    "Quick test":{quality:"quick test",method:"ridge"},
    "Production":{quality:"production",method:"ridge"},
    "Extended":{quality:"extended",method:"ridge"},
    "Ridge LoRA":{quality:"production",method:"ridge_lora",lora_rank:64,lora_epochs:3,lora_lr:0.0001},
};
export function readPresets(){
    try{const v=JSON.parse(localStorage.getItem(KEY)||"{}");return v&&typeof v==="object"&&!Array.isArray(v)?v:{};}
    catch{return {};}
}
export function writePresets(value){localStorage.setItem(KEY,JSON.stringify(value));}
