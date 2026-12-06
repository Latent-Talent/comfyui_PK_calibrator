import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { createProcessPanel } from "./prompt_processor.js";
import { createPreparePanel } from "./prompt_prepare.js?v=3";
import { createReview } from "./prompt_review.js?v=3";
import { createCalibrate } from "./prompt_calibrate.js";
import { help, tip, fieldTip } from "./setting_help.js";
import {installModalInteraction} from "./modal_interaction.js";
import {createUpdater} from "./extension_updater.js?v=3";

const root = "/pk_calibrator";
let dialog = null;
// In-memory only: survives modal reopen, not page reload or tab close.
const session = {
    name: "Krea2 popular", host: "civitai.red", model: "Krea 2",
    count: "2000", sort: "Most Reactions", period: "AllTime", ratings: 1, key: "", searchTerm: "",
    activeTab: "collect", provider: "Civitai", hfName: "PartiPrompts", hfDataset: "parti", hfCount: "2000",
    hfSeed: "42", hfOffset: "0", hfMin: "10", hfMax: "1200",
};

async function request(path, data) {
    const response = await api.fetchApi(root + path, data === undefined ? {} : {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify(data),
    });
    let body;
    try { body=await response.json(); }
    catch { throw new Error("Server returned an invalid response ("+response.status+"). Restart ComfyUI after updating and check the console."); }
    if (!response.ok) throw new Error(body?.error || "Request failed (" + response.status + ")");
    return body;
}

function el(tag, text, parent) {
    const node = document.createElement(tag);
    if (text) node.textContent = text;
    if (parent) parent.append(node);
    if (tag === "button" || tag === "legend") tip(node, help[text]);
    if(tag==="button"){node.type="button";if(!/^(Collect and save|Import and save|Process and save|Prepare dataset|Start calibration|Rewrite and save|Resume \/ retry failed)$/.test(text||""))node.classList.add("pk-secondary");}
    return node;
}

function field(parent, label, tag, value, options) {
    const wrap = el("label", "", parent);
    el("span", label, wrap);
    const input = el(tag, "", wrap);
    if (options) for (const item of options) {
        const option = el("option", item, input);
        option.value = item;
    }
    input.value = value;
    return fieldTip(input, help[label]);
}

function toggleCollector(){
    if(dialog?.open)dialog.close();
    else if(!dialog)openCollector();
}

function openCollector() {
    if (dialog) return;
    const modalHost=el("div","",document.body);
    modalHost.style.cssText="position:fixed;inset:0;z-index:10000;pointer-events:none";
    modalHost.setAttribute("role","dialog");modalHost.setAttribute("aria-modal","true");
    modalHost.setAttribute("aria-label","Plato Keys Dataset Manager");
    const shadow=modalHost.attachShadow({mode:"open"});
    const shade=el("div","",shadow);shade.className="pk-modal-shade";shade.setAttribute("aria-hidden","true");
    const d = dialog = el("dialog", "", shadow);
    d.className = "pk-prompt-collector";
    const style = el("style", "", shadow);
    style.textContent = `
      .pk-prompt-collector{--pk-bg:var(--comfy-menu-bg,#242424);--pk-text:var(--input-text,#eee);--pk-input:var(--comfy-input-bg,#303030);--pk-border:var(--border-color,#555);--pk-muted:var(--descrip-text,#b6b6b6);--pk-primary:#246a9c;--pk-primary-hover:#2b7eb8;--pk-primary-text:#fff;--pk-focus:#64a9d8;--pk-panel:var(--comfy-input-bg,#303030);--pk-error:var(--error-text,#f08080);color-scheme:dark;background:var(--pk-bg);color:var(--pk-text);border:1px solid var(--pk-border);border-radius:12px;position:fixed;inset:0 var(--pk-rail-right,0px) 0 var(--pk-rail-left,0px);width:min(960px,calc(100vw - 24px - var(--pk-rail-left,0px) - var(--pk-rail-right,0px)));max-width:calc(100vw - 24px - var(--pk-rail-left,0px) - var(--pk-rail-right,0px));pointer-events:auto;max-height:90vh;max-height:90dvh;padding:0;box-sizing:border-box;font:14px/1.4 system-ui,sans-serif;overflow:hidden;overflow-wrap:anywhere;container-type:inline-size;margin:auto;}
      .pk-prompt-collector[open]{display:flex;flex-direction:column}
      .pk-modal-shade{position:absolute;inset:0;background:rgba(0,0,0,.55);pointer-events:auto;touch-action:none}
      .pk-prompt-collector:focus{outline:none}
      .pk-prompt-collector,.pk-prompt-collector :is(input,textarea,pre,p,code,.pk-review-text){-webkit-user-select:text;user-select:text}
      .pk-prompt-collector :is(button,summary,select){-webkit-user-select:none;user-select:none}
      .pk-prompt-collector textarea.pk-prepare-report{font:12px/1.45 ui-monospace,SFMono-Regular,Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere;min-height:80px;max-height:300px;overflow:auto;resize:vertical;background:var(--pk-panel);cursor:text}
      .pk-prompt-collector .pk-report-tools{margin:4px 0;justify-content:flex-end}
      .pk-prompt-collector .pk-report-tools button{font-size:12px;padding:4px 8px;min-height:28px}
      .pk-prompt-collector[data-theme=light]{color-scheme:light;--pk-bg:var(--comfy-menu-bg,#fafafa);--pk-text:var(--input-text,#252525);--pk-input:var(--comfy-input-bg,#fff);--pk-border:var(--border-color,#c3c3c3);--pk-muted:var(--descrip-text,#595959);--pk-panel:var(--comfy-input-bg,#f2f2f2);--pk-error:var(--error-text,#a52424);--pk-focus:#246a9c}
      .pk-prompt-collector h2,.pk-prompt-collector h3{font-size:15px;line-height:1.3;font-weight:600;margin:0 0 8px}
      .pk-prompt-collector h4{font-size:14px;line-height:1.3;margin:8px 0;font-weight:600}
      .pk-prompt-collector :is(header,section,article,nav){display:block;margin:0;padding:0}
      .pk-prompt-collector summary{cursor:pointer;font-weight:500;font-size:13px}
      .pk-prompt-collector small{font-size:12px;color:var(--pk-muted)}
      .pk-prompt-collector *, .pk-prompt-collector *::before,.pk-prompt-collector *::after{box-sizing:border-box;min-width:0;max-width:100%}
      .pk-prompt-collector fieldset{min-inline-size:0;margin-inline:0;width:100%}
      .pk-prompt-collector .pk-head,.pk-prompt-collector .pk-actions{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px}
      .pk-prompt-collector .pk-head h2,.pk-prompt-collector .pk-head h3{flex:1 1 160px}
      .pk-prompt-collector .pk-head>span{flex:1 1 180px;overflow-wrap:anywhere}
      .pk-prompt-collector .pk-actions button{flex:1 1 150px;white-space:normal;overflow-wrap:anywhere}
      .pk-prompt-collector label>span{overflow-wrap:anywhere}
      .pk-prompt-collector input:not([type=checkbox]):not([type=radio]),.pk-prompt-collector select,.pk-prompt-collector textarea{width:100%;min-inline-size:0;max-inline-size:100%}
      .pk-prompt-collector input[type=checkbox],.pk-prompt-collector input[type=radio]{flex:none;width:auto}
      .pk-prompt-collector select{text-overflow:ellipsis}
      .pk-prompt-collector pre{white-space:pre-wrap;overflow-wrap:anywhere;word-break:break-word;overflow-x:hidden!important}
      .pk-prompt-collector ul,.pk-prompt-collector .pk-scroll-list{overflow-x:hidden!important}
      .pk-prompt-collector .pk-set-row{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:8px;align-items:center}
      .pk-prompt-collector .pk-set-row label{min-width:0;overflow-wrap:anywhere}
      .pk-prompt-collector .pk-filter-row{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,.8fr) minmax(0,1.1fr) 32px;grid-template-areas:"field operator value remove";gap:6px;align-items:center}
      .pk-prompt-collector .pk-filter-row.pk-filter-no-value{grid-template-columns:minmax(0,1.15fr) minmax(0,.8fr) 32px;grid-template-areas:"field operator remove"}
      .pk-prompt-collector .pk-filter-field{grid-area:field}
      .pk-prompt-collector .pk-filter-operator{grid-area:operator}
      .pk-prompt-collector .pk-filter-value{grid-area:value}
      .pk-prompt-collector .pk-filter-row :is(select,input){margin:0;font-size:13px}
      .pk-prompt-collector .pk-filter-row datalist{display:none!important}
      .pk-prompt-collector button.pk-filter-remove{grid-area:remove;width:32px;min-width:32px;max-width:32px;height:32px;min-height:32px;max-height:32px;display:grid;place-items:center;justify-self:end;margin:0;padding:0;font-size:19px;font-weight:400;line-height:1;background:transparent;border:1px solid var(--pk-border,var(--border-color,#666));color:var(--pk-muted,var(--input-text,#ddd));border-radius:5px}
      .pk-prompt-collector button.pk-filter-remove:not(:disabled):hover{color:var(--error-text,#e77);border-color:var(--error-text,#e77)}
      .pk-prompt-collector .pk-filter-heading h3{font-size:14px;margin:0}
      .pk-prompt-collector .pk-filter-heading button{font-size:12px;padding:5px 8px}
      .pk-prompt-collector .pk-prepare-sources{display:grid;gap:5px;max-height:clamp(180px,40vh,440px);overflow-y:auto;scrollbar-gutter:stable;padding:2px 4px 2px 0}
      .pk-prompt-collector .pk-prepare-source{padding:5px 8px;border-bottom:1px solid var(--pk-border)}
      .pk-prompt-collector .pk-prepare-source label{margin:0;gap:6px}
      .pk-prompt-collector .pk-prepare-source-heading{display:flex;align-items:center;justify-content:space-between;gap:8px}
      .pk-prompt-collector .pk-prepare-source-heading>div{min-width:0;display:grid;gap:1px}
      .pk-prompt-collector .pk-prepare-source-heading small,.pk-prompt-collector .pk-prepare-picker small{font-size:11px;color:var(--pk-muted)}
      .pk-prompt-collector .pk-prepare-source-heading button{flex:none;font-size:12px;padding:4px 8px;min-height:26px}
      .pk-prompt-collector .pk-prepare-picker{display:grid;gap:7px;padding:9px;border:1px solid var(--pk-border);border-radius:6px;background:var(--pk-panel)}
      .pk-prompt-collector .pk-prepare-picker-list{display:grid;gap:4px;max-height:clamp(120px,28vh,260px);overflow-y:auto;scrollbar-gutter:stable;align-content:start}
      .pk-prompt-collector button.pk-prepare-picker-option{display:flex;align-items:center;justify-content:space-between;gap:10px;text-align:left;min-height:30px;padding:5px 8px}
      .pk-prompt-collector .pk-prepare-picker-option span{min-width:0;overflow-wrap:anywhere}
      .pk-prompt-collector .pk-prepare-picker-option small{flex:none;white-space:nowrap}
      .pk-prompt-collector .pk-prepare-usage{padding:6px 0 4px;display:grid;gap:4px}
      .pk-prompt-collector .pk-prepare-share{display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;font-size:12px}
      .pk-prompt-collector .pk-prepare-share strong{font-size:14px;font-variant-numeric:tabular-nums}
      .pk-prompt-collector .pk-prepare-share small{font-size:11px;color:var(--pk-muted)}
      .pk-prompt-collector .pk-prepare-slider-row{display:flex;align-items:center;gap:10px;min-width:0}
      .pk-prompt-collector .pk-prepare-slider-row input.pk-prepare-slider{flex:1 1 auto;min-width:0}
      .pk-prompt-collector .pk-prepare-lock{flex:none;white-space:nowrap;font-size:12px;cursor:pointer}
      .pk-prompt-collector input.pk-prepare-slider[type=range]{width:100%;height:22px;min-height:22px;margin:0;padding:0;border:0;background:transparent;accent-color:var(--pk-focus);cursor:pointer}
      .pk-prompt-collector input.pk-prepare-slider:disabled{cursor:default}
      .pk-prompt-collector .pk-prepare-utilization{height:4px;overflow:hidden;border-radius:3px;background:var(--pk-border)}
      .pk-prompt-collector .pk-prepare-utilization>div{height:100%;background:var(--pk-focus);border-radius:3px;width:0%}
      .pk-prompt-collector .pk-prepare-composition{font-size:13px;font-variant-numeric:tabular-nums;font-weight:600}
      .pk-prompt-collector .pk-word-tags{margin:12px 0 8px;padding:10px;border:1px solid var(--pk-border);border-radius:6px}
      .pk-prompt-collector .pk-word-selected{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0 10px}
      .pk-prompt-collector .pk-word-selected:empty{display:none}
      .pk-prompt-collector .pk-word-chip{display:inline-flex;align-items:center;min-height:28px;max-width:100%;gap:0;border:1px solid var(--pk-border);border-radius:5px;background:var(--pk-input);overflow:hidden;font-size:12px}
      .pk-prompt-collector .pk-word-chip .pk-word-label{padding:4px 7px;overflow-wrap:anywhere}
      .pk-prompt-collector button.pk-word-toggle,.pk-prompt-collector button.pk-word-remove{flex:0 0 28px;width:28px;min-width:28px;height:28px;min-height:28px;padding:0;line-height:1;font-size:17px;display:grid;place-items:center;border:0;border-radius:0;background:transparent}
      .pk-prompt-collector button.pk-word-toggle{border-right:1px solid var(--pk-border);color:#77bd8a;font-weight:600}
      .pk-prompt-collector [data-theme=light] button.pk-word-toggle,.pk-prompt-collector[data-theme=light] button.pk-word-toggle{color:#247c3b}
      .pk-prompt-collector .pk-word-chip[data-polarity=exclude] button.pk-word-toggle{color:var(--pk-error)}
      .pk-prompt-collector button.pk-word-remove{border-left:1px solid var(--pk-border);color:var(--pk-error)}
      .pk-prompt-collector button.pk-word-toggle:not(:disabled):hover,.pk-prompt-collector button.pk-word-remove:not(:disabled):hover{background:var(--pk-panel)}
      .pk-prompt-collector .pk-word-suggestions{display:grid;max-height:180px;overflow:auto;gap:2px;padding:3px;border:1px solid var(--pk-border);border-radius:5px;margin:0 0 6px}
      .pk-prompt-collector button.pk-word-option{display:flex;justify-content:space-between;align-items:center;gap:10px;text-align:left;font-size:13px;min-height:28px;padding:4px 8px;border:1px solid transparent;background:var(--pk-bg);color:var(--pk-text)}
      .pk-prompt-collector button.pk-word-option span:last-child{color:var(--pk-muted);font-variant-numeric:tabular-nums}
      .pk-prompt-collector button.pk-word-option.pk-word-active,.pk-prompt-collector button.pk-word-option:not(:disabled):hover{background:var(--pk-input);border-color:var(--pk-focus)}
      .pk-prompt-collector p.pk-word-hint{font-size:12px;color:var(--pk-muted);margin:5px 0 0}
      @container (max-width:520px){
        .pk-prompt-collector .pk-filter-row,.pk-prompt-collector .pk-filter-row.pk-filter-no-value{grid-template-columns:minmax(0,1fr) 32px;grid-template-areas:"field remove" "operator ." "value ."}
        .pk-prompt-collector .pk-filter-row.pk-filter-no-value{grid-template-areas:"field remove" "operator ."}
      }
      @container (max-width:280px){.pk-prompt-collector .pk-set-row{grid-template-columns:minmax(0,1fr)}}
      .pk-prompt-collector .pk-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,205px),1fr));gap:12px}
      .pk-prompt-collector label{display:flex;flex-direction:column;gap:5px}
      .pk-prompt-collector label[hidden]{display:none!important}
      .pk-prompt-collector :is(input,select,textarea,button){font:inherit;min-width:0;margin:0;color:inherit}
      .pk-prompt-collector button{width:auto;min-height:30px;line-height:1.3;padding:6px 10px;border:1px solid var(--pk-primary);border-radius:5px;background:var(--pk-primary);color:var(--pk-primary-text);white-space:normal;overflow-wrap:anywhere}
      .pk-prompt-collector button:not(:disabled):hover{background:var(--pk-primary-hover)}
      .pk-prompt-collector button.pk-secondary{background:var(--pk-input);border-color:var(--pk-border);color:var(--pk-text)}
      .pk-prompt-collector button.pk-secondary:not(:disabled):hover{background:var(--pk-panel);border-color:var(--pk-focus)}
      .pk-prompt-collector :is(input:not([type=checkbox]):not([type=radio]),select,textarea){padding:6px 8px;border:1px solid var(--pk-border);border-radius:5px;background:var(--pk-input);color:var(--pk-text);min-height:32px;line-height:1.3}
      .pk-prompt-collector input[type=file]{font-size:12px;padding:5px}
      .pk-prompt-collector input[type=file]::file-selector-button{font:inherit;color:inherit;background:var(--pk-panel);border:1px solid var(--pk-border);border-radius:4px;padding:4px 7px;margin-right:8px;cursor:pointer}
      .pk-prompt-collector textarea{resize:vertical;min-height:64px}
      .pk-prompt-collector :is(input[type=checkbox],input[type=radio]){width:15px;height:15px;flex:none;accent-color:var(--pk-primary)}
      .pk-prompt-collector ::placeholder{color:var(--pk-muted);opacity:.85}
      .pk-prompt-collector select option{background:var(--pk-input);color:var(--pk-text)}
      .pk-prompt-collector :is(input,select,textarea):disabled{opacity:.6;cursor:default}
      .pk-prompt-collector fieldset{padding:14px;margin-block:0 14px;border:1px solid var(--pk-border);border-radius:8px}
      .pk-prompt-collector :is(label,.pk-grid,.pk-actions,details){margin-block-end:10px}
      .pk-prompt-collector .pk-grid label,.pk-prompt-collector .pk-scroll-list label{margin-block-end:0}
      .pk-prompt-collector label>span{font-weight:500}
      .pk-prompt-collector :is(pre,article){max-inline-size:100%;overflow-wrap:anywhere}
      .pk-prompt-collector pre{background:var(--pk-panel);padding:10px;border-radius:6px;font-size:12px}
      .pk-prompt-collector input[type=checkbox]{margin:0;vertical-align:middle}
      .pk-prompt-collector legend{font-weight:600;padding-inline:5px}
      .pk-prompt-collector :is(h2,h3){color:inherit}
      .pk-prompt-collector section{margin-bottom:0}
      .pk-prompt-collector :is(button,input,select,textarea,summary):focus-visible{outline:2px solid var(--pk-focus);outline-offset:2px}
      .pk-prompt-collector button{cursor:pointer}.pk-prompt-collector button:disabled{opacity:.45;cursor:default}
      .pk-prompt-collector p{line-height:1.45;margin:10px 0}
      .pk-prompt-collector progress{display:block;width:100%;height:12px;max-width:100%;margin:6px 0;accent-color:var(--pk-primary);border:0}
      .pk-prompt-collector ul{max-height:155px;overflow:auto;margin:8px 0;padding-left:22px}
      .pk-prompt-collector hr{border:0;border-top:1px solid var(--border-color,#666);margin:18px 0}
      .pk-prompt-collector .pk-modal-header{display:flex;align-items:center;justify-content:space-between;gap:8px;margin:0 0 3px}
      .pk-prompt-collector .pk-modal-header h2{font-size:16px;line-height:1.25;font-weight:600;margin:0}
      .pk-prompt-collector .pk-modal-header button{font-size:12px;padding:4px 8px;min-height:28px;flex:none}
      .pk-prompt-collector .pk-modal-actions{display:flex;align-items:center;justify-content:flex-end;gap:5px;flex-wrap:wrap;flex:0 1 auto}
      .pk-prompt-collector .pk-update-controls{display:flex;align-items:center;justify-content:flex-end;gap:5px;flex-wrap:wrap}
      .pk-prompt-collector select.pk-update-branch{width:auto;max-width:160px;min-width:64px;min-height:28px;padding:4px 6px;font-size:12px;flex:none}
      .pk-prompt-collector .pk-update-status{font-size:11px;color:var(--pk-muted);overflow-wrap:anywhere;max-width:200px;line-height:1.25;cursor:help}
      .pk-prompt-collector .pk-update-status[data-state=available]{color:#77bd8a;font-weight:600}
      .pk-prompt-collector[data-theme=light] .pk-update-status[data-state=available]{color:#247c3b}
      .pk-prompt-collector .pk-update-status[data-state=restart_required]{color:var(--pk-error);font-weight:600}
      .pk-prompt-collector button.pk-update-install{background:var(--pk-primary);border-color:var(--pk-primary);color:var(--pk-primary-text)}
      @container (max-width:460px){.pk-prompt-collector .pk-modal-header{flex-wrap:wrap}.pk-prompt-collector .pk-modal-actions{flex:1 1 auto}}
      .pk-prompt-collector .pk-navigation{flex:0 0 auto;background:var(--pk-bg);padding:4px clamp(10px,2vw,16px) 5px;margin:0;border-bottom:1px solid var(--pk-border)}
      .pk-prompt-collector .pk-tab-content{flex:1 1 auto;min-height:0;overflow-y:auto;overflow-x:hidden;overscroll-behavior:contain;scrollbar-gutter:stable;padding:8px clamp(10px,2vw,16px) 12px}
      .pk-prompt-collector .pk-tabs{display:flex;gap:3px;border-bottom:1px solid var(--pk-border);margin:0;padding:0}
      .pk-prompt-collector .pk-job-strip{display:grid;gap:5px;padding:4px 0 0}
      .pk-prompt-collector .pk-job-strip:not(:has(.pk-rewrite-toolbar:not([hidden]))){display:none}
      .pk-prompt-collector .pk-job-strip .pk-rewrite-toolbar{font-size:12px;padding:5px 8px}
      .pk-prompt-collector .pk-job-strip button{font-size:12px;padding:5px 8px}
      .pk-prompt-collector .pk-rewrite-toolbar{display:grid;grid-template-columns:minmax(0,1fr) auto;align-items:center;gap:8px;padding:8px;border:1px solid var(--border-color,#666);border-radius:6px}
      .pk-prompt-collector .pk-rewrite-toolbar progress{display:block;height:8px;margin-top:5px}
      .pk-prompt-collector button.pk-rewrite-stop{background:transparent;border-color:var(--error-text,#d77);color:var(--error-text,#d77);font-weight:600;white-space:normal}
      @container (max-width:360px){.pk-prompt-collector .pk-rewrite-toolbar{grid-template-columns:minmax(0,1fr)}}

      .pk-prompt-collector .pk-tabs button{border:1px solid transparent;border-radius:5px 5px 0 0;background:transparent;flex:1 1 0;padding:5px 4px;min-height:30px;font-size:12px;line-height:1.25;white-space:normal;overflow-wrap:anywhere;margin-bottom:-1px;opacity:.72}
      .pk-prompt-collector .pk-tabs button[aria-selected=true]{background:var(--pk-primary);color:var(--pk-primary-text);border-color:var(--pk-primary);opacity:1;font-weight:600}
      .pk-prompt-collector .pk-tabs button:not([aria-selected=true]){color:inherit}
      @container (max-width:340px){.pk-prompt-collector .pk-tabs{flex-wrap:wrap}.pk-prompt-collector .pk-tabs button{flex:1 1 28%}}
      .pk-prompt-collector .pk-review-controls{margin:0 0 8px;padding:8px 10px;border:1px solid var(--pk-border);border-radius:7px}
      .pk-prompt-collector .pk-review-controls>summary{font-size:13px;font-weight:600;margin:0;cursor:pointer;overflow-wrap:anywhere}
      .pk-prompt-collector .pk-review-controls[open]>summary{margin-bottom:8px}
      .pk-prompt-collector .pk-review-controls .pk-head h3{font-size:14px;margin:0}
      .pk-prompt-collector .pk-review-controls .pk-head button,.pk-prompt-collector .pk-review-results button{font-size:12px;padding:5px 8px}
      .pk-prompt-collector .pk-review-sets{max-height:clamp(72px,19vh,150px);overflow-y:auto;overflow-x:hidden;scrollbar-gutter:stable;display:grid;gap:4px;align-content:start;padding:4px 2px}
      .pk-prompt-collector .pk-review-sets label{margin:0;font-size:13px;flex-direction:row;align-items:center}
      .pk-prompt-collector .pk-review-sets label>span{font-weight:400}
      .pk-prompt-collector .pk-review-browser{border:1px solid var(--pk-border);border-radius:8px;overflow:hidden}
      .pk-prompt-collector .pk-review-pager{display:grid;grid-template-columns:auto minmax(0,1fr) auto;align-items:center;gap:8px;padding:7px 9px;background:var(--comfy-menu-bg,var(--pk-bg));border-bottom:1px solid var(--pk-border)}
      .pk-prompt-collector .pk-review-pager button{font-size:12px;min-height:30px;padding:5px 10px;white-space:normal}
      .pk-prompt-collector .pk-review-page{font-size:12px;text-align:center;line-height:1.35;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
      .pk-prompt-collector .pk-review-results{height:clamp(140px,46vh,520px);overflow-y:auto;overflow-x:hidden;overscroll-behavior-y:contain;scrollbar-gutter:stable;display:grid;align-content:start;gap:8px;padding:9px}
      .pk-prompt-collector .pk-review-results:focus-visible{outline:2px solid var(--pk-focus);outline-offset:-2px}
      .pk-prompt-collector .pk-review-card{margin:0;padding:10px;border:1px solid var(--pk-border);border-radius:6px;box-shadow:none;background:var(--pk-panel,var(--comfy-menu-bg))}
      .pk-prompt-collector .pk-review-card .pk-head{gap:5px}
      .pk-prompt-collector .pk-review-card .pk-review-meta{font-size:12px;opacity:.78;margin:6px 0}
      .pk-prompt-collector .pk-review-card .pk-review-text{white-space:pre-wrap;overflow-wrap:anywhere;user-select:text;margin:6px 0 8px}
      .pk-prompt-collector .pk-review-card details{margin:0}
      .pk-prompt-collector .pk-review-card details>summary{font-size:12px}
      .pk-prompt-collector .pk-review-lightbox{box-sizing:border-box;position:fixed;inset:0;margin:auto;width:min(960px,calc(100vw - 28px));height:calc(100vh - 28px);height:calc(100dvh - 28px);max-width:calc(100vw - 28px);max-height:calc(100vh - 28px);max-height:calc(100dvh - 28px);padding:0;overflow:hidden;overscroll-behavior:contain;pointer-events:auto;background:var(--pk-bg);color:var(--pk-text);border:1px solid var(--pk-border);border-radius:10px;color-scheme:inherit}
      .pk-prompt-collector .pk-review-lightbox::backdrop{background:rgba(0,0,0,.78)}
      .pk-prompt-collector .pk-review-lightbox-body{box-sizing:border-box;width:100%;height:100%;min-width:0;min-height:0;padding:10px;display:grid;grid-template-columns:minmax(0,1fr);grid-template-rows:auto minmax(0,1fr) minmax(0,26%) auto;gap:8px;overflow:hidden}
      .pk-prompt-collector .pk-review-lightbox-controls,.pk-prompt-collector .pk-review-lightbox-head{grid-area:4/1;display:grid;grid-template-columns:minmax(0,1fr) auto minmax(0,1fr);align-items:center;gap:8px;background:var(--pk-bg);padding:6px 0 0;border-top:1px solid var(--pk-border)}
      .pk-prompt-collector :is(.pk-review-lightbox-controls,.pk-review-lightbox-head) button:first-child{justify-self:start}
      .pk-prompt-collector :is(.pk-review-lightbox-controls,.pk-review-lightbox-head) button:last-child{justify-self:end}
      .pk-prompt-collector :is(.pk-review-lightbox-controls,.pk-review-lightbox-head) button{font-size:12px;min-height:28px;padding:4px 8px}
      .pk-prompt-collector .pk-review-lightbox-status{color:var(--pk-muted);font-size:12px;margin:0;min-width:0;overflow-wrap:anywhere}
      .pk-prompt-collector .pk-review-lightbox-body>.pk-review-lightbox-status:first-of-type{grid-area:1/1;max-height:3em;overflow:auto}
      .pk-prompt-collector .pk-review-lightbox-body>.pk-review-lightbox-status:nth-of-type(2){grid-area:2/1;align-self:center;justify-self:center;z-index:1;max-width:100%;padding:8px;text-align:center;pointer-events:none}
      .pk-prompt-collector .pk-review-lightbox-media{grid-area:2/1;display:grid;grid-template-columns:minmax(0,1fr);grid-template-rows:minmax(0,1fr) auto;justify-items:center;gap:6px;min-width:0;min-height:0;overflow:hidden}
      .pk-prompt-collector .pk-review-lightbox-image-link{grid-area:1/1;display:grid;place-items:center;width:100%;height:100%;min-width:0;min-height:0;cursor:zoom-in}
      .pk-prompt-collector .pk-review-lightbox-image-link[hidden]{display:none}
      .pk-prompt-collector .pk-review-lightbox-image-link img{display:block;max-width:100%;max-height:100%;width:auto;height:auto;object-fit:contain;border-radius:5px}
      .pk-prompt-collector .pk-review-lightbox-source{grid-area:2/1;font-size:12px;color:var(--pk-focus)}
      .pk-prompt-collector .pk-review-lightbox-prompt{grid-area:3/1;border-top:1px solid var(--pk-border);padding:8px 0 0;min-width:0;min-height:0;overflow:auto;overscroll-behavior:contain}
      .pk-prompt-collector .pk-review-lightbox-prompt .pk-review-text{white-space:pre-wrap;overflow-wrap:anywhere;user-select:text;cursor:text;margin:6px 0;max-height:none;overflow:visible}
      .pk-prompt-collector .pk-review-lightbox-note{font-size:11px;color:var(--pk-muted);margin:0}
      @container (max-width:280px){.pk-prompt-collector .pk-review-pager{grid-template-columns:1fr 1fr}.pk-prompt-collector .pk-review-page{grid-row:1;grid-column:1/-1}}
      @media (max-height:550px){.pk-prompt-collector .pk-review-results{height:clamp(100px,36vh,240px)}}
      .pk-prompt-collector .pk-tabs button:not([aria-selected=true]):not(:disabled):hover{opacity:1;background:var(--pk-input)}
      .pk-prompt-collector .pk-tabs button[aria-selected=true]:not(:disabled):hover{opacity:1;background:var(--pk-primary-hover)}
      .pk-prompt-collector button.pk-filter-remove:not(:disabled):hover{background:transparent}
      .pk-prompt-collector button.pk-rewrite-stop:not(:disabled):hover{background:transparent;border-color:var(--pk-error);color:var(--pk-error)}
      .pk-prompt-collector [hidden]{display:none!important}
    `;
    // Resolve the actual ComfyUI theme before applying native-control styling.
    const probe=el("span","",shadow);
    probe.style.cssText="position:absolute;visibility:hidden;pointer-events:none;background-color:var(--comfy-menu-bg,var(--bg-color,transparent))";
    const color=getComputedStyle(probe).backgroundColor.match(/[\\d.]+/g);
    probe.remove();
    if(color&&color.length>=3&&(color.length<4||Number(color[3])>0)){const [r,g,b]=color.map(Number);d.dataset.theme=(r*.299+g*.587+b*.114)>140?"light":"dark";}
    else d.dataset.theme=matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light";
    d.setAttribute("aria-label","Plato Keys Dataset Manager");
    const navigation=el("div","",d);navigation.className="pk-navigation";
    const header = el("header", "", navigation); header.className = "pk-modal-header";
    el("h2", "Plato Keys — Dataset Manager", header);
    const headerActions=el("div","",header);headerActions.className="pk-modal-actions";
    const updater=createUpdater(headerActions,{el,request});
    const close = el("button", "Close", headerActions); close.className="pk-secondary";close.onclick = () => d.close();
    const tabs = el("div", "", navigation); tabs.className = "pk-tabs";
    tabs.setAttribute("role","tablist"); tabs.setAttribute("aria-label","Dataset Manager");
    const buttons={}, panels={}, tabNames=["collect","process","review","prepare","calibrate"];
    for(const name of tabNames){
        const button=buttons[name]=el("button",name[0].toUpperCase()+name.slice(1),tabs);
        button.type="button";button.id="pk-tab-"+name;button.setAttribute("role","tab");
        button.setAttribute("aria-controls","pk-panel-"+name);
    }
    // Keep navigation and active job controls outside the clipped scrolling body.
    const jobs=el("div","",navigation);jobs.className="pk-job-strip";
    const rewriteToolbar=el("div","",jobs);rewriteToolbar.className="pk-rewrite-toolbar";rewriteToolbar.hidden=true;
    const calibrationToolbar=el("div","",jobs);calibrationToolbar.className="pk-rewrite-toolbar";calibrationToolbar.hidden=true;
    const content=el("div","",d);content.className="pk-tab-content";
    const scrollPositions=Object.create(null);
    let displayedTab=null;
    for(const name of tabNames){
        const panel=panels[name]=el("section","",content);
        panel.id="pk-panel-"+name;panel.setAttribute("role","tabpanel");
        panel.setAttribute("aria-labelledby","pk-tab-"+name);panel.hidden=true;
    }
    tip(buttons.collect, "Gather prompts from external sources into the permanent library.");
    tip(buttons.process, "Clean, deduplicate and analyze saved prompts without modifying originals.");
    tip(buttons.prepare, "Select a reproducible calibration-ready dataset with a fixed validation split.");
    const collectPanel=panels.collect, processPanel=panels.process;
    const processor=createProcessPanel(processPanel,{el,field,request,rewriteToolbar,onLibraryChanged:()=>loadSets()});
    const preparer=createPreparePanel(panels.prepare,{el,field,request});
    const reviewer=createReview(panels.review,{el,field,request});
    const calibrator=createCalibrate(panels.calibrate,{el,field,request,toolbar:calibrationToolbar});
    tip(buttons.calibrate,"Fit and export Plato Keys without a workflow node.");
    tip(buttons.review,"Browse saved prompts, including incomplete rewrite results, without editing them.");
    function tab(which,focus=false){
        if(displayedTab!==null)scrollPositions[displayedTab]=content.scrollTop;
        displayedTab=which;
        session.activeTab=which;
        for(const name of tabNames){
            const active=name===which;
            panels[name].hidden=!active;
            buttons[name].setAttribute("aria-selected",String(active));
            buttons[name].tabIndex=active?0:-1;
        }
        content.scrollTop=scrollPositions[which]||0;
        if(focus)buttons[which].focus({preventScroll:true});
        if(which==="process")processor.refresh();
        if(which==="prepare")preparer.refresh();
        if(which==="review")reviewer.refresh();
        if(which==="calibrate")calibrator.refresh();
        if(which==="collect")queueMicrotask(()=>{if(!closed)loadSets();});
    }
    for(const name of tabNames){
        buttons[name].onclick=()=>tab(name);
        buttons[name].onkeydown=event=>{
            const i=tabNames.indexOf(name);
            let next;
            if(event.key==="ArrowRight")next=tabNames[(i+1)%tabNames.length];
            if(event.key==="ArrowLeft")next=tabNames[(i+tabNames.length-1)%tabNames.length];
            if(event.key==="Home")next=tabNames[0];
            if(event.key==="End")next=tabNames[tabNames.length-1];
            if(next){event.preventDefault();tab(next,true);}
        };
    }
    tab(tabNames.includes(session.activeTab)?session.activeTab:"collect");
    const provider = field(collectPanel, "Collection source", "select", session.provider, ["Civitai", "Hugging Face"]);
    const civPanel = el("section", "", collectPanel);
    el("p", "Collect unique public generation prompts from Civitai. No images are downloaded.", civPanel);
    const grid = el("div", "", civPanel); grid.className = "pk-grid";
    const name = field(grid, "Set name", "input", session.name);
    name.maxLength = 80;
    const host = field(grid, "Source", "select", session.host, ["civitai.red", "civitai.com"]);
    const modelSelect = field(grid, "Base model", "select", "");
    const modelSelectWrap = modelSelect.parentElement;
    modelSelectWrap.hidden = true;
    const model = field(grid, "Base model (manual)", "input", session.model);
    fieldTip(model, help["Base model"]);
    model.maxLength = 100;
    const modelStatus = el("small", "", model.parentElement);
    modelStatus.setAttribute("role", "status");
    let modelRequestVersion = 0;
    modelSelect.onchange = () => {
        if (modelSelect.value) model.value = modelSelect.value;
        model.parentElement.hidden = Boolean(modelSelect.value);
        modelStatus.textContent = "";
        remember();
    };
    async function loadBaseModels() {
        const version = ++modelRequestVersion;
        modelSelectWrap.hidden = true;
        model.parentElement.hidden = false;
        modelStatus.textContent = "Loading Civitai base models…";
        try {
            const result = await request("/collector/base_models?host=" + encodeURIComponent(host.value));
            if (closed || version !== modelRequestVersion) return;
            if (!Array.isArray(result.models) || !result.models.length) throw new Error("Empty model list.");
            modelSelect.replaceChildren();
            for (const value of result.models) {
                const option = el("option", value, modelSelect); option.value = value;
            }
            const manual = el("option", "Other / enter manually", modelSelect); manual.value = "";
            modelSelect.value = result.models.includes(model.value) ? model.value : "";
            modelSelectWrap.hidden = false;
            model.parentElement.hidden = Boolean(modelSelect.value);
            modelStatus.textContent = "";
        } catch (error) {
            if (closed || version !== modelRequestVersion) return;
            modelStatus.textContent = "Model list unavailable; enter the Civitai identifier manually.";
        }
    }
    const count = field(grid, "Unique prompt target", "input", session.count);
    count.type = "number"; count.min = 1; count.max = 10000; count.step = 1;
    fieldTip(count, help["Unique prompt target"] + " Civitai allows up to 10,000 prompts per collection.");
    const sort = field(grid, "Sort", "select", session.sort, ["Most Reactions", "Most Collected", "Most Comments", "Newest", "Random"]);
    const period = field(grid, "Period", "select", session.period, ["AllTime", "Year", "Month", "Week", "Day"]);
    const searchTerm = field(civPanel, "Search term (optional)", "input", session.searchTerm);
    searchTerm.maxLength = 200;
    searchTerm.placeholder = "e.g. watercolor, red car, mountain landscape";
    const ratingGroup = el("fieldset", "", civPanel);
    ratingGroup.style.cssText = "margin:12px 0;border:1px solid var(--border-color,#666);border-radius:5px;padding:10px";
    el("legend", "Content ratings", ratingGroup);
    const ratingRow = el("div", "", ratingGroup);
    ratingRow.style.cssText = "display:flex;flex-wrap:wrap;gap:12px;align-items:center";
    const ratings = [["PG", 1], ["PG-13", 2], ["R", 4], ["X", 8], ["XXX", 16]].map(([label, bit]) => {
        const wrap = el("label", "", ratingRow);
        wrap.style.cssText = "display:flex;flex-direction:row;align-items:center;gap:4px";
        const input = el("input", "", wrap);
        input.type = "checkbox";
        input.checked = Boolean(session.ratings & bit);
        input.value = String(bit);
        el("span", label, wrap);
        return fieldTip(input, help[label]);
    });
    const key = field(civPanel, "Civitai API key", "input", session.key);
    key.type = "password"; key.autocomplete = "off"; key.placeholder = "Enter new key";
    const keyActions = el("div", "", civPanel); keyActions.className = "pk-actions";
    const saveKey = el("button", "Save API key", keyActions);
    const clearKey = el("button", "Clear saved API key", keyActions);
    const keyStatus = el("p", "Checking saved credential…", civPanel);
    keyStatus.setAttribute("role", "status");
    let credentialBusy = false, collectionRunning = false;
    function showCredential(info) {
        key.placeholder = info.saved ? "Saved on server — enter to replace" :
            info.environment ? "Using server environment key" : "Enter new key";
        keyStatus.textContent = info.saved ? "API key saved on server. Leave blank to reuse." :
            info.environment ? "Using CIVITAI_API_KEY from server environment." : "No saved API key.";
    }
    async function loadCredential() {
        try { const info = await request("/collector/credential"); if (!closed && !credentialBusy) showCredential(info); }
        catch (error) { if (!closed) keyStatus.textContent = error.message; }
    }
    function lockCredential() {
        key.disabled = saveKey.disabled = clearKey.disabled = credentialBusy || busy || collectionRunning;
        if (credentialBusy) start.disabled = true;
    }
    async function updateCredential(action) {
        if (credentialBusy || busy || collectionRunning) return;
        if (action === "save" && !key.value.trim()) { keyStatus.textContent = "Enter an API key first."; return; }
        credentialBusy = true; lockCredential();
        try {
            const data = {action};
            if (action === "save") data.api_key = key.value;
            const info = await request("/collector/credential", data);
            key.value = ""; session.key = "";
            if (!closed) showCredential(info);
        } catch (error) {
            if (!closed) keyStatus.textContent = error.message;
        } finally {
            credentialBusy = false;
            if (!closed) { lockCredential(); start.disabled = busy || collectionRunning; }
        }
    }
    saveKey.onclick = () => updateCredential("save");
    clearKey.onclick = () => updateCredential("clear");
    el("p", "Only ratings permitted by Civitai and your account are returned. Use a trusted connection or HTTPS when accessing ComfyUI remotely.", civPanel);
    const hfPanel = el("section", "", collectPanel);
    el("p", "Stream public text datasets into the shared prompt library. No Hugging Face API key required.", hfPanel);
    const hfGrid = el("div", "", hfPanel); hfGrid.className = "pk-grid";
    const hfName = field(hfGrid, "Set name", "input", session.hfName); hfName.maxLength = 80;
    const hfDataset = field(hfGrid, "Hugging Face dataset", "select", "");
    let sourceLabels = {};
    const hfSources = request("/collector/hf_sources").then(sources => {
        sourceLabels = sources;
        for (const [id, source] of Object.entries(sources)) {
            const option = el("option", source.label, hfDataset); option.value = id; tip(option, source.repo);
        }
        hfDataset.value = session.hfDataset;
    }).catch(error => { status.textContent = error.message; });
    const hfFields = {};
    for (const [id, label, min, max] of [
        ["hfCount", "Unique prompt target", 1, 50000], ["hfSeed", "Shuffle seed", 0, 2147483647],
        ["hfOffset", "Stream offset", 0, 5000000], ["hfMin", "Minimum characters", 1, 32000],
        ["hfMax", "Maximum characters", 1, 32000],
    ]) {
        const input = field(hfGrid, label, "input", session[id]);
        if (id === "hfCount") fieldTip(input, help[label] + " Hugging Face allows up to 50,000 prompts per import.");
        input.type = "number"; input.min = min; input.max = max; input.step = 1;
        hfFields[id] = input;
    }
    const next = el("button", "Use last completed offset", hfPanel);
    next.disabled = true;
    let nextOffset = null;
    let lastImportDataset = null, lastImportSeed = null;
    next.onclick = () => {
        if (nextOffset !== null && hfDataset.value === lastImportDataset &&
            Number(hfFields.hfSeed.value) === lastImportSeed) {
            hfFields.hfOffset.value = String(nextOffset); remember();
        }
    };
    el("p", "Use the same dataset and seed with the returned next offset to continue a stream. Upstream dataset changes may alter ordering.", hfPanel);
    function showProvider() {
        civPanel.hidden = provider.value !== "Civitai";
        hfPanel.hidden = provider.value !== "Hugging Face";
    }
    provider.onchange = () => { showProvider(); remember(); actionStatus.textContent = ""; render(lastState); };
    hfDataset.onchange = () => {
        if (sourceLabels[hfDataset.value]) hfName.value = sourceLabels[hfDataset.value].label;
        hfFields.hfOffset.value = "0";
        remember();
    };
    showProvider();
    const actions = el("div", "", collectPanel); actions.className = "pk-actions";
    const start = el("button", "Collect and save", actions);
    const stop = el("button", "Cancel collection", actions); stop.disabled = true;
    const progress = el("progress", "", collectPanel); progress.max = 1; progress.value = 0;
    const status = el("p", "Checking collector…", collectPanel); status.setAttribute("role", "status");
    const actionStatus = el("p", "", collectPanel); actionStatus.setAttribute("role", "alert");
    actionStatus.style.cssText = "color:var(--error-text,#f08080);white-space:pre-wrap";
    el("hr", "", collectPanel);
    const setsHeader = el("div", "", collectPanel); setsHeader.className = "pk-head";
    el("h3", "Saved prompt sets", setsHeader);
    const refresh = el("button", "Refresh", setsHeader);
    const librarySummary = el("p", "", collectPanel);
    const list = el("ul", "", collectPanel);
    list.style.cssText = "list-style:none;padding-left:0;max-height:240px";
    const setStatus = el("p", "", collectPanel); setStatus.setAttribute("role","status");
    let deletingSet = false;
    el("p", "Choose a saved set in the calibration node’s prompt_set dropdown. Refresh that dropdown after collecting.", collectPanel);

    let closed = false, busy = false, polling = false, lastCompleted;
    let lastState = {status:"idle"}, actionVersion = 0;
    const inputs = [provider, name, host, modelSelect, model, count, sort, period, searchTerm, ...ratings, key, hfName, hfDataset, ...Object.values(hfFields)];
    const readRatings = () => ratings.reduce((mask, input) => input.checked ? mask | Number(input.value) : mask, 0);
    function remember() {
        Object.assign(session, {
            name: name.value, host: host.value, model: model.value, count: count.value,
            sort: sort.value, period: period.value, ratings: readRatings(), key: key.value, searchTerm: searchTerm.value,
            provider: provider.value, hfName: hfName.value, hfDataset: hfDataset.value || session.hfDataset,
            ...Object.fromEntries(Object.entries(hfFields).map(([k,v]) => [k,v.value])),
        });
    }
    for (const input of inputs) {
        input.addEventListener("input", remember);
        input.addEventListener("change", remember);
    }
    function render(state) {
        lastState = state;
        const running = state.status === "running";
        collectionRunning = running;
        start.disabled = running || busy || credentialBusy;
        stop.disabled = !running || busy;
        inputs.forEach(input => input.disabled = running || busy);
        lockCredential();
        next.disabled = running || busy || nextOffset === null || hfDataset.value !== lastImportDataset || Number(hfFields.hfSeed.value) !== lastImportSeed;
        const selectedProvider = provider.value === "Hugging Face" ? "huggingface" : "civitai";
        const relevant = running || state.provider === selectedProvider;
        progress.max = relevant ? Math.max(1, state.target || 0) : 1;
        progress.value = relevant ? state.collected || 0 : 0;
        const providerLabel = state.provider === "huggingface" ? "Hugging Face" : "Civitai";
        status.textContent = state.status === "idle" || !relevant ? "Ready — " + provider.value :
            providerLabel + " · " + (state.name || "") + (state.search_term ? " · search: " + state.search_term : "") + " — " + state.status + ": " + (state.collected || 0) +
            "/" + (state.target || 0) + " unique prompts; " + (state.scanned || 0) +
            (state.provider === "huggingface" ? " rows scanned; next offset " + (state.next_offset || 0) + ". " : " images scanned. ") + (state.message || "");
    }

    async function loadSets() {
        try {
            const data = await request("/sets");
            if (closed) return;
            list.replaceChildren();
            const stats = data.library;
            if (stats) librarySummary.textContent = stats.prompts.toLocaleString() + " unique prompt texts · " +
                stats.datasets.toLocaleString() + " sets · " + stats.memberships.toLocaleString() + " memberships" +
                (stats.migration_errors?.length ? " · " + stats.migration_errors.length + " legacy imports need attention" : "");
            if (!data.sets.length) el("li", "No saved sets yet.", list);
            for (const set of data.sets) {
                const row = el("li", "", list);
                row.className="pk-set-row"; row.style.padding="5px 0";
                const label = el("span", set.name + " — " + set.count.toLocaleString() + " prompts"+(set.incomplete?" · "+set.rewrite_status+" ("+set.count+"/"+set.rewrite_total+" saved; resume in Process)":""), row);
                label.style.cssText = "min-width:0;overflow-wrap:anywhere";
                const remove = el("button", "Delete", row);
                remove.type = "button";
                remove.dataset.activeRewrite=String(["queued","running","saving"].includes(set.rewrite_status));
                remove.disabled = deletingSet || remove.dataset.activeRewrite==="true";
                remove.style.cssText = "flex-shrink:0;color:var(--error-text,#f08080)";
                remove.setAttribute("aria-label", "Delete " + set.name);
                tip(remove, "Delete this set and prompt texts not used by any other saved set. Shared prompts and other datasets remain intact.");
                remove.onclick = async () => {
                    if (deletingSet) return;
                    if (!confirm("Delete \"" + set.name + "\" (" + set.count + " prompts)?\n\nPrompts used by other sets will be kept. Workflows selecting this set will need a new selection. This cannot be undone in the Dataset Manager.")) return;
                    deletingSet = true;
                    list.querySelectorAll("button").forEach(button => button.disabled = true);
                    setStatus.textContent = "Deleting " + set.name + "…";
                    try {
                        const result = await request("/sets/delete", {name:set.name,confirm:true});
                        setStatus.textContent = "Deleted " + result.name + " · " +
                            result.unique_prompts_removed.toLocaleString() + " unshared prompt texts removed; " +
                            result.unique_prompts_retained.toLocaleString() + " shared prompt texts retained.";
                        await loadSets();
                        await poll();
                    } catch (error) {
                        setStatus.textContent = "Delete failed: " + error.message;
                    } finally {
                        deletingSet = false;
                        list.querySelectorAll("button").forEach(button => button.disabled = button.dataset.activeRewrite==="true");
                    }
                };
            }
            processor.updateSets(data.sets);
            preparer.updateSets(data.sets);
            reviewer.updateSets(data.sets);
        } catch (error) {
            if (!closed) { list.replaceChildren(); el("li", error.message, list); }
        }
    }
    async function poll() {
        if (closed || polling || busy) return;
        polling = true;
        const version = actionVersion;
        try {
            const state = await request("/collector/status");
            if (closed || busy || version !== actionVersion) return;
            render(state);
            if (state.status === "complete" && state.provider === "huggingface") {
                nextOffset = state.next_offset;
                lastImportDataset = state.dataset;
                lastImportSeed = state.seed;
                render(state);
            }
            if (state.status === "complete" && state.id !== lastCompleted) {
                lastCompleted = state.id;
                await loadSets();
            }
        } catch (error) {
            if (!closed && !busy && version === actionVersion) status.textContent = "Status unavailable: " + error.message;
        } finally { polling = false; }
    }
    start.onclick = async () => {
        if (busy || credentialBusy || collectionRunning) return;
        remember();
        actionVersion++;
        actionStatus.textContent = "";
        if (provider.value === "Hugging Face") {
            await hfSources;
            if (busy) return;
            if (!hfDataset.value) { actionStatus.textContent = "No Hugging Face datasets available."; return; }
            if (!Object.values(hfFields).every(input => input.value !== "" && input.checkValidity())) {
                actionStatus.textContent = "Check the Hugging Face numeric settings."; return;
            }
            busy = true; start.disabled = true; stop.disabled = true;
            try {
                const state = await request("/collector/hf_start", {
                    name: hfName.value, dataset: hfDataset.value, count: Number(hfFields.hfCount.value),
                    seed: Number(hfFields.hfSeed.value), offset: Number(hfFields.hfOffset.value),
                    min_chars: Number(hfFields.hfMin.value), max_chars: Number(hfFields.hfMax.value),
                });
                lastImportDataset = hfDataset.value;
                lastImportSeed = Number(hfFields.hfSeed.value);
                nextOffset = null;
                busy = false; render(state);
            } catch (error) { busy = false; start.disabled = false; actionStatus.textContent = "Hugging Face import not started: " + error.message; }
            return;
        }
        const ratingMask = session.ratings;
        if (!ratingMask) { actionStatus.textContent = "Select at least one content rating."; return; }
        if (!count.value || !count.checkValidity()) { actionStatus.textContent = "Enter a prompt target between 1 and 10,000."; return; }
        busy = true; start.disabled = true; stop.disabled = true;
        try {
            const state = await request("/collector/start", {
                name: name.value, host: host.value, base_model: model.value,
                count: Number(count.value), sort: sort.value, period: period.value, ratings: ratingMask, api_key: key.value,
                search_term: searchTerm.value.trim(),
            });
            key.value = ""; session.key = "";
            busy = false;
            render(state);
            loadCredential();
        } catch (error) {
            busy = false; start.disabled = false;
            actionStatus.textContent = "Civitai collection not started: " + error.message;
        }
    };
    stop.onclick = async () => {
        actionVersion++;
        actionStatus.textContent = "";
        busy = true; stop.disabled = true;
        try {
            const state = await request("/collector/cancel", {});
            busy = false; render(state);
        } catch (error) {
            busy = false; stop.disabled = false; actionStatus.textContent = "Cancellation failed: " + error.message;
        }
    };
    refresh.onclick = loadSets;
    const interaction=installModalInteraction(modalHost,d,shade);
    d.addEventListener("close", () => {
        closed = true;
        clearInterval(timer);
        updater.close();
        processor.close();
        preparer.close();
        reviewer.close();
        calibrator.close();
        remember();
        key.value = "";
        modalHost.remove();
        interaction.dispose();
        if (dialog === d) dialog = null;
    }, {once:true});
    d.show();
    interaction.focus();
    const timer = setInterval(poll, 1000);
    updater.start();
    host.addEventListener("change", loadBaseModels);
    loadBaseModels(); loadSets(); loadCredential(); poll();
}

app.registerExtension({
    name: "PlatoKeys.PromptCollector",
    commands: [{id: "platoKeys.datasetManager.open", label: "Dataset Manager", function: () => toggleCollector()}],
    menuCommands: [{path: ["Plato Keys"], commands: ["platoKeys.datasetManager.open"]}],
    async setup(appInstance) {
        appInstance.extensionManager.registerSidebarTab({
            id: "plato-keys-dataset-manager", icon: "pi pi-database",
            title: "Dataset Manager", tooltip: "Plato Keys Dataset Manager", type: "custom",
            // Current ComfyUI consumes the toggle when this returns true.
            // Do not activate a sidebar panel or disturb the currently open sidebar.
            onToggle: () => {
                toggleCollector();
                return true;
            },
            // Required for custom-tab registration. Older frontends without
            // onToggle still open the modal on first activation.
            render: host => {
                host.replaceChildren();
                // Legacy sidebar activation: close it through its own toggle
                // command before opening the modal, where the command exists.
                queueMicrotask(() => {
                    if (!host.isConnected) return;
                    appInstance.extensionManager.command?.execute?.(
                        "Workspace.ToggleSidebarTab.plato-keys-dataset-manager"
                    );
                    toggleCollector();
                });
            },
        });
    },
});
