import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { openPromptImageViewer } from "./prompt_set_image_viewer.js?v=8";

const fields = ["prompt_set", "position", "order", "start", "end", "boundary", "stride", "seed"];
const nodes = new Set();
let timer = null;

function selection(node) {
    const data = {};
    for (const name of fields) {
        const widget = node.widgets?.find(w => w.name === name);
        if (!widget) return null;
        data[name] = name === "prompt_set" || name === "order" || name === "boundary"
            ? widget.value : Number(widget.value);
    }
    return data;
}
async function request(path, data, signal) {
    const response = await api.fetchApi("/pk_calibrator" + path, {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify(data), signal
    });
    const body = await response.json();
    if (!response.ok) throw Error(body.error || "Request failed");
    return body;
}

function attach(node) {
    const preview = node.widgets?.find(w => w.name === "prompt_preview");
    const token = node.widgets?.find(w => w.name === "edit_token");
    const position = node.widgets?.find(w => w.name === "position");
    if (!preview || !token || !position || node._pkPromptEditor) return;
    const state = { key: null, revision: 0, controller: null, removed: false,
        current: null, edits: new Map(), pending: null, viewer: null, status: "" };
    node._pkPromptEditor = state;

    // The current ComfyUI frontend separates workflow serialization (widget.serialize)
    // from execution inputs (widget.options.serialize). Keep the latter enabled.
    preview.serialize = token.serialize = false;
    preview.options = {...preview.options, serialize: true};
    token.options = {...token.options, serialize: true};
    function assign(widget, value) {
        widget.value = value;
        if (widget.inputEl && widget.inputEl.value !== value) widget.inputEl.value = value;
    }
    function capture() {
        if (!state.current) return;
        const value = String(preview.inputEl?.value ?? preview.value ?? "");
        if (value === state.current.original) state.edits.delete(state.current.editKey);
        else state.edits.set(state.current.editKey, value);
    }
    function mark(message = state.status, loading = false) {
        const edited = state.current && state.edits.has(state.current.editKey);
        const label = "Reset prompt" + (edited ? " · Edited" : "") + (message ? " · " + message : "");
        if (reset.name !== label) { reset.name = label; node.setDirtyCanvas?.(true, true); }
        state.status = message;
        if (preview.inputEl) {
            preview.inputEl.readOnly = loading;
            preview.inputEl.placeholder = message || "Edit the current prompt here";
        }
        state.viewer?.refresh();
    }
    function resetPrompt() {
        if (!state.current) { void sync(true); return; }
        state.edits.delete(state.current.editKey);
        assign(preview, state.current.original);
        mark();
    }
    const reset = node.addWidget("button", "Reset prompt", null, resetPrompt, {serialize:false});
    node.addWidget("button", "Previous prompt", null, () => move(-1), {serialize:false});
    node.addWidget("button", "Next prompt", null, () => move(1), {serialize:false});
    node.addWidget("button", "View original image", null, () => {
        if (state.viewer) return;
        state.viewer = openPromptImageViewer({
            get: () => {
                if (!state.current) return null;
                const row = state.current;
                return {dataset:row.dataset,index:row.index,total:row.total,imageId:row.imageId,
                    text:String(preview.inputEl?.value ?? preview.value ?? ""),
                    ordinal:row.ordinal,membershipToken:row.editKey,
                    edited:state.edits.has(row.editKey),canPrevious:Number(position.value)>0,
                    canNext:Number(position.value)<2147483647};
            },
            move,
            generate: async () => {
                const requested = JSON.stringify(selection(node));
                await sync();
                if (state.removed || !state.current || !token.value ||
                    state.key !== requested || JSON.stringify(selection(node)) !== requested)
                    throw Error("Prompt selection changed or is unavailable. Try again.");
                // Use ComfyUI's native queue path: one run, including session edits,
                // validation, and normal control-after-generate behavior.
                const queued = await app.queuePrompt(0, 1);
                if (queued === false) throw Error("Workflow was not queued. Check ComfyUI for errors.");
            },
            remove: async row => {
                if(!state.current||state.current.editKey!==row.membershipToken||
                    state.key!==JSON.stringify(selection(node)))throw Error("Prompt selection changed. Try again.");
                const result=await request("/review/delete",{dataset:row.dataset,ordinal:row.ordinal,
                    membership_token:row.membershipToken,confirm:true});
                await state.onDatasetChange(result);
                window.dispatchEvent(new CustomEvent("pk:membership-deleted",{detail:{...result,source:state}}));
                return result;
            },
            loadWorkflow: async (payload, imageId, kind = "graph") => {
                // Use the same importer as dragging the original image onto the canvas.
                const file = kind === "parameters"
                    ? new File([Uint8Array.from(atob(payload), c => c.charCodeAt(0))], "civitai-" + imageId + ".png", {type:"image/png"})
                    : new File([payload], "civitai-" + imageId + ".json", {type:"application/json"});
                const result = await app.handleFile(file, undefined, {newWorkflow:true});
                if (result === false) throw Error("ComfyUI did not load the workflow.");
            },
            request: data => request("/review/image", data),
            onClose: () => {state.viewer = null;}
        });
    }, {serialize:false});

    async function move(direction) {
        if (state.removed) return;
        const next = Math.max(0, Math.min(2147483647, Number(position.value) + direction));
        if (next === Number(position.value)) return;
        position.value = next;
        position.callback?.(next);
        node.setDirtyCanvas?.(true, true);
        await sync();
    }

    function sync(force = false) {
        if (state.removed) return Promise.resolve();
        const data = selection(node);
        if (!data) return Promise.resolve();
        const key = JSON.stringify(data);
        if (!force && state.key === key) {
            capture(); mark(state.status, !!state.pending);
            return state.pending || Promise.resolve();
        }
        capture();
        state.key = key;
        const revision = ++state.revision;
        state.controller?.abort();
        const controller = new AbortController();
        state.controller = controller;
        state.current = null;
        assign(token, ""); assign(preview, "");
        mark("Loading…", true);
        const current = () => !state.removed && revision === state.revision &&
            JSON.stringify(selection(node)) === key;
        const pending = (async () => {
            try {
                const body = await request("/prompt_set/preview", data, controller.signal);
                if (!current()) return;
                if (typeof body.prompt !== "string" || typeof body.token !== "string")
                    throw Error("Invalid prompt lookup response");
                // Stable per saved membership and original text, independent of cycle position/order.
                if(typeof body.membership_token!=="string")throw Error("Missing membership identity. Update the backend.");
                const editKey = body.membership_token;
                state.current = {editKey, original:body.prompt, dataset:data.prompt_set,
                    index:body.index, total:body.total, imageId:body.civitai_image_id,ordinal:body.ordinal};
                assign(preview, state.edits.get(editKey) ?? body.prompt);
                assign(token, body.token);
                mark(body.index + " / " + body.total);
            } catch (error) {
                if (!current() || error.name === "AbortError") return;
                assign(token, ""); assign(preview, "");
                mark(error.message || "Preview unavailable");
            } finally {
                if (revision === state.revision) state.pending = null;
            }
        })();
        state.pending = pending;
        return pending;
    }

    // Await the current selection before serializing execution inputs. An edit token
    // still protects the server from any queue-time selection race.
    preview.serializeValue = async () => { await sync(); return String(preview.inputEl?.value ?? preview.value ?? ""); };
    token.serializeValue = async () => { await sync(); return token.value; };

    state.onDatasetChange = async result => {
        if(state.removed)return;
        const data=selection(node);
        if(data?.prompt_set!==result.dataset){state.edits.delete(result.membership_token);return;}
        const prior=state.current;
        if(prior?.editKey===result.membership_token){
            state.current=null; // Do not re-capture the deleted session edit.
        }else capture();
        state.edits.delete(result.membership_token);
        const total=result.remaining;
        if(total>0){
            const startWidget=node.widgets.find(w=>w.name==="start");
            const endWidget=node.widgets.find(w=>w.name==="end");
            startWidget.value=Math.min(data.start,total);
            if(data.end>0)endWidget.value=Math.min(data.end,total);
            // Keep the same cycle position so the following prompt slides
            // into place. At the end of a simple sequential range, step back.
            if(prior?.editKey===result.membership_token&&data.stride===1&&
                ((data.order==="forward"&&prior.index===(data.end||prior.total))||
                 (data.order==="reverse"&&prior.index===data.start))){
                position.value=Math.max(0,data.position-1);
            }
        }
        node.setDirtyCanvas?.(true,true);
        await sync(true);
        if(total===0)state.viewer?.close();
    };
    const datasetChanged=event=>{
        if(event.detail&&event.detail.source!==state)void state.onDatasetChange(event.detail);
    };
    window.addEventListener("pk:membership-deleted",datasetChanged);
    state.check = () => { void sync(); };
    for (const name of fields) {
        const widget = node.widgets.find(w => w.name === name);
        if (!widget) continue;
        const original = widget.callback;
        widget.callback = function (...args) {
            const result = original?.apply(this, args);
            queueMicrotask(state.check);
            return result;
        };
    }
    const configure = node.onConfigure;
    node.onConfigure = function (...args) {
        const result = configure?.apply(this, args);
        state.viewer?.close();
        state.current = null; state.edits.clear(); state.key = null; state.pending = null;
        state.revision++; state.controller?.abort();
        assign(token, ""); assign(preview, "");
        queueMicrotask(state.check);
        return result;
    };
    const removed = node.onRemoved;
    node.onRemoved = function (...args) {
        state.removed = true;
        window.removeEventListener("pk:membership-deleted",datasetChanged);
        state.controller?.abort(); state.viewer?.close(); state.edits.clear();
        nodes.delete(state);
        if (!nodes.size && timer !== null) { clearInterval(timer); timer = null; }
        return removed?.apply(this, args);
    };
    nodes.add(state);
    if (timer === null) timer = setInterval(() => {
        for (const item of nodes) item.check();
    }, 250);
    setTimeout(state.check, 0);
}

app.registerExtension({
    name: "PKCalibrator.PromptSetEditor",
    nodeCreated(node) {
        if (node.comfyClass === "pk_calibrator.LoadPromptSet" || node.type === "pk_calibrator.LoadPromptSet")
            attach(node);
    }
});
