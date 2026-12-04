import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// Native STRING widgets serialize with the workflow and with each queued job.
// The backend verifies the selection token, so an in-flight preview cannot
// accidentally apply an edit belonging to an earlier queue position.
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

function attach(node) {
    const preview = node.widgets?.find(w => w.name === "prompt_preview");
    const token = node.widgets?.find(w => w.name === "edit_token");
    if (!preview || !token || node._pkPromptEditor) return;
    const state = { key: null, revision: 0, controller: null, removed: false, status: "" };
    node._pkPromptEditor = state;
    const status = node.addWidget("button", "Load / reset prompt", null, () => sync(true), { serialize: false });

    function mark(message, loading = false) {
        state.status = message;
        status.name = message ? "Reset prompt · " + message : "Load / reset prompt";
        if (preview.inputEl) {
            preview.inputEl.readOnly = loading;
            preview.inputEl.placeholder = message || "Edit the current prompt here";
        }
        node.setDirtyCanvas?.(true, true);
    }

    function assign(widget, value) {
        widget.value = value;
        if (widget.inputEl && widget.inputEl.value !== value) widget.inputEl.value = value;
    }

    async function sync(force = false, preserve = false) {
        if (state.removed) return;
        const data = selection(node);
        if (!data) return;
        const key = JSON.stringify(data);
        if (!force && state.key === key) return;
        state.key = key;
        const revision = ++state.revision;
        state.controller?.abort();
        const controller = new AbortController();
        state.controller = controller;
        // Preserve a serialized edit on workflow reload only if the server
        // confirms that its token still identifies the same original prompt.
        const savedToken = preserve ? token.value : "";
        const savedText = preview.value;
        if (!preserve) {
            assign(token, "");
            assign(preview, "");
        }
        mark("Loading…", true);
        const current = () => !state.removed && revision === state.revision &&
            JSON.stringify(selection(node)) === key;
        try {
            const response = await api.fetchApi("/pk_calibrator/prompt_set/preview", {
                method: "POST", headers: { "Content-Type": "application/json" },
                body: JSON.stringify(data), signal: controller.signal
            });
            const body = await response.json();
            if (!current()) return;
            if (!response.ok || typeof body.prompt !== "string" || typeof body.token !== "string")
                throw new Error(body.error || "Prompt lookup failed");
            assign(preview, savedToken === body.token ? savedText : body.prompt);
            assign(token, body.token);
            mark(body.index + " / " + body.total);
        } catch (error) {
            if (!current() || error.name === "AbortError") return;
            assign(token, "");
            assign(preview, "");
            mark(error.message || "Preview unavailable");
        }
    }

    // Observe changes made by widgets as well as the native after-generate
    // control, which can mutate position without invoking a widget callback.
    state.check = () => sync(false, state.key === null);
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
        state.key = null;
        state.revision++;
        state.controller?.abort();
        queueMicrotask(state.check);
        return result;
    };
    const removed = node.onRemoved;
    node.onRemoved = function (...args) {
        state.removed = true;
        state.controller?.abort();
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
