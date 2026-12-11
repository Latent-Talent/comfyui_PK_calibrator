import {imageLightboxCSS} from "./image_lightbox_style.js?v=3";
import {installImageSwipe} from "./image_lightbox_swipe.js";

function el(tag, text, parent, className) {
    const node = document.createElement(tag);
    if (text) node.textContent = text;
    if (className) node.className = className;
    if (parent) parent.append(node);
    return node;
}

function installStyle() {
    if (document.getElementById("pk-node-image-viewer-style")) return;
    const style = el("style", "", document.head);
    style.id = "pk-node-image-viewer-style";
    style.textContent = imageLightboxCSS.replaceAll(".pk-prompt-collector", ".pk-node-image-viewer") + `
        .pk-node-image-viewer {
            --pk-bg:var(--comfy-menu-bg,#242424);--pk-text:var(--input-text,#eee);
            --pk-muted:var(--descrip-text,#aaa);--pk-border:var(--border-color,#555);
            --pk-focus:var(--input-text,#eee);font:14px/1.4 system-ui,sans-serif;color:var(--pk-text);
        }
        .pk-node-image-viewer button{font:inherit;color:inherit;cursor:pointer;background:var(--comfy-input-bg,#333);border:1px solid var(--pk-border);border-radius:5px;}
        .pk-node-image-viewer button:disabled{opacity:.5;cursor:default}
        .pk-node-image-viewer [hidden]{display:none!important}
        .pk-node-image-viewer .pk-review-text{user-select:text}
        .pk-node-image-viewer .pk-generate-prompt{background:#246a9c;color:#fff;border-color:#246a9c;white-space:normal}
    `;
}

export function openPromptImageViewer({get, move, request, generate, remove, loadWorkflow, onClose}) {
    installStyle();
    const host = el("div", "", document.body, "pk-node-image-viewer");
    const dialog = el("dialog", "", host, "pk-review-lightbox");
    dialog.setAttribute("aria-label", "Original Civitai image and current prompt");
    const body = el("div", "", dialog, "pk-review-lightbox-body");
    const navigation = el("p", "", body, "pk-review-lightbox-status");
    navigation.setAttribute("role", "status");
    const message = el("p", "", body, "pk-review-lightbox-status");
    message.setAttribute("role", "status");
    const media = el("div", "", body, "pk-review-lightbox-media");
    const controls = el("div", "", body, "pk-review-lightbox-controls");
    controls.setAttribute("role", "group"); controls.setAttribute("aria-label", "Prompt navigation");
    const back = el("button", "Previous", controls);
    const run = el("button", "Generate prompt", controls, "pk-generate-prompt");
    run.title = "Queue one run of the current ComfyUI workflow with the selected prompt.";
    const forward = el("button", "Next", controls);
    const prompt = el("div", "", body, "pk-review-lightbox-prompt");
    const promptHeader=el("div","",prompt,"pk-lightbox-prompt-header");
    const heading = el("strong", "Current prompt", promptHeader);
    const workflowButton = el("button", "Load workflow", promptHeader);
    workflowButton.hidden = typeof loadWorkflow !== "function";
    workflowButton.disabled = true;
    workflowButton.title = "Load the embedded ComfyUI workflow without running it.";
    const workflowStatus = el("p", "", prompt, "pk-review-lightbox-note");
    workflowStatus.setAttribute("role", "status");
    workflowStatus.hidden = typeof loadWorkflow !== "function";
    const deleteButton=el("button","Delete",promptHeader,"pk-delete-prompt");
    deleteButton.title="Delete this prompt from this dataset only.";
    const text = el("p", "", prompt, "pk-review-text");
    el("p", "The current prompt may differ from the original image after editing or rewriting.", prompt, "pk-review-lightbox-note");
    let revision = 0, closed = false, navigating = false, generating = false, deleting = false, previousKey = null;
    let queueStatus = "";
    let embeddedWorkflow = null;
    const alive = () => !closed && dialog.open;
    function close() {
        if (closed) return;
        closed = true; revision++;
        if (dialog.open) dialog.close();
        host.remove(); onClose?.();
    }
    async function refresh() {
        if (!alive()) return;
        const row = get();
        const busy=generating||navigating||deleting;
        back.disabled = busy || !row || !row.canPrevious;
        forward.disabled = busy || !row || !row.canNext;
        run.disabled = busy || !row || typeof generate !== "function";
        deleteButton.disabled=busy||!row?.membershipToken||typeof remove!=="function";
        workflowButton.disabled = busy || !embeddedWorkflow;
        run.textContent = generating ? "Queuing…" : "Generate prompt";
        navigation.textContent = (row ? "Prompt " + row.index + " / " + row.total + " · " + row.dataset : "Loading prompt…")
            + (queueStatus ? " · " + queueStatus : "");
        heading.textContent = row?.edited ? "Current prompt · Edited (session only)" : "Current prompt";
        const value = row?.text ?? "";
        if (text.textContent !== value) text.textContent = value;
        const key = row ? JSON.stringify([row.dataset, row.index, row.imageId]) : "";
        if (previousKey === key) return;
        previousKey = key; const rev = ++revision;
        embeddedWorkflow = null;
        workflowButton.disabled = true;
        workflowButton.hidden = typeof loadWorkflow !== "function";
        workflowStatus.textContent = row?.imageId ? "Checking for workflow…" : "No original image to check.";
        const valid = () => alive() && rev === revision;
        prompt.scrollTop = 0; media.replaceChildren(); message.hidden = false;
        if (!row?.imageId) {
            message.textContent = row ? "No original Civitai image is available for this prompt." : "Loading prompt…";
            return;
        }
        message.textContent = "Looking up original Civitai image…";
        try {
            const info = await request({dataset: row.dataset, image_id: row.imageId});
            if (!valid()) return;
            if (info.image_id !== row.imageId || typeof info.url !== "string") throw Error("Invalid image lookup response.");
            const link = el("a", "", media, "pk-review-lightbox-image-link");
            link.href = info.url; link.target = "_blank"; link.rel = "noopener noreferrer"; link.hidden = true;
            link.title = "Open image in a new tab";
            const img = el("img", "", link); img.alt = "Original Civitai image";
            img.referrerPolicy = "no-referrer"; img.decoding = "async";
            img.onload = () => { if (valid()) {message.hidden = true; link.hidden = false;} };
            img.onerror = () => { if (valid()) {link.remove(); message.hidden = false; message.textContent = "Image could not be loaded from Civitai.";} };
            const source = el("a", "Open on Civitai", media, "pk-review-lightbox-source");
            source.href = info.page_url; source.target = "_blank"; source.rel = "noopener noreferrer";
            message.textContent = "Loading image…"; img.src = info.url;
            if (typeof loadWorkflow === "function") {
                // Do not delay the visible image while downloading its metadata.
                workflowButton.title = "Checking original image for a workflow…";
                void request({dataset: row.dataset, image_id: row.imageId, include_workflow: true}).then(result => {
                    if (!valid() || result.image_id !== row.imageId) return;
                    if (result.workflow_status === "available" && typeof result.workflow === "string" && result.workflow.length) {
                        embeddedWorkflow = {json: result.workflow, imageId: row.imageId, key};
                        workflowButton.title = "Load the embedded ComfyUI workflow without running it.";
                        workflowButton.hidden = false;
                        workflowButton.disabled = generating || navigating || deleting;
                        workflowStatus.textContent = "Workflow found" + (result.workflow_source ? " · " + result.workflow_source : "");
                    } else if (result.workflow_status === "none") {
                        workflowStatus.textContent = result.workflow_detail || "No editable workflow found.";
                    } else {
                        workflowStatus.textContent = result.workflow_detail ? "Workflow check unavailable: " + result.workflow_detail : "Workflow check unavailable (restart ComfyUI and check server version).";
                    }
                }).catch(error => {if (valid()) workflowStatus.textContent = "Workflow check failed: " + (error?.message || "request failed");});
            }
        } catch (error) { if (valid()) {message.textContent = error.message || "Image lookup failed."; workflowStatus.textContent = "Workflow check unavailable: image lookup failed."; } }
    }
    async function navigate(direction) {
        if (!alive() || navigating || generating || deleting) return;
        navigating = true; queueStatus = "";
        back.disabled = forward.disabled = run.disabled = deleteButton.disabled = workflowButton.disabled = true;
        try { await move(direction); }
        finally { navigating = false; void refresh(); }
    }
    back.onclick = () => navigate(-1);
    forward.onclick = () => navigate(1);
    run.onclick = async () => {
        if (!alive() || run.disabled || generating || navigating) return;
        generating = true;
        queueStatus = "Submitting workflow…";
        void refresh();
        try {
            await generate();
            queueStatus = "Workflow queued.";
        } catch (error) {
            queueStatus = error?.message || "Unable to queue workflow.";
        } finally {
            generating = false;
            void refresh();
        }
    };
    workflowButton.onclick = async () => {
        if (!alive() || workflowButton.disabled || !embeddedWorkflow) return;
        const row = get();
        const entry = embeddedWorkflow;
        if (!row || JSON.stringify([row.dataset, row.index, row.imageId]) !== entry.key) return;
        if (!confirm("Load the embedded Civitai workflow into ComfyUI?\n\nSave any unsaved workflow changes first. The imported workflow will not be queued.")) return;
        workflowButton.disabled = true;
        close();
        try {
            await loadWorkflow(entry.json, entry.imageId);
        } catch (error) {
            alert(error?.message || "Unable to load the embedded workflow.");
        }
    };
    deleteButton.onclick=async()=>{
        if(!alive()||deleteButton.disabled)return;
        const row=get();
        if(!row||!confirm("Delete this prompt from "+JSON.stringify(row.dataset)+"?\n\nThis removes it from this dataset only, not Civitai or other datasets. This cannot be undone."))return;
        deleting=true;queueStatus="Deleting prompt…";void refresh();
        try{
            await remove(row);
            queueStatus="Prompt deleted.";
        }catch(error){queueStatus=error?.message||"Deletion failed.";}
        finally{deleting=false;void refresh();}
    };
    installImageSwipe(media, direction => {const button = direction < 0 ? back : forward; if (!button.disabled) button.click();});
    let backdropDown = false;
    dialog.addEventListener("pointerdown", e => {backdropDown = e.target === dialog;});
    dialog.addEventListener("pointercancel", () => {backdropDown = false;});
    dialog.addEventListener("click", e => {if (e.target === dialog && backdropDown && !deleting) close(); backdropDown = false;});
    for (const type of ["keydown","keypress","keyup","copy","cut","paste"])
        dialog.addEventListener(type, e => e.stopPropagation());
    dialog.addEventListener("cancel", e => {e.preventDefault(); if(!deleting)close();});
    dialog.addEventListener("close", close);
    try { dialog.showModal(); } catch { close(); return null; }
    void refresh();
    return {refresh, close};
}
