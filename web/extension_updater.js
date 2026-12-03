// Compact header update indicator. Installation is always explicitly confirmed.
export function createUpdater(parent,{el,request}){
    const box=el("div","",parent);box.className="pk-update-controls";
    const indicator=el("span","",box);indicator.className="pk-update-status";
    indicator.setAttribute("role","status");indicator.setAttribute("aria-live","polite");
    const check=el("button","Check",box);check.setAttribute("aria-label","Check Dataset Manager updates");
    check.title="Check for the latest official Dataset Manager commit.";
    const branch=el("select","",box);branch.className="pk-update-branch";
    branch.setAttribute("aria-label","Repository branch");
    branch.title="Switch to an official repository branch. Restart required.";
    branch.disabled=true;
    const initial=el("option","Branch…",branch);initial.value="";
    const update=el("button","Update",box);update.classList.add("pk-update-install");update.hidden=true;
    const restart=el("button","Restart",box);restart.classList.add("pk-update-install");restart.setAttribute("aria-label","Restart ComfyUI");restart.hidden=true;
    let state=null,busy=false,closed=false,timer=null;
    function render(s){
        state=s;
        const names=Object.keys(s.branches||{}).sort((a,b)=>a==="main"?-1:b==="main"?1:a.localeCompare(b));
        if(s.branch&&!names.includes(s.branch))names.unshift(s.branch);
        branch.replaceChildren();
        for(const name of names){const option=el("option",name,branch);option.value=name;}
        if(!names.length){const option=el("option","Branch…",branch);option.value="";}
        branch.value=s.branch||"";
        branch.disabled=busy||!s.can_switch||s.status==="restart_required"||names.length<2;
        branch.title=s.can_switch?"Switch to an official branch (restart required).":s.message||"Branch switching unavailable.";
        indicator.dataset.state=s.status;
        indicator.textContent=({current:"Up to date",available:"Update available",
            restart_required:"Restart required",blocked:"Update blocked",unavailable:"Check failed"})[s.status]||s.message||"";
        const detail=[s.message,s.installed?"Installed: "+s.installed.slice(0,7):"",
            s.latest?"Latest: "+s.latest.slice(0,7):"",
            s.status==="available"&&!s.can_update?"Wait for active Dataset Manager jobs to finish.":""].filter(Boolean).join("\n");
        indicator.title=detail;
        update.hidden=s.status!=="available";
        update.disabled=busy||!s.can_update;
        update.title=s.can_update?"Install the official fast-forward update. Restart ComfyUI afterward.":detail;
        restart.hidden=s.status!=="restart_required";restart.disabled=busy;
        restart.style.display=restart.hidden?"none":"inline-flex";
        restart.title="Restart the ComfyUI server after saving workflows and finishing queued work.";
        check.hidden=s.status==="restart_required";
        check.disabled=busy;
    }
    async function refresh(force=false){
        if(closed||busy||state?.status==="restart_required")return;
        busy=true;check.disabled=true;update.disabled=true;branch.disabled=true;
        if(force||!state){indicator.textContent="Checking…";indicator.dataset.state="checking";}
        try{
            const s=await request("/update/check",{force});
            if(!closed){busy=false;render(s);}
        }catch(e){
            if(!closed){busy=false;render({status:"unavailable",message:e.message||"Update check unavailable."});}
        }finally{busy=false;}
    }
    check.onclick=()=>refresh(true);
    update.onclick=async()=>{
        if(closed||busy||!state?.can_update||state.status!=="available")return;
        const s=state;
        if(!confirm("Update Dataset Manager to "+s.latest.slice(0,7)+"?\n\nLocal changes will not be overwritten. ComfyUI must be restarted after the update."))return;
        busy=true;check.disabled=update.disabled=branch.disabled=true;indicator.textContent="Updating…";indicator.dataset.state="updating";
        try{
            const result=await request("/update/install",{confirm:true,installed:s.installed,latest:s.latest});
            if(!closed){busy=false;render(result);}
        }catch(e){
            if(!closed){
                busy=false;
                render({status:"unavailable",message:e.message||"Update failed. Check again."});
                // Keep the reason visible instead of silently resetting to an old cached state.
                indicator.textContent="Update failed";
                alert(e.message||"Update failed. Check again.");
                // Resolve a possible completed checkout after a lost response.
                queueMicrotask(()=>refresh(true));
            }
        }finally{busy=false;}
    };
    branch.onchange=async()=>{
        const s=state,target=branch.value;
        if(closed||busy||!s?.can_switch||!s.branches||!Object.hasOwn(s.branches,target)||target===s.branch){
            if(s)branch.value=s.branch||"";
            return;
        }
        if(!confirm("Switch Dataset Manager from "+s.branch+" to "+target+"?\n\nLocal changes will not be overwritten. Save workflows and finish queued work first. ComfyUI must restart after switching.")){
            branch.value=s.branch;return;
        }
        busy=true;check.disabled=update.disabled=branch.disabled=true;
        indicator.textContent="Switching…";indicator.dataset.state="updating";
        try{
            const result=await request("/update/switch",{confirm:true,installed:s.installed,source:s.branch,target,latest:s.branches[target]});
            if(!closed){busy=false;render(result);}
        }catch(e){
            if(!closed){
                busy=false;render(s);indicator.textContent="Switch failed";
                alert(e.message||"Branch switch failed. Check again.");
                queueMicrotask(()=>refresh(true));
            }
        }finally{busy=false;}
    };
    restart.onclick=async()=>{
        if(closed||busy||state?.status!=="restart_required")return;
        if(!confirm("Restart the ComfyUI server now?\n\nSave your workflows first. All queued and running workflows must be finished. The browser will refresh when the restarted server is detected."))return;
        busy=true;restart.disabled=true;indicator.textContent="Restarting…";
        try{
            const reply=await request("/update/restart",{confirm:true});
            const boot=reply.boot_id;
            for(let attempt=0;attempt<60&&!closed;attempt++){
                await new Promise(resolve=>setTimeout(resolve,2000));
                let status;
                try{status=await request("/update/restart-status");}catch{continue;}
                if(status.boot_id&&status.boot_id!==boot){window.location.reload();return;}
                if(status.error)throw Error(status.error);
            }
            if(!closed)throw Error("Restart was not detected. Refresh the browser or restart ComfyUI manually.");
        }catch(e){
            if(!closed){busy=false;render(state);alert(e.message||"Restart unavailable. Restart ComfyUI manually.");}
        }finally{busy=false;if(!closed)restart.disabled=false;}
    };
    return {
        start(){if(closed)return;refresh();timer=setInterval(()=>refresh(),60000);},
        close(){closed=true;clearInterval(timer);}
    };
}
