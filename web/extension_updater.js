// Compact header update indicator. Installation is always explicitly confirmed.
export function createUpdater(parent,{el,request}){
    const box=el("div","",parent);box.className="pk-update-controls";
    const indicator=el("span","",box);indicator.className="pk-update-status";
    indicator.setAttribute("role","status");indicator.setAttribute("aria-live","polite");
    const check=el("button","Check",box);check.setAttribute("aria-label","Check Dataset Manager updates");
    check.title="Check for the latest official Dataset Manager commit.";
    const update=el("button","Update",box);update.classList.add("pk-update-install");update.hidden=true;
    let state=null,busy=false,closed=false,timer=null;
    function render(s){
        state=s;
        indicator.dataset.state=s.status;
        indicator.textContent=({current:"Up to date",available:"Update available",
            restart_required:"Restart required",blocked:"Update blocked",unavailable:"Check failed"})[s.status]||s.message||"";
        const detail=[s.message,s.installed?"Installed: "+s.installed.slice(0,7):"",
            s.latest?"Latest: "+s.latest.slice(0,7):"",
            s.status==="available"&&!s.can_update?"Wait for active Dataset Manager jobs to finish.":""].filter(Boolean).join("\n");
        indicator.title=detail;
        update.hidden=s.status!=="available";
        update.disabled=busy||!s.can_update;
        update.title=s.can_update?"Install the official fast-forward update. Restart ComfyUI manually afterward.":detail;
        check.hidden=s.status==="restart_required";
        check.disabled=busy;
    }
    async function refresh(force=false){
        if(closed||busy||state?.status==="restart_required")return;
        busy=true;check.disabled=true;update.disabled=true;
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
        if(!confirm("Update Dataset Manager to "+s.latest.slice(0,7)+"?\n\nLocal changes will not be overwritten. ComfyUI must be restarted manually after the update."))return;
        busy=true;check.disabled=update.disabled=true;indicator.textContent="Updating…";indicator.dataset.state="updating";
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
    return {
        start(){if(closed)return;refresh();timer=setInterval(()=>refresh(),60000);},
        close(){closed=true;clearInterval(timer);}
    };
}
