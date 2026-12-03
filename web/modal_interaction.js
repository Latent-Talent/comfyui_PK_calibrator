// Keep ComfyUI shortcuts outside the dialog without cancelling native editing.
const TAB_ID="plato-keys-dataset-manager";
const LAUNCHER_SELECTORS=[
    '[data-testid="'+TAB_ID+'-tab-button"]',
    '[data-testid="'+TAB_ID+'"]',
    '[id="'+TAB_ID+'"]',
    '.side-bar-button[aria-label^="Plato Keys Dataset Manager"]',
    '.side-bar-button[aria-label^="Dataset Manager"]',
    '.side-bar-button[title^="Plato Keys Dataset Manager"]',
    '.side-bar-button[title="Dataset Manager"]',
    'button[aria-label^="Plato Keys Dataset Manager"]',
];
export function findLauncher(){
    for(const selector of LAUNCHER_SELECTORS){
        for(const node of document.querySelectorAll(selector)){
            const button=node.matches("button,[role=button]")?node:
                node.querySelector("button,[role=button]")||node.closest("button,[role=button]");
            if(button&&button.getClientRects().length)return button;
        }
    }
    // Older frontend versions may identify the sidebar button only by its label.
    for(const button of document.querySelectorAll(".side-bar-button")){
        if(button.textContent.trim()==="Dataset Manager"&&button.getClientRects().length)return button;
    }
    return null;
}

export function installModalInteraction(host,dialog,shade){
    const abort=new AbortController();
    const signal=abort.signal;
    const previous=document.activeElement;
    let launcher=null,frame=0,observer=null,disposed=false;
    function layout(){
        frame=0;
        if(disposed)return;
        const next=findLauncher();
        if(next!==launcher){
            observer?.disconnect();
            launcher=next;
            if(launcher)observer?.observe(launcher);
        }
        const rect=launcher?.getBoundingClientRect();
        let left=0,right=0;
        if(rect&&rect.width>0&&rect.height>0&&rect.right>0&&rect.left<innerWidth&&rect.bottom>0&&rect.top<innerHeight){
            const x1=Math.max(0,rect.left),x2=Math.min(innerWidth,rect.right);
            const y1=Math.max(0,rect.top),y2=Math.min(innerHeight,rect.bottom);
            // The shade remains a pointer shield except at the real launcher.
            shade.style.clipPath="polygon(evenodd,0 0,100% 0,100% 100%,0 100%,0 0,"+
                x1+"px "+y1+"px,"+x1+"px "+y2+"px,"+x2+"px "+y2+"px,"+
                x2+"px "+y1+"px,"+x1+"px "+y1+"px,0 0)";
            // Reserve the sidebar rail so the dialog never covers its launcher.
            if((x1+x2)/2<innerWidth/2)left=x2;
            else right=innerWidth-x1;
        }else shade.style.clipPath="";
        host.style.setProperty("--pk-rail-left",left+"px");
        host.style.setProperty("--pk-rail-right",right+"px");
    }
    function scheduleLayout(){
        if(!disposed&&!frame)frame=requestAnimationFrame(layout);
    }
    if(typeof ResizeObserver!=="undefined")observer=new ResizeObserver(scheduleLayout);
    layout();
    window.addEventListener("resize",scheduleLayout,{signal});
    // Sidebar rerenders and docking can move or replace the launcher.
    const mutation=typeof MutationObserver!=="undefined"?new MutationObserver(scheduleLayout):null;
    mutation?.observe(document.body,{childList:true,subtree:true});
    window.addEventListener("scroll",event=>{
        if(!event.composedPath().includes(host))scheduleLayout();
    },{capture:true,signal});

    function inside(event){return event.composedPath().includes(host);}
    function focusables(){
        return [...dialog.querySelectorAll('button,input,textarea,select,a[href],summary,[tabindex],[contenteditable="true"]')]
            .filter(node=>!node.disabled&&node.tabIndex>=0&&node.getClientRects().length&&
                !node.closest("[hidden],[inert]")&&getComputedStyle(node).visibility!=="hidden");
    }
    function focusDialog(){
        const active=host.shadowRoot.activeElement;
        if(active&&dialog.contains(active))return;
        (focusables()[0]||dialog).focus({preventScroll:true});
    }
    // Prevent workflow-level pointer listeners from hijacking drag selection.
    // Do not preventDefault: native selection, context menus and scrolling
    // must remain available within the dialog.
    for(const type of ["pointerdown","pointerup","pointermove","mousedown","mouseup","mousemove","click","dblclick","contextmenu","wheel","touchstart","touchmove","touchend","dragstart","dragend","selectstart"]){
        dialog.addEventListener(type,event=>event.stopPropagation(),{signal});
    }
    // Bubble-phase isolation preserves input and component keydown handlers,
    // including autocomplete arrows, tab navigation and native text selection.
    for(const type of ["keydown","keypress","keyup","copy","cut","paste"]){
        dialog.addEventListener(type,event=>event.stopPropagation(),{signal});
    }
    dialog.addEventListener("keydown",event=>{
        if(event.defaultPrevented||event.isComposing)return;
        if(event.key==="Escape"){
            event.preventDefault();dialog.close();return;
        }
        if(event.key!=="Tab")return;
        const nodes=focusables();
        const active=host.shadowRoot.activeElement;
        const index=nodes.indexOf(active);
        if(!nodes.length){event.preventDefault();dialog.focus({preventScroll:true});}
        else if(index<0||(!event.shiftKey&&index===nodes.length-1)||(event.shiftKey&&index===0)){
            event.preventDefault();nodes[event.shiftKey?nodes.length-1:0].focus({preventScroll:true});
        }
    },{signal});
    // LiteGraph also registers a document-capture keyup handler. Stop keyup
    // before it gets there; no preventDefault, so native key release is intact.
    window.addEventListener("keyup",event=>{
        if(dialog.open&&inside(event))event.stopPropagation();
    },{capture:true,signal});
    // If focus is displaced by app code, do not send keystrokes to the canvas.
    // Leave the launcher usable with the keyboard as well as the pointer.
    window.addEventListener("keydown",event=>{
        if(!dialog.open||inside(event))return;
        if(launcher&&event.composedPath().includes(launcher)&&
            (event.key==="Enter"||event.key===" "))return;
        event.stopPropagation();event.preventDefault();
        if(event.key==="Escape")dialog.close();
        else focusDialog();
    },{capture:true,signal});
    for(const type of ["pointerdown","pointerup","click","dblclick","contextmenu","wheel","touchstart","touchmove"]){
        shade.addEventListener(type,event=>{
            event.stopPropagation();
            if(event.cancelable)event.preventDefault();
        },{passive:false,signal});
    }
    return {
        focus:focusDialog,
        dispose(){
            if(disposed)return;
            disposed=true;abort.abort();observer?.disconnect();mutation?.disconnect();
            if(frame)cancelAnimationFrame(frame);
            if(previous instanceof HTMLElement&&previous.isConnected)previous.focus({preventScroll:true});
        }
    };
}
