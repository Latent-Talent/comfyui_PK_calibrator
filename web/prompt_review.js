import {createScope} from "./prompt_scope.js";
import {fieldTip,tip} from "./setting_help.js";
import {hasReviewImage,canFindImage,findAdjacentImage} from "./review_image_navigation.js";
import {installImageSwipe} from "./image_lightbox_swipe.js";
const session={sets:[],query:"",order:"stored",size:"20",page:1,filters:[],mode:"all",count:"100",start:"1",seed:"42",initialized:false};
export function createReview(panel,{el,field,request,onLibraryChanged}){
    const datasets=el("details","",panel);datasets.className="pk-review-controls";datasets.open=true;
    const datasetTitle=el("summary","Saved datasets",datasets);
    const head=el("div","",datasets);head.className="pk-head";
    const reload=el("button","Refresh",head);
    const clearSets=el("button","Clear selection",head);
    const list=el("div","",datasets);list.className="pk-scroll-list pk-review-sets";list.setAttribute("role","group");list.setAttribute("aria-label","Saved datasets");
    const query=field(panel,"Search prompt text","input",session.query);query.maxLength=1000;query.placeholder="Search for a word or phrase";
    fieldTip(query,"Case-insensitive literal substring search, combined with metadata filters.");
    const grid=el("div","",panel);grid.className="pk-grid";
    const order=field(grid,"Sort","select",session.order,["stored","popular","shortest","longest"]);
    for(const o of order.options)o.textContent={stored:"Dataset order",popular:"Popularity",shortest:"Shortest text",longest:"Longest text"}[o.value];
    const size=field(grid,"Prompts per page","select",session.size,["10","20","50"]);
    fieldTip(order,"Sort matches by stored membership order, popularity or character length.");
    fieldTip(size,"Number of prompts displayed per page.");
    const wordHost=el("div","",panel);
    const filterBox=el("details","",panel);filterBox.className="pk-review-controls";filterBox.open=session.filters.length>0;
    const filterTitle=el("summary","Metadata filters",filterBox);
    const filters=el("div","",filterBox);
    const browser=el("div","",panel);browser.className="pk-review-browser";
    const nav=el("nav","",browser);nav.className="pk-review-pager";nav.setAttribute("aria-label","Review pagination");
    const previous=el("button","Previous",nav),position=el("span","",nav),next=el("button","Next",nav);
    position.className="pk-review-page";position.setAttribute("role","status");position.setAttribute("aria-live","polite");
    previous.disabled=next.disabled=true;
    const results=el("div","",browser);results.className="pk-review-results";results.tabIndex=0;results.setAttribute("role","region");results.setAttribute("aria-label","Matching prompts");
    let closed=false,last=null,refreshing=false,opened=false;
    function updateTitles(){datasetTitle.textContent="Saved datasets · "+session.sets.length+" selected";filterTitle.textContent="Metadata filters"+(session.filters.length?" · "+session.filters.length+" active":"");}
    function invalidate(){closeImage(false);last=null;previous.disabled=next.disabled=true;results.replaceChildren();results.scrollTop=0;position.textContent=session.sets.length?"Loading…":"No selection";updateTitles();el("p",session.sets.length?"Loading matching prompts…":"Select a saved dataset to review.",results);}
    function showError(message){invalidate();results.replaceChildren();el("p","Review unavailable: "+message,results).setAttribute("role","alert");}
    let activeImage=null;
    function closeImage(restoreFocus=true){
        const current=activeImage;
        if(!current)return;
        activeImage=null;
        if(current.dialog.open)current.dialog.close();
        current.dialog.remove();
        if(restoreFocus&&!closed){
            results.querySelector('[data-review-image-index="'+current.index+'"]')?.focus({preventScroll:true});
        }
    }
    function addImagePreview(header,data,index){
        if(!hasReviewImage(data.rows[index]))return;
        const button=el("button","View image",header);
        button.dataset.reviewImageIndex=String(index);
        tip(button,"View the original Civitai image with the saved prompt. Click the image to open it in a new tab.");
        button.onclick=()=>openImage(data,index);
    }
    function openImage(data,index){
        if(closed||last!==data)return;
        closeImage(false);
        // The nested native dialog stays in the top layer while images change.
        const manager=panel.closest("dialog");
        if(!manager?.open)return;
        const dialog=el("dialog","",manager);dialog.className="pk-review-lightbox";
        dialog.setAttribute("aria-label","Civitai image and saved prompt");
        const current={dialog,data,index,revision:0,navigating:false,deleting:false,exhausted:new Set()};
        activeImage=current;
        const alive=()=>!closed&&activeImage===current&&dialog.open;
        // Capture the active filters once. Background Review invalidation
        // closes the viewer rather than mixing two different result sets.
        const inputs={sets:[...session.sets],query:query.value,order:order.value,
            page_size:Number(size.value),...scope.settings()};
        const body=el("div","",dialog);body.className="pk-review-lightbox-body";
        const navigation=el("p","",body);navigation.className="pk-review-lightbox-status";
        navigation.setAttribute("role","status");
        const message=el("p","",body);message.className="pk-review-lightbox-status";message.setAttribute("role","status");
        const media=el("div","",body);media.className="pk-review-lightbox-media";
        const controls=el("div","",body);controls.className="pk-review-lightbox-controls";
        controls.setAttribute("role","group");controls.setAttribute("aria-label","Image navigation");
        const back=el("button","Previous",controls);
        const remove=el("button","Delete",controls);remove.className="pk-delete-prompt";
        const forward=el("button","Next",controls);
        back.setAttribute("aria-label","Previous reference image");
        forward.setAttribute("aria-label","Next reference image");
        const prompt=el("div","",body);prompt.className="pk-review-lightbox-prompt";
        el("strong","Saved prompt",prompt);
        const text=el("p","",prompt);text.className="pk-review-text";
        el("p","The saved prompt may differ from the original image after rewriting or cleanup.",prompt).className="pk-review-lightbox-note";
        function buttons(){
            const row=current.data.rows[current.index],busy=current.navigating||current.deleting;
            back.disabled=busy||current.exhausted.has(-1)||!canFindImage(current.data,current.index,-1);
            forward.disabled=busy||current.exhausted.has(1)||!canFindImage(current.data,current.index,1);
            remove.disabled=busy||!row?.can_delete||!row?.membership_token;
            remove.title=row?.can_delete?"Delete this prompt from its dataset only.":"Complete or finalize the rewrite before deleting prompts.";
        }
        async function show(){
            const revision=++current.revision;
            const valid=()=>alive()&&current.revision===revision;
            const row=current.data.rows[current.index],id=row.civitai_image_id;
            navigation.textContent="Prompt "+((current.data.page-1)*inputs.page_size+current.index+1)+" of "+current.data.matched+" · "+row.metadata.input_set;
            text.textContent=row.prompt;prompt.scrollTop=0;
            media.replaceChildren();
            message.hidden=false;message.textContent="Looking up original Civitai image…";
            buttons();
            try{
                const info=await request("/review/image",{dataset:row.metadata.input_set,image_id:id});
                if(!valid())return;
                if(info.image_id!==id||typeof info.url!=="string")throw Error("Invalid image lookup response.");
                const link=el("a","",media);link.className="pk-review-lightbox-image-link";
                link.href=info.url;link.target="_blank";link.rel="noopener noreferrer";
                link.title="Open image in a new tab";link.setAttribute("aria-label","Open image in a new tab");link.hidden=true;
                const img=el("img","",link);
                img.alt="Original Civitai image associated with the saved prompt";
                img.referrerPolicy="no-referrer";img.decoding="async";
                img.onload=()=>{if(valid()){message.hidden=true;link.hidden=false;}};
                img.onerror=()=>{
                    if(!valid())return;
                    link.remove();message.hidden=false;
                    message.textContent="Image could not be loaded from Civitai. It may be unavailable or blocked by the browser.";
                };
                const page=el("a","Open on Civitai",media);page.className="pk-review-lightbox-source";
                page.href=info.page_url;page.target="_blank";page.rel="noopener noreferrer";
                message.textContent="Loading image…";img.src=info.url;
            }catch(e){if(valid())message.textContent=e.message||"Image lookup failed.";}
        }
        async function navigate(direction){
            if(!alive()||current.navigating||current.deleting)return;
            const previousStatus=navigation.textContent;
            current.navigating=true;buttons();
            navigation.textContent=direction<0?"Finding previous image…":"Finding next image…";
            try{
                const found=await findAdjacentImage(current.data,current.index,direction,
                    page=>request("/review/browse",{...inputs,page}),alive);
                if(!alive())return;
                if(!found){
                    current.exhausted.add(direction);
                    navigation.textContent=previousStatus+" · No more images in this direction.";
                    return;
                }
                if(found.data!==current.data)render(found.data);
                current.data=found.data;current.index=found.index;current.exhausted.clear();
                current.navigating=false;
                void show();
            }catch(e){if(alive())navigation.textContent=e.message||"Image navigation failed.";}
            finally{if(alive()){current.navigating=false;buttons();}}
        }
        remove.onclick=async()=>{
            if(!alive()||remove.disabled)return;
            const row=current.data.rows[current.index],dataset=row.metadata.input_set;
            if(!confirm("Delete this prompt from "+JSON.stringify(dataset)+"?\n\nThis removes it from this dataset only, not Civitai or other datasets. This cannot be undone."))return;
            current.deleting=true;buttons();
            navigation.textContent="Deleting prompt…";
            let deleted=false;
            try{
                const result=await request("/review/delete",{dataset,ordinal:row.ordinal,membership_token:row.membership_token,confirm:true});
                deleted=true;
                window.dispatchEvent(new CustomEvent("pk:membership-deleted",{detail:{...result,source:"review"}}));
                onLibraryChanged?.();
                if(!alive())return;
                const priorPage=current.data.page,priorIndex=current.index;
                const refreshed=await request("/review/browse",{...inputs,page:priorPage});
                if(!alive())return;
                render(refreshed);
                const anchor=refreshed.page===priorPage?Math.min(priorIndex,refreshed.rows.length):refreshed.rows.length;
                const load=page=>request("/review/browse",{...inputs,page});
                const found=await findAdjacentImage(refreshed,anchor-1,1,load,alive)
                    ||await findAdjacentImage(refreshed,anchor,-1,load,alive);
                if(!alive())return;
                if(!found){closeImage(false);return;}
                if(found.data!==refreshed)render(found.data);
                current.data=found.data;current.index=found.index;current.exhausted.clear();
                current.deleting=false;void show();
            }catch(e){
                if(alive()){
                    if(deleted){closeImage(false);scope.schedule(true);}
                    else navigation.textContent=e.message||"Deletion failed.";
                }
            }finally{current.deleting=false;if(alive())buttons();}
        };
        back.onclick=()=>navigate(-1);
        forward.onclick=()=>navigate(1);
        installImageSwipe(media,direction=>{const button=direction<0?back:forward;if(!button.disabled)button.click();});
        // Do not dismiss a drag starting on selectable text or an image.
        let backdropDown=false;
        dialog.addEventListener("pointerdown",e=>{backdropDown=e.target===dialog;});
        dialog.addEventListener("pointercancel",()=>{backdropDown=false;});
        dialog.addEventListener("click",e=>{
            if(e.target===dialog&&backdropDown&&!current.deleting)closeImage();
            backdropDown=false;
        });
        for(const type of ["keydown","keypress","keyup","copy","cut","paste"]){
            dialog.addEventListener(type,e=>e.stopPropagation());
        }
        dialog.addEventListener("cancel",e=>{e.preventDefault();e.stopPropagation();if(!current.deleting)closeImage();});
        dialog.addEventListener("close",()=>{if(activeImage===current)activeImage=null;dialog.remove();},{once:true});
        try{dialog.showModal();}catch(e){closeImage();return;}
        void show();
    }
    function render(data){
        last=data;session.page=data.page;position.textContent="Page "+data.page+" of "+data.pages+" · "+data.matched.toLocaleString()+" matches";
        previous.disabled=data.page<=1;next.disabled=data.page>=data.pages;
        results.replaceChildren();results.scrollTop=0;updateTitles();
        if(!data.rows.length)el("p","No matching prompts.",results);
        for(const [i,row] of data.rows.entries()){
            const card=el("article","",results);card.className="pk-review-card";
            const h=el("div","",card);h.className="pk-head";
            el("strong","#"+((data.page-1)*Number(size.value)+i+1)+" · "+row.metadata.input_set,h);
            const copy=el("button","Copy prompt",h);tip(copy,"Copy the full prompt text.");
            copy.onclick=async()=>{try{await navigator.clipboard.writeText(row.prompt);copy.textContent="Copied";}catch(e){copy.textContent="Copy unavailable";}};
            el("p",(row.metadata.content_rating||"Unrated")+" · "+(row.metadata.source||"Unknown source")+(row.metadata.base_model?" · "+row.metadata.base_model:""),card).className="pk-review-meta";
            el("p",row.prompt,card).className="pk-review-text";
            addImagePreview(h,data,i);
            const details=el("details","",card);el("summary","Metadata",details);
            el("pre",JSON.stringify(row.metadata,null,2),details).style.cssText="white-space:pre-wrap;overflow-wrap:anywhere";
        }
    }
    const scope=createScope(filters,{el,field,request,review:true,wordHost,session,getInputs:()=>({sets:[...session.sets],query:query.value,order:order.value,page:session.page,page_size:Number(size.value)}),getOptions:()=>({}),isLLM:()=>false,onResult:render,onInvalid:invalidate,onFilterChange:()=>{session.page=1;},onError:showError});
    function change(discovery=false){session.page=1;scope.schedule(discovery);}
    query.oninput=()=>{session.query=query.value;scope.invalidateWords();change();};
    order.onchange=()=>{session.order=order.value;change();};
    size.onchange=()=>{session.size=size.value;change();};
    previous.onclick=()=>{if(last&&last.page>1){session.page=last.page-1;scope.schedule();}};
    next.onclick=()=>{if(last&&last.page<last.pages){session.page=last.page+1;scope.schedule();}};
    function updateSets(items){
        if(closed)return;
        const old=session.sets.join("\0");
        session.sets=session.sets.filter(name=>items.some(x=>x.name===name));
        if(opened&&!session.initialized&&items.length){
            if(!session.sets.length){const first=items.find(x=>x.count>0)||items[0];session.sets=[first.name];}
            session.initialized=true;
        }
        list.replaceChildren();
        if(!items.length)el("p","No saved sets.",list);
        for(const item of items){
            const label=el("label","",list);
            const input=el("input","",label);input.type="checkbox";input.checked=session.sets.includes(item.name);
            el("span",item.name+" — "+item.count+" prompts"+(item.incomplete?" (incomplete)":""),
                label);
            input.onchange=()=>{
                if(input.checked&&session.sets.length>=50){input.checked=false;showError("Select at most 50 datasets.");return;}
                session.sets=input.checked?[...session.sets,item.name]:session.sets.filter(n=>n!==item.name);change(true);
            };
        }
        updateTitles();
        if(opened&&old!==session.sets.join("\0"))change(true);
    }
    async function refresh(){
        if(closed||refreshing)return;
        opened=true;refreshing=true;reload.disabled=true;
        try{const d=await request("/sets");if(!closed){updateSets(d.sets);scope.schedule(true);}}
        catch(e){if(!closed)showError(e.message);}
        finally{refreshing=false;if(!closed)reload.disabled=false;}
    }
    clearSets.onclick=()=>{session.initialized=true;session.sets=[];list.querySelectorAll("input").forEach(i=>i.checked=false);change(true);};
    reload.onclick=refresh;
    function membershipDeleted(event){
        if(event.detail?.source!=="review"&&session.sets.includes(event.detail?.dataset))scope.schedule(true);
    }
    window.addEventListener("pk:membership-deleted",membershipDeleted);
    invalidate();
    return {refresh,updateSets,close(){closed=true;window.removeEventListener("pk:membership-deleted",membershipDeleted);closeImage();scope.close();}};
}
