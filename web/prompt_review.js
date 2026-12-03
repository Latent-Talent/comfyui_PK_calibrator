import {createScope} from "./prompt_scope.js";
import {fieldTip,tip} from "./setting_help.js";
const session={sets:[],query:"",order:"stored",size:"20",page:1,filters:[],mode:"all",count:"100",start:"1",seed:"42",initialized:false};
export function createReview(panel,{el,field,request}){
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
    function invalidate(){last=null;previous.disabled=next.disabled=true;results.replaceChildren();results.scrollTop=0;position.textContent=session.sets.length?"Loading…":"No selection";updateTitles();el("p",session.sets.length?"Loading matching prompts…":"Select a saved dataset to review.",results);}
    function showError(message){invalidate();results.replaceChildren();el("p","Review unavailable: "+message,results).setAttribute("role","alert");}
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
            const details=el("details","",card);el("summary","Metadata",details);
            el("pre",JSON.stringify(row.metadata,null,2),details).style.cssText="white-space:pre-wrap;overflow-wrap:anywhere";
        }
    }
    const scope=createScope(filters,{el,field,request,review:true,session,getInputs:()=>({sets:[...session.sets],query:query.value,order:order.value,page:session.page,page_size:Number(size.value)}),getOptions:()=>({}),isLLM:()=>false,onResult:render,onInvalid:invalidate,onFilterChange:()=>{session.page=1;},onError:showError});
    function change(discovery=false){session.page=1;scope.schedule(discovery);}
    query.oninput=()=>{session.query=query.value;change();};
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
    invalidate();
    return {refresh,updateSets,close(){closed=true;scope.close();}};
}
