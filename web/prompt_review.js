import {createScope} from "./prompt_scope.js";
import {fieldTip,tip} from "./setting_help.js";
const session={sets:[],query:"",order:"stored",size:"20",page:1,filters:[],mode:"all",count:"100",start:"1",seed:"42"};
export function createReview(panel,{el,field,request}){
    el("p","Browse saved prompts and inspect their metadata. Review never changes a dataset or runs a model.",panel);
    const head=el("div","",panel);head.className="pk-head";el("h3","Saved sets",head);
    const reload=el("button","Refresh",head);
    const list=el("div","",panel);list.className="pk-scroll-list";list.style.cssText="max-height:160px;overflow-y:auto;display:grid;gap:6px";
    const query=field(panel,"Search prompt text","input",session.query);query.maxLength=1000;query.placeholder="Search for a word or phrase";
    fieldTip(query,"Case-insensitive literal substring search, combined with metadata filters.");
    const grid=el("div","",panel);grid.className="pk-grid";
    const order=field(grid,"Sort","select",session.order,["stored","popular","shortest","longest"]);
    for(const o of order.options)o.textContent={stored:"Dataset order",popular:"Popularity",shortest:"Shortest text",longest:"Longest text"}[o.value];
    const size=field(grid,"Prompts per page","select",session.size,["10","20","50"]);
    fieldTip(order,"Sort matches by stored membership order, popularity or character length.");
    fieldTip(size,"Number of prompts displayed per page.");
    const filters=el("div","",panel);
    const nav=el("div","",panel);nav.className="pk-actions";
    const previous=el("button","Previous",nav),position=el("span","",nav),next=el("button","Next",nav);
    previous.disabled=next.disabled=true;
    const results=el("div","",panel);results.style.cssText="display:grid;gap:10px";
    let closed=false,last=null;
    function invalidate(){last=null;previous.disabled=next.disabled=true;results.replaceChildren();position.textContent="";}
    function render(data){
        last=data;session.page=data.page;position.textContent="Page "+data.page+" of "+data.pages;
        previous.disabled=data.page<=1;next.disabled=data.page>=data.pages;
        results.replaceChildren();
        if(!data.rows.length)el("p","No matching prompts.",results);
        for(const [i,row] of data.rows.entries()){
            const card=el("article","",results);card.style.cssText="border:1px solid var(--border-color,#666);border-radius:6px;padding:10px";
            const h=el("div","",card);h.className="pk-head";
            el("strong","#"+((data.page-1)*Number(size.value)+i+1)+" · "+row.metadata.input_set,h);
            const copy=el("button","Copy prompt",h);tip(copy,"Copy the full prompt text.");
            copy.onclick=async()=>{try{await navigator.clipboard.writeText(row.prompt);copy.textContent="Copied";}catch(e){copy.textContent="Copy unavailable";}};
            el("p",(row.metadata.content_rating||"Unrated")+" · "+(row.metadata.source||"Unknown source")+(row.metadata.base_model?" · "+row.metadata.base_model:""),card);
            const text=el("p",row.prompt,card);text.style.cssText="white-space:pre-wrap;overflow-wrap:anywhere;user-select:text";
            const details=el("details","",card);el("summary","Metadata",details);
            el("pre",JSON.stringify(row.metadata,null,2),details).style.cssText="white-space:pre-wrap;overflow-wrap:anywhere";
        }
    }
    const scope=createScope(filters,{el,field,request,review:true,session,getInputs:()=>({sets:[...session.sets],query:query.value,order:order.value,page:session.page,page_size:Number(size.value)}),getOptions:()=>({}),isLLM:()=>false,onResult:render,onInvalid:invalidate});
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
        list.replaceChildren();
        if(!items.length)el("p","No saved sets.",list);
        for(const item of items){
            const label=el("label","",list);label.style.cssText="flex-direction:row;align-items:center";
            const input=el("input","",label);input.type="checkbox";input.checked=session.sets.includes(item.name);
            el("span",item.name+" — "+item.count+" prompts"+(item.incomplete?" (incomplete)":""),
                label);
            input.onchange=()=>{session.sets=input.checked?[...session.sets,item.name]:session.sets.filter(n=>n!==item.name);change(true);};
        }
        if(old!==session.sets.join("\0"))change(true);
    }
    async function refresh(){try{const d=await request("/sets");if(!closed){updateSets(d.sets);scope.schedule(true);}}catch(e){if(!closed)results.textContent=e.message;}}
    reload.onclick=refresh;
    return {refresh,updateSets,close(){closed=true;scope.close();}};
}
