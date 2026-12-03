// Shared native counted autocomplete and polarity chips.
import {tip,fieldTip} from "./setting_help.js";

export function createWordTags(parent,{el,field,session,onChange,onSearch,context="metadata-filtered input"}){
    session.wordTags??=[];
    session.wordQuery??="";
    const section=el("div","",parent);section.className="pk-word-tags";
    const head=el("div","",section);head.className="pk-head pk-filter-heading";
    el("h3","Word tags",head);
    const clear=el("button","Clear tags",head);
    const selected=el("div","",section);selected.className="pk-word-selected";
    selected.setAttribute("aria-label","Selected word tags");
    const input=field(section,"Search words","input",session.wordQuery);
    input.maxLength=128;input.placeholder="Type to find a word…";input.autocomplete="off";
    fieldTip(input,"Search whole words in the "+context+". Each count is the number of prompt memberships containing the word, before tags are applied.");
    const suggestions=el("div","",section);suggestions.className="pk-word-suggestions";suggestions.hidden=true;
    suggestions.setAttribute("role","group");suggestions.setAttribute("aria-label","Matching words");
    const status=el("p","",section);status.className="pk-word-hint";status.setAttribute("role","status");
    let locked=false,counts={},items=[],base=null,matched=null,pending=false,active=-1;
    const fmt=n=>Number(n).toLocaleString();
    function drawTags(){
        selected.replaceChildren();
        for(const tag of session.wordTags){
            const chip=el("div","",selected);chip.className="pk-word-chip";
            const positive=tag.polarity==="include";chip.dataset.polarity=tag.polarity;
            const toggle=el("button",positive?"+":"−",chip);toggle.classList.add("pk-word-toggle");
            toggle.disabled=locked;toggle.setAttribute("aria-label",(positive?"Include ":"Exclude ")+tag.word+"; toggle polarity");
            toggle.setAttribute("aria-pressed",String(positive));
            tip(toggle,positive?"Positive: require this word. Click to exclude.":"Negative: exclude this word. Click to include.");
            toggle.onclick=()=>{tag.polarity=positive?"exclude":"include";drawTags();onChange();};
            const caption=el("span",tag.word+" ("+(Object.hasOwn(counts,tag.word)?fmt(counts[tag.word]):"…")+")",chip);
            caption.className="pk-word-label";
            const remove=el("button","×",chip);remove.classList.add("pk-word-remove");
            remove.disabled=locked;remove.setAttribute("aria-label","Remove "+tag.word);
            tip(remove,"Remove this tag.");
            remove.onclick=()=>{session.wordTags=session.wordTags.filter(t=>t!==tag);drawTags();onChange();};
        }
        clear.disabled=locked||!session.wordTags.length;
    }
    function addWord(item){
        if(locked||session.wordTags.length>=50||session.wordTags.some(t=>t.word===item.word))return;
        session.wordTags.push({word:item.word,polarity:"include"});counts[item.word]=item.count;
        input.value="";session.wordQuery="";items=[];active=-1;
        drawTags();drawSuggestions();onChange();input.focus();
    }
    function drawSuggestions(){
        suggestions.replaceChildren();
        const list=items.filter(item=>!session.wordTags.some(t=>t.word===item.word));
        suggestions.hidden=locked||!input.value.trim()||!list.length;
        list.forEach((item,i)=>{
            const button=el("button","",suggestions);button.classList.add("pk-word-option");
            if(i===active)button.classList.add("pk-word-active");
            button.disabled=locked||session.wordTags.length>=50;
            el("span",item.word,button);el("span",fmt(item.count),button);
            button.onclick=()=>addWord(item);
        });
        status.textContent=locked?"Word tags locked while processing.":pending?"Searching prompts…":
            base===null?"Select datasets to search their vocabulary.":
            session.wordTags.length>=50?"50-tag limit reached.":
            input.value.trim()&&!list.length?"No matching unselected words. Counts use the "+context+".":
            fmt(matched??base)+" / "+fmt(base)+" prompt memberships match. + requires every positive word; − excludes any negative word.";
    }
    input.oninput=()=>{
        session.wordQuery=input.value;items=[];active=-1;pending=!!input.value.trim();
        drawSuggestions();onSearch();
    };
    input.onkeydown=e=>{
        const list=items.filter(item=>!session.wordTags.some(t=>t.word===item.word));
        if(e.key==="Escape"&&!suggestions.hidden){e.preventDefault();e.stopPropagation();suggestions.hidden=true;return;}
        if(!list.length||locked)return;
        if(e.key==="ArrowDown"||e.key==="ArrowUp"){
            e.preventDefault();active=e.key==="ArrowDown"?Math.min(active+1,list.length-1):Math.max(active-1,0);
            drawSuggestions();suggestions.children[active]?.scrollIntoView({block:"nearest"});
        }else if(e.key==="Enter"){
            e.preventDefault();addWord(list[Math.max(0,active)]);
        }
    };
    clear.onclick=()=>{session.wordTags=[];drawTags();onChange();};
    function update(result){
        if(!result)return;
        counts=Object.assign(Object.create(null),result.counts||{});base=result.base;matched=result.matched??null;
        items=result.suggestions||[];pending=false;active=-1;drawTags();drawSuggestions();
    }
    function invalidate(){
        items=[];base=null;matched=null;counts=Object.create(null);pending=false;active=-1;
        drawTags();drawSuggestions();
    }
    function error(message){
        pending=false;items=[];drawSuggestions();status.textContent=message;
    }
    function setLocked(value){locked=value;input.disabled=value;drawTags();drawSuggestions();}
    counts=Object.create(null);drawTags();drawSuggestions();
    return {settings:()=>({word_tags:session.wordTags.map(t=>({...t}))}),query:()=>session.wordQuery,
            update,invalidate,error,setLocked};
}
