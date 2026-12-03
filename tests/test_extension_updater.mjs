import {test} from "node:test";
import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
const source=await readFile(new URL("../web/extension_updater.js",import.meta.url),"utf8");
const {createUpdater}=await import("data:text/javascript;base64,"+Buffer.from(source).toString("base64"));

function fixture(status){
    const nodes=[];
    const calls=[];
    const el=(tag,text,parent)=>{
        const node={tag,textContent:text,parent,hidden:false,disabled:false,dataset:{},style:{},
            classList:{add(){}},setAttribute(){}};
        nodes.push(node);
        return node;
    };
    const request=async(path,data)=>{
        calls.push([path,data]);
        if(path==="/update/check")return status;
        if(path==="/update/install")return {status:"restart_required"};
        throw new Error("Unexpected request "+path);
    };
    const updater=createUpdater({}, {el,request});
    const button=name=>nodes.find(n=>n.tag==="button"&&n.textContent===name);
    return {updater,button,calls};
}

test("restart-required check shows Restart and hides other actions",async()=>{
    const {updater,button}=fixture({status:"restart_required"});
    try{
        updater.start();
        await Promise.resolve();
        assert.equal(button("Restart").hidden,false);
        assert.equal(button("Restart").style.display,"inline-flex");
        assert.equal(button("Restart").disabled,false);
        assert.equal(button("Check").hidden,true);
        assert.equal(button("Update").hidden,true);
    }finally{updater.close();}
});

test("successful installation immediately replaces Update with Restart",async()=>{
    const {updater,button,calls}=fixture({status:"available",can_update:true,installed:"a".repeat(40),latest:"b".repeat(40)});
    const original=globalThis.confirm;
    globalThis.confirm=()=>true;
    try{
        updater.start();
        await Promise.resolve();
        assert.equal(button("Restart").hidden,true);
        await button("Update").onclick();
        assert.equal(calls.at(-1)[0],"/update/install");
        assert.equal(button("Update").hidden,true);
        assert.equal(button("Restart").hidden,false);
        assert.equal(button("Restart").disabled,false);
    }finally{globalThis.confirm=original;updater.close();}
});
