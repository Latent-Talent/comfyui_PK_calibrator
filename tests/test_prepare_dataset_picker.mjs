import {test} from "node:test";
import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
const code=await readFile(new URL("../web/prepare_dataset_picker.js",import.meta.url),"utf8");
const {availableDatasets}=await import("data:text/javascript;base64,"+Buffer.from(code).toString("base64"));
const sets=[{name:"Zebra",count:7},{name:"Animals",count:20},{name:"Animal draft",incomplete:true},{name:"Animal portraits",count:40}];
test("only unadded complete sets appear, sorted by name",()=>{
    assert.deepEqual(availableDatasets(sets,["Animals"]).map(x=>x.name),["Animal portraits","Zebra"]);
});
test("search ignores case and surrounding whitespace",()=>{
    assert.deepEqual(availableDatasets(sets,[],"  ANIMAL ").map(x=>x.name),["Animal portraits","Animals"]);
    assert.deepEqual(availableDatasets(sets,[],"absent"),[]);
});
test("removed datasets return to picker and saved list is unchanged",()=>{
    const before=JSON.stringify(sets);
    assert.equal(availableDatasets(sets,["Zebra","Animals","Animal portraits"]).length,0);
    assert.deepEqual(availableDatasets(sets,["Animals","Animal portraits"]).map(x=>x.name),["Zebra"]);
    assert.equal(JSON.stringify(sets),before);
});
