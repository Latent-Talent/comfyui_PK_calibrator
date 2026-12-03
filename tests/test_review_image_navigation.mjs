import {test} from "node:test";
import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
const source=await readFile(new URL("../web/review_image_navigation.js",import.meta.url),"utf8");
const {canFindImage,findAdjacentImage}=await import("data:text/javascript;base64,"+Buffer.from(source).toString("base64"));
const row=id=>({civitai_image_id:id});
const pages=[
    {page:1,pages:3,matched:7,rows:[row(1),row(null),row(2)]},
    {page:2,pages:3,matched:7,rows:[row(null),row(null)]},
    {page:3,pages:3,matched:7,rows:[row(3),row(null)]}
];
test("navigate within a page and skip non-image rows",async()=>{
    const next=await findAdjacentImage(pages[0],0,1,()=>{throw Error("No fetch expected");});
    assert.equal(next.index,2);
    assert.equal(canFindImage(pages[0],0,-1),false);
});
test("navigate forward and backward over image-free pages",async()=>{
    const load=async page=>pages[page-1];
    assert.deepEqual(await findAdjacentImage(pages[0],2,1,load),{data:pages[2],index:0});
    assert.deepEqual(await findAdjacentImage(pages[2],0,-1,load),{data:pages[0],index:2});
    assert.equal(await findAdjacentImage(pages[2],0,1,load),null);
});
test("abort navigation on close or changed result count",async()=>{
    let alive=true;
    assert.equal(await findAdjacentImage(pages[0],2,1,async page=>{alive=false;return pages[page-1];},()=>alive),null);
    await assert.rejects(findAdjacentImage(pages[0],2,1,async()=>({...pages[1],matched:6})),/results changed/i);
});
