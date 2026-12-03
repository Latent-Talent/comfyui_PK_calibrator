import {test} from "node:test";
import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
const code=await readFile(new URL("../web/prepare_allocation.js",import.meta.url),"utf8");
const {allocate}=await import("data:text/javascript;base64,"+Buffer.from(code).toString("base64"));

test("unlocked allocation remains proportional",()=>{
    assert.deepEqual(allocate(100,{A:100,B:200}),{A:33,B:67});
    assert.deepEqual(allocate(100,{A:100,B:100},{A:1,B:1},{name:"A",count:75}),{A:75,B:25});
});
test("slider changes only unlocked sources",()=>{
    const caps={A:100,B:100,C:100};
    assert.deepEqual(allocate(100,caps,{A:40,B:30,C:30},{name:"B",count:50},{A:40}),{A:40,B:50,C:10});
    assert.deepEqual(allocate(100,caps,null,{name:"B",count:90},{A:40}),{A:40,B:60,C:0});
});
test("multiple and zero locks are exact",()=>{
    assert.deepEqual(allocate(100,{A:100,B:100,C:100,D:100},null,null,{A:40,B:0,C:30}),{A:40,B:0,C:30,D:30});
});
test("target changes and resets preserve locks",()=>{
    assert.deepEqual(allocate(120,{A:100,B:100,C:100},null,null,{A:40}),{A:40,B:40,C:40});
    assert.deepEqual(allocate(50,{A:100,B:100,C:100},null,null,{A:40}),{A:40,B:5,C:5});
});
test("infeasible locks are not silently clamped",()=>{
    assert.equal(allocate(100,{A:20,B:100},null,null,{A:40}),null);
    assert.equal(allocate(30,{A:100,B:100},null,null,{A:40}),null);
    assert.equal(allocate(50,{A:100,B:100},null,null,{A:30,B:30}),null);
});
test("insufficient unlocked capacity and all locked produce shortfalls",()=>{
    assert.deepEqual(allocate(100,{A:100,B:10},null,null,{A:40}),{A:40,B:10});
    assert.deepEqual(allocate(100,{A:100,B:100},null,null,{A:40,B:40}),{A:40,B:40});
});
test("locked slider cannot override its quota",()=>{
    assert.deepEqual(allocate(100,{A:100,B:100},null,{name:"A",count:90},{A:40}),{A:40,B:60});
});
