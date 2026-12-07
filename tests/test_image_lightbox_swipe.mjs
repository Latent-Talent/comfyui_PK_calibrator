import {test} from "node:test";
import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
const source=await readFile(new URL("../web/image_lightbox_swipe.js",import.meta.url),"utf8");
const {swipeDirection,installImageSwipe}=await import("data:text/javascript;base64,"+Buffer.from(source).toString("base64"));
test("horizontal swipes cycle in the expected direction",()=>{
    assert.equal(swipeDirection(-100,10),1);
    assert.equal(swipeDirection(100,10),-1);
    assert.equal(swipeDirection(20,0),0);
    assert.equal(swipeDirection(60,100),0);
    assert.equal(swipeDirection(60,60),0);
});
test("swipes suppress link taps, ordinary taps and multi-touch do not navigate",()=>{
    const handlers={}, moves=[];
    const media={addEventListener:(type,fn)=>{handlers[type]=fn;}};
    installImageSwipe(media,direction=>moves.push(direction));
    const touch=(x,y=0,id=1)=>({clientX:x,clientY:y,identifier:id});
    let prevented=0;
    const start=(...touches)=>handlers.touchstart({touches});
    const end=(...changedTouches)=>handlers.touchend({touches:[],changedTouches,cancelable:true,preventDefault:()=>prevented++});
    start(touch(100));end(touch(0));
    start(touch(10));end(touch(11));
    start(touch(0),touch(10,0,2));end(touch(100));
    start(touch(0));handlers.touchcancel();end(touch(100));
    assert.deepEqual(moves,[1]);assert.equal(prevented,1);
});
