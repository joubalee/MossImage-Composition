import test from "node:test";
import assert from "node:assert/strict";
import {defaultState,newRegion,readState,resolution,point,boxFromPoints,moveGroup,resizeBox,alignRegions,duplicate,History} from "../web/state.mjs";
test("state round trip, independent identities, template duplication",()=>{
  const s=defaultState(),r=newRegion(s);s.regions.push(r);const copy=duplicate(r,s);s.regions.push(copy);
  assert.notEqual(copy.id,r.id);copy.loras.push({file:"a",strength:1});assert.equal(r.loras.length,0);
  assert.deepEqual(readState(JSON.stringify(s)),s);
  assert.throws(()=>readState({...s,regions:[r,r]}),/Invalid region/);
});
test("dimensions, snapping, reverse drawing and edges",()=>{
  assert.deepEqual(resolution("3:2",1.572864),[1536,1024]);const s=defaultState();
  assert.deepEqual(point([.05,.05],s),[.046875,.046875]);
  assert.deepEqual(point([.05,.05],s,true),[.05,.05]);
  assert.deepEqual(boxFromPoints([.8,.7],[.1,.2],s),[.1,.2,.8,.7]);
  assert.equal(boxFromPoints([.1,.2],[.1,.2],s),null);
  const box=resizeBox([.1,.2,.8,.7],"nw",[1,1],s);assert.ok(box[0]<box[2]&&box[1]<box[3]);
});
test("group motion and locked align",()=>{
  const moved=moveGroup([[0,0,.25,.25],[.5,.5,1,1]],.3,-.3);assert.deepEqual(moved,[[0,0,.25,.25],[.5,.5,1,1]]);
  const rs=[{box:[.1,.2,.3,.4],locked:false},{box:[.6,.3,.8,.5],locked:false},{box:[0,0,.1,.1],locked:true}];
  alignRegions(rs,"left");assert.equal(rs[0].box[0],rs[1].box[0]);assert.deepEqual(rs[2].box,[0,0,.1,.1]);
});
test("undo redo and branch reset",()=>{const h=new History();h.remember("a","b");assert.equal(h.undo("b"),"a");assert.equal(h.redo("a"),"b");h.undo("b");h.remember("a","c");assert.equal(h.redo("c"),null)});
test("global and regional SnapRef migrate, duplicate and round-trip",()=>{
  const s=defaultState(),r=newRegion(s);s.regions.push(r);
  s.summary.loras.push({file:"scene.safetensors",strength:.5,enabled:true});
  s.summary.snapref.enabled=true;s.summary.snapref.images.push({file:"input.png",weight:1,role:"style"});
  r.snapref.enabled=true;r.snapref.images.push({file:"fox.png",weight:1,role:"char"});
  const copy=duplicate(r,s);copy.snapref.images[0].file="rabbit.png";
  assert.equal(r.snapref.images[0].file,"fox.png");
  assert.deepEqual(readState(JSON.stringify(s)),s);
  delete s.summary.snapref;delete r.snapref;
  const restored=readState(s);
  assert.equal(restored.summary.snapref.enabled,false);
  assert.equal(restored.regions[0].snapref.images.length,0);
});
test("target megapixels survive rounding, stepping, save/load, and undo",async()=>{
  const {setTargetResolution,setExactDimensions,guidePositions}=await import("../web/state.mjs");
  const s=defaultState(),history=new History();
  setTargetResolution(s,"3:2",1.25);
  assert.equal(s.settings.target_mp,1.25);
  assert.equal(s.settings.target_ratio,"3:2");
  assert.equal(s.width%16,0);assert.equal(s.height%16,0);
  assert.notEqual(s.width*s.height/1e6,s.settings.target_mp);
  let before=JSON.stringify(s);
  setTargetResolution(s,"3:2",1.3);history.remember(before,JSON.stringify(s));
  assert.equal(readState(JSON.stringify(s)).settings.target_mp,1.3);
  assert.equal(readState(history.undo(JSON.stringify(s))).settings.target_mp,1.25);
  setExactDimensions(s,1536,1024);
  assert.equal(s.settings.target_ratio,"3:2");
  assert.deepEqual(guidePositions(3),[1/3,2/3]);
  assert.deepEqual(guidePositions(1),[]);
  assert.equal(s.settings.guide_columns,3);
  assert.equal(s.settings.snapref_max_pixels,524288);
  assert.equal(s.settings.snapref_token_budget,0);
  const legacy=readState({version:1,width:1248,height:832,regions:[]});
  assert.equal(legacy.settings.guide_rows,3);assert.equal(legacy.settings.snapref_token_budget,0);
});
