import test from "node:test";
import assert from "node:assert/strict";
import {PHI, GOLDEN_GEOMETRY, defaultGoldenGuide, goldenTransform} from "../web/guides.mjs";
import {defaultState, readState, History} from "../web/state.mjs";

const near=(a,b)=>assert.ok(Math.abs(a-b)<1e-9,`${a} != ${b}`);

test("golden rectangle uses exact ratio and a continuous quarter-circle spiral",()=>{
  const g=GOLDEN_GEOMETRY;
  near(g.width/g.height,PHI);
  assert.equal(g.squares.length,12);
  assert.equal(g.arcs.length,12);
  for(let i=0;i<g.squares.length;i++){
    const q=g.squares[i],a=g.arcs[i];
    near(q.width,q.height);near(q.width,a.radius);
    assert.ok(q.x>=-1e-9&&q.y>=-1e-9&&q.x+q.width<=PHI+1e-9&&q.y+q.height<=1+1e-9);
    if(i){
      near(g.squares[i-1].width/q.width,PHI);
      near(g.arcs[i-1].end[0],a.start[0]);
      near(g.arcs[i-1].end[1],a.start[1]);
    }
    near(Math.hypot(a.end[0]-a.start[0],a.end[1]-a.start[1]),Math.SQRT2*a.radius);
  }
  assert.equal((g.path.match(/ A /g)||[]).length,12);
});

test("uniform fitting respects landscape, portrait, arbitrary angle and flips",()=>{
  for(const [w,h] of [[1600,900],[900,1600],[1024,1024]]){
    for(const angle of [0,30,90,137,180,270,360]){
      const k={...defaultGoldenGuide(),golden_angle:angle};
      const {scale,transform}=goldenTransform(w,h,k);
      const rad=angle*Math.PI/180,c=Math.abs(Math.cos(rad)),s=Math.abs(Math.sin(rad));
      const bw=scale*(PHI*c+s),bh=scale*(PHI*s+c);
      assert.ok(bw<=w+1e-9&&bh<=h+1e-9);
      assert.ok(Math.abs(bw-w)<1e-9||Math.abs(bh-h)<1e-9);
      assert.equal(goldenTransform(w,h,{...k,golden_flip_x:true,golden_flip_y:true}).scale,scale);
      assert.ok(transform.includes("rotate("+angle+")"));
      const flipped=goldenTransform(w,h,{...k,golden_scale:1.5,golden_x:.2,golden_y:.8,golden_flip_x:true});
      near(flipped.scale,scale*1.5);
      assert.ok(flipped.transform.startsWith("translate("+w*.2+" "+h*.8+")"));
      assert.ok(flipped.transform.includes("scale(-"));
    }
  }
});

test("grid and golden guide are independent, saved and migrated",()=>{
  const s=defaultState(),history=new History();
  assert.equal(s.settings.show_guides,true);
  assert.equal(s.settings.show_golden,false);
  const before=JSON.stringify(s);
  Object.assign(s.settings,{show_guides:false,show_golden:true,golden_angle:127,
    golden_flip_x:true,golden_scale:1.35,golden_x:.2,golden_y:.7,golden_rectangles:false});
  const after=JSON.stringify(s);
  history.remember(before,after);
  assert.deepEqual(readState(after),s);
  assert.equal(readState(history.undo(after)).settings.show_golden,false);
  const old=readState({version:1,width:1248,height:832,regions:[],settings:{show_guides:false}});
  assert.equal(old.settings.show_guides,false);assert.equal(old.settings.show_golden,false);
  assert.equal(old.settings.golden_angle,0);
});
