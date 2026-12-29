/* Isolated Comfy widget fixture: actual editor and extension, stub graph and HTTP catalog. */
import assert from "node:assert/strict";
import {readFile,mkdir} from "node:fs/promises";
import {resolve,dirname} from "node:path";
import {fileURLToPath,pathToFileURL} from "node:url";
import {spawnSync} from "node:child_process";

const root=resolve(dirname(fileURLToPath(import.meta.url)),".."),artifacts=resolve(root,"tests/artifacts");
await mkdir(artifacts,{recursive:true});
const {chromium}=await import(process.env.PLAYWRIGHT_MODULE?pathToFileURL(process.env.PLAYWRIGHT_MODULE).href:"playwright");
const fixture=`<!DOCTYPE html><meta charset="utf-8"><style>body{background:#111;padding:18px;margin:0;font:14px sans-serif;color:#ddd}#host{width:940px;height:740px;display:grid;grid-template-rows:minmax(0,1fr);min-width:0;min-height:0}#widget-slot{display:grid;grid-template-rows:minmax(0,1fr);min-width:0;min-height:0}#widget-native-host{display:flex;flex-direction:column;min-width:0;min-height:0}</style>
<div id="host"><div id="widget-slot"><div id="widget-native-host"></div></div></div><script type="module">
const ext=[];window.app={registerExtension(e){ext.push(e)}};
await import("/web/moss_composition.js");
const {defaultState}=await import("/web/state.mjs");
class Node {
  constructor(){this.size=[0,0];this.widgets=[{name:"composition",value:JSON.stringify(defaultState()),options:{}}];this.onNodeCreated()}
  addDOMWidget(name,type,element,options){document.querySelector("#widget-native-host").append(element);const w={name,type,element,options,computeLayoutSize:()=>({minWidth:0,minHeight:options.getMinHeight?.()??50})};this.widgets.push(w);this.editorWidget=w;return w}
  setSize(v){
    this.size=[...v];const host=document.querySelector("#host"),slot=document.querySelector("#widget-slot");
    host.style.width=v[0]+"px";host.style.height=v[1]+"px";
    // Mirror ComfyUI's fixed versus growable widget row contract.
    slot.style.height=(this.editorWidget?.computeSize?this.editorWidget.computeSize(v[0])[1]:v[1])+"px";
  }
  setDirtyCanvas(){}
  save(){return {size:[...this.size],widgets_values:this.widgets.filter(w=>w.options?.serialize!==false).map(w=>w.value)}}
  configure(data){this.widgets[0].value=data.widgets_values[0];if(data.size)this.setSize(data.size);this.onConfigure(data)}
}
for(const e of ext)await e.beforeRegisterNodeDef(Node,{name:"MOSSImageComposition"});
window.node=new Node();window.editor=node._mossComposition;window.ready=true;
</script>`;
async function serve(route){
  const req=route.request(),url=new URL(req.url());
  let status=200;
  try{
    let data,type="text/javascript";
    if(url.pathname==="/"){data=fixture;type="text/html"}
    else if(url.pathname==="/scripts/app.js")data="export const app=window.app";
    else if(url.pathname==="/scripts/api.js")data="export const api={fetchApi:(path,opts)=>fetch(path,opts),apiURL:path=>path}";
    else if(/^\/web\/[\w.-]+$/.test(url.pathname)){data=await readFile(resolve(root,url.pathname.slice(1)));if(url.pathname.endsWith(".css"))type="text/css"}
    else if(url.pathname==="/moss_composition/catalog"){data=JSON.stringify({loras:["moss/character.safetensors","moss/style.safetensors"],embeddings:["artist_embeddings/table.safetensors"],snapref:["snapref_moss_v4.safetensors"],images:["fox.png","rabbit.png"]});type="application/json"}
    else if(url.pathname==="/upload/image"){data=JSON.stringify({name:"uploaded.png",subfolder:"moss_composition",type:"input"});type="application/json"}
    else if(url.pathname==="/view"){data=Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jJ1sAAAAASUVORK5CYII=","base64");type="image/png"}
    else if(url.pathname==="/moss_composition/concepts"){data=JSON.stringify({concepts:["concept_a","concept_b"],matched:2,next_offset:null,standalone:false});type="application/json"}
    else if(url.pathname==="/moss_composition/compile"){
      const body=req.postData()||"";
      const proc=spawnSync(process.env.PYTHON||"python",["-c","import json,sys; from composition import compile_state; print(json.dumps(compile_state(json.load(sys.stdin)['composition'])))"],{cwd:root,input:body,encoding:"utf8"});
      if(proc.status!==0){status=400;data=JSON.stringify({error:proc.stderr});}else data=proc.stdout;
      type="application/json";
    }else{status=404;data="not found";type="text/plain"}
    await route.fulfill({status,contentType:type,body:data})
  }catch(e){await route.fulfill({status:500,body:String(e)})}
}
let browser;
try{
  browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:["--no-sandbox","--disable-dev-shm-usage","--disable-gpu"]});
  const page=await browser.newPage({viewport:{width:1150,height:1130}});
  const errors=[];page.on("pageerror",e=>errors.push(e.message));
  await page.route("http://moss-fixture.test/**",serve);
  await page.goto("http://moss-fixture.test/");
  await page.waitForFunction("window.ready && editor.catalogLoaded");
  const btn=(name)=>page.getByRole("button",{name,exact:true});
  const state=()=>page.evaluate(()=>JSON.parse(node.widgets[0].value));
  const measured=()=>page.evaluate(()=>{
    const rect=s=>{const e=document.querySelector(s),r=e.getBoundingClientRect();return {x:r.x,y:r.y,w:r.width,h:r.height,bottom:r.bottom,scroll:e.scrollHeight,client:e.clientHeight}};
    return {node:node.size,host:rect("#host"),root:rect(".moss-composition"),header:rect(".mc-header"),footer:rect(".mc-footer"),
            board:rect(".mc-board"),canvas:rect(".mc-canvas"),panel:rect(".mc-panel"),layers:rect(".mc-layers"),
            sizing:node.editorWidget.computeLayoutSize(),fixed:typeof node.editorWidget.computeSize==="function"};
  });
  const near=(a,b,label)=>assert.ok(Math.abs(a-b)<2,label+": "+a+" != "+b);
  const bounds=m=>{
    near(m.root.h,m.host.h,"editor fills graph row");near(m.root.y,m.host.y,"editor top");
    assert.ok(m.header.y>=m.root.y&&m.footer.bottom<=m.root.bottom+1,"header/footer clipped");
    assert.ok(m.board.h>30&&m.panel.h>30,"canvas and inspector need usable height");
    assert.equal(m.fixed,false,"fixed computeSize prevents manual vertical growth");
  };
  const initial=await measured();bounds(initial);assert.equal(initial.sizing.maxHeight,undefined);
  const mp=page.getByLabel("Target megapixels",{exact:true});
  await mp.fill("1.2");await mp.press("Tab");
  assert.equal(await mp.inputValue(),"1.2");
  await mp.focus();await mp.press("ArrowUp");await mp.press("Tab");
  assert.equal(Number(await mp.inputValue()),1.3);
  assert.equal((await state()).settings.target_mp,1.3);
  assert.equal(await page.locator(".mc-guides .mc-guide").count(),4);
  await btn("Advanced").click();
  await page.locator("summary").filter({hasText:/^Composition guides/}).click();
  await page.getByLabel("Columns",{exact:true}).fill("5");await page.getByLabel("Columns",{exact:true}).press("Tab");
  assert.equal(await page.locator(".mc-guides .mc-guide").count(),6);
  await page.getByLabel("Show golden ratio spiral",{exact:true}).check();
  assert.equal(await page.locator(".mc-golden-guide").isVisible(),true);
  assert.equal(await page.locator(".mc-golden-squares rect").count(),12);
  await page.getByLabel("Show composition grid",{exact:true}).uncheck();
  assert.equal(await page.locator(".mc-guides").isVisible(),false);
  assert.equal(await page.locator(".mc-golden-guide").isVisible(),true);
  await page.getByLabel("Rotation (°)",{exact:true}).fill("90");
  await page.getByLabel("Rotation (°)",{exact:true}).press("Tab");
  await page.getByLabel("Flip horizontal",{exact:true}).check();
  assert.equal((await state()).settings.golden_angle,90);
  assert.equal((await state()).settings.golden_flip_x,true);
  assert.match(await page.locator(".mc-golden-guide > g").getAttribute("transform"),/rotate\(90\) scale\(-/);
  await page.getByLabel("Show construction squares",{exact:true}).uncheck();
  assert.equal(await page.locator(".mc-golden-squares").isVisible(),false);
  await page.getByLabel("Show golden ratio spiral",{exact:true}).uncheck();
  assert.equal(await page.locator(".mc-golden-guide").isVisible(),false);
  await page.getByLabel("Show composition grid",{exact:true}).check();
  await page.locator("summary").filter({hasText:/^SnapRef settings/}).click();
  await page.getByLabel("Total reference token budget",{exact:false}).fill("4096");
  await page.getByLabel("Total reference token budget",{exact:false}).press("Tab");
  assert.equal((await state()).settings.snapref_token_budget,4096);
  await btn("Scene").click();
  await page.getByLabel("Positive prompt",{exact:true}).fill("Evening in a bookstore");
  await page.getByLabel("Negative prompt",{exact:true}).fill("blurry");
  await page.getByLabel("Medium / genre / style (meta)",{exact:true}).fill("illustration, watercolor");
  await btn("+ Draw region").click();
  const box=await page.locator(".mc-canvas").boundingBox();assert.ok(box.width>200&&box.height>200);
  await page.mouse.move(box.x+box.width*.1,box.y+box.height*.15);await page.mouse.down();
  await page.mouse.move(box.x+box.width*.55,box.y+box.height*.85,{steps:8});await page.mouse.up();
  let s=await state();assert.equal(s.regions.length,1);assert.equal(s.summary.caption,"Evening in a bookstore");
  await page.getByLabel("Name",{exact:true}).fill("Character A");
  await page.getByLabel("Positive prompt",{exact:true}).fill("A fox in a brown hoodie");
  await page.getByLabel("Negative prompt",{exact:true}).fill("blue fur");
  await page.getByLabel("Regional palette",{exact:true}).fill("#ab7044, ivory");
  await page.locator("summary").filter({hasText:/^LoRAs/}).click();
  await btn("+ Add LoRA").click();
  await page.getByLabel("Model file",{exact:true}).fill("moss/character.safetensors");
  await page.getByLabel("Model file",{exact:true}).press("Tab");
  await btn("+ Add LoRA").click();
  await page.getByLabel("Model file",{exact:true}).last().fill("moss/style.safetensors");
  await page.getByLabel("Model file",{exact:true}).last().press("Tab");
  s=await state();assert.equal(s.regions[0].loras.length,2);assert.equal(s.regions[0].loras[1].file,"moss/style.safetensors");
  await page.locator("summary").filter({hasText:/^Embeddings/}).click();
  await btn("+ Add embedding").click();
  await page.getByLabel("Model file",{exact:true}).last().fill("artist_embeddings/table.safetensors");
  await page.getByLabel("Model file",{exact:true}).last().press("Tab");
  await btn("Search").click();await btn("concept_a").click();
  s=await state();assert.equal(s.regions[0].embeddings[0].concepts,"concept_a");
  await page.locator("summary").filter({hasText:/^SnapRef/}).click();
  await page.locator("details").filter({has:page.locator("summary").filter({hasText:/^SnapRef/})}).getByLabel("Enabled",{exact:true}).check();
  await page.getByLabel("SnapRef adapter",{exact:true}).fill("snapref_moss_v4.safetensors");
  await page.getByLabel("SnapRef adapter",{exact:true}).press("Tab");
  await btn("+ Add reference").click();
  await page.locator(".mc-panel input[type=file]").setInputFiles({name:"ref.png",mimeType:"image/png",buffer:Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jJ1sAAAAASUVORK5CYII=","base64")});
  await page.waitForFunction(()=>JSON.parse(editor.snapshot()).regions[0].snapref.images[0].file==="moss_composition/uploaded.png");
  await btn("Scene").click();
  await page.locator("summary").filter({hasText:/^Global LoRAs/}).click();
  await btn("+ Add LoRA").click();
  await page.getByLabel("Model file",{exact:true}).fill("moss/style.safetensors");
  await page.getByLabel("Model file",{exact:true}).press("Tab");
  s=await state();assert.equal(s.summary.loras[0].file,"moss/style.safetensors");
  await btn("Region").click();
  await btn("Duplicate").click();s=await state();assert.equal(s.regions.length,2);assert.notEqual(s.regions[0].id,s.regions[1].id);
  await page.getByLabel("Name",{exact:true}).fill("Character B");
  await btn("Undo").click();s=await state();assert.equal(s.regions[1].name,"Character A copy");
  await btn("Redo").click();s=await state();assert.equal(s.regions[1].name,"Character B");
  await page.getByLabel("Type",{exact:true}).selectOption("text");
  await page.getByLabel("Exact visible text",{exact:true}).fill("HELLO\nWORLD");
  await page.getByLabel("Positive prompt",{exact:true}).fill("Handlettered title");
  // Tab changes and opened details must not resize the graph or drawing board.
  const before=await measured();bounds(before);
  await btn("Preview").click();
  await page.waitForFunction(()=>document.querySelector(".mc-code")?.textContent.includes("abs_centralized"));
  const native=JSON.parse(await page.locator(".mc-code").first().textContent());assert.equal(native.items[1].text,"HELLO\nWORLD");assert.deepEqual(native.items[0].palette,["#ab7044","ivory"]);
  const preview=await measured();bounds(preview);near(preview.root.h,before.root.h,"preview node height");near(preview.board.h,before.board.h,"preview board height");
  await btn("Scene").click();const scene=await measured();bounds(scene);near(scene.board.h,before.board.h,"scene board height");
  await btn("Region").click();
  // Expand every section and verify overflow is handled by the panel.
  await page.locator(".mc-panel details").evaluateAll(ds=>ds.forEach(d=>d.open=true));
  const expanded=await measured();bounds(expanded);near(expanded.root.h,before.root.h,"expanded node height");near(expanded.board.h,before.board.h,"expanded board height");
  assert.ok(expanded.panel.scroll>expanded.panel.client,"expanded inspector should scroll");
  // Portrait ratio keeps the canvas height-limited at both node heights.
  await page.getByTitle("Aspect ratio").selectOption("2:3");
  await page.waitForTimeout(100);const short=await measured();
  await page.evaluate(()=>node.setSize([node.size[0],node.size[1]+240]));
  await page.waitForTimeout(100);const taller=await measured();bounds(taller);
  near(taller.root.w,short.root.w,"vertical resize width");near(taller.root.h-short.root.h,240,"vertical resize height");
  assert.ok(taller.board.h>short.board.h+100,"board should gain vertical space");
  assert.ok(taller.canvas.h>short.canvas.h+50,"canvas should grow vertically");
  await page.evaluate(()=>node.setSize([node.size[0]+110,node.size[1]]));
  await page.waitForTimeout(100);const wider=await measured();bounds(wider);
  near(wider.root.w-taller.root.w,110,"horizontal resize width");
  near(wider.root.h,taller.root.h,"horizontal resize height");
  await page.screenshot({path:resolve(artifacts,"resized.png")});
  await page.evaluate(()=>node.setSize([600,750]));
  await page.waitForTimeout(100);const narrow=await measured();bounds(narrow);
  await page.evaluate(()=>node.setSize([920,790]));
  await page.waitForTimeout(100);
  await btn("Preview").click();await page.waitForFunction(()=>document.querySelector(".mc-code")?.textContent.includes("abs_centralized"));
  await page.screenshot({path:resolve(artifacts,"preview.png")});
  const saved=await page.evaluate(()=>node.save());
  assert.equal(saved.widgets_values.length,1);assert.equal(JSON.parse(saved.widgets_values[0]).regions.length,2);
  await page.evaluate(data=>node.configure(data),saved);assert.equal(await page.locator(".mc-box").count(),2);
  const restored=await measured();bounds(restored);assert.deepEqual(restored.node,saved.size);
  await page.locator(".mc-layer").filter({hasText:"Character A"}).click();await page.screenshot({path:resolve(artifacts,"editor.png")});
  assert.deepEqual(errors,[]);
  console.log("Browser smoke passed: drawing, prompts, multiple LoRAs, embedding search, duplication, undo/redo, native preview, workflow serialization");
}finally{if(browser)await browser.close();}
