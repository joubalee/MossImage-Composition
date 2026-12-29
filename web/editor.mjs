import {defaultState,readState,newRegion,clone,uid,point,boxFromPoints,moveGroup,moveBox,resizeBox,alignRegions,
        setTargetResolution,setExactDimensions,guidePositions,RATIOS,MAX_CANVAS_MP,DEFAULT_REFERENCE_PIXELS,duplicate,parseList,History,clamp,activeAdapters} from "./state.mjs";
import { fitCanvasSize } from "./layout.mjs";
import { defaultGoldenGuide, GOLDEN_GEOMETRY, goldenTransform } from "./guides.mjs";

const MODES = [["auto","Auto · native JSON with regions"],["layout_json","Native layout JSON"],["caption","Prose caption"],["hybrid","Hybrid · prose + layout"]];
const LABELS = [["character","Character"],["object","Object / background"],["text","Text"]];
const PRESETS = {
  framing:["extreme close-up","close-up","medium close-up","medium shot","full body","wide shot","establishing shot"],
  angle:["eye-level view","low-angle view","high-angle view","bird's-eye view","Dutch angle","over-the-shoulder view"],
  focus:["shallow depth of field","deep focus","soft focus","selective focus","motion blur","sharp foreground"],
  lens:["wide-angle distortion","natural perspective","telephoto compression","macro photograph","fisheye lens"]
};
const LETTERING = {
  usage:["speech bubble","thought bubble","narration box","sound effect","sign","title","caption","label"],
  shape:["oval","round","rounded rectangle","rectangle","cloud","jagged burst","radiating lines","dotted whisper","wavy","heart","polygon","no bubble"],
  structure:["single bubble","connected bubbles","double bubble","caption box","no enclosure"],
  weight:["light","regular","bold","heavy"],
  size:["small","medium","large","oversized"],
  border_weight:["thin","medium","thick"],
  direction:["horizontal","vertical","right-to-left","curved"]
};
let clipboard = [];
const TEMPLATE_KEY = "moss-composition.templates.v1";
const el = (tag, cls, text) => {
  const e = document.createElement(tag); if(cls)e.className=cls; if(text!==undefined)e.textContent=text; return e;
};
const svgEl = (tag, attrs={}) => {const e=document.createElementNS("http://www.w3.org/2000/svg",tag);
  for(const [key,value] of Object.entries(attrs))e.setAttribute(key,String(value));return e};
const row = (...children) => {const e=el("div","mc-row"); e.append(...children); return e};
const spacer = () => el("div","mc-grow");
const btn = (text, fn, title=text, kind="") => {const e=el("button",kind,text);e.type="button";e.title=title;e.addEventListener("click",fn);return e};
const field = (label, input, hint='') => {const e=el("label","mc-field");e.append(el("span","",label),input);if(hint)e.append(el("small","",hint));return e};
const options = (values, selected) => {const e=el("select");for(const v of values){const [value,label]=Array.isArray(v)?v:[v,v];const o=el("option","",label);o.value=value;e.append(o)}e.value=selected;return e};
const num = (value,min,max,step=1) => {const e=el("input");e.type="number";e.value=value;e.min=min;e.max=max;e.step=step;return e};
const input = (value,placeholder="",type="text") => {const e=el("input");e.value=value??"";e.type=type;e.placeholder=placeholder;return e};
const area = (value,placeholder="",rows=3) => {const e=el("textarea");e.value=value??"";e.placeholder=placeholder;e.rows=rows;e.spellcheck=false;return e};
const check = (label, value, fn) => {const e=el("label","mc-check"),c=el("input");c.type="checkbox";c.checked=value;c.onchange=()=>fn(c.checked);e.append(c,document.createTextNode(label));return e};
function download(filename,text) {
  const url=URL.createObjectURL(new Blob([text],{type:"application/json"}));const a=el("a");a.href=url;a.download=filename;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function loadTemplates(){try{const x=JSON.parse(localStorage.getItem(TEMPLATE_KEY)||"[]");return Array.isArray(x)?x:[]}catch{return []}}
function saveTemplates(t){localStorage.setItem(TEMPLATE_KEY,JSON.stringify(t))}

export class CompositionEditor {
  constructor({state,onChange,request,viewURL,uploadImage}) {
    this.onChange=onChange; this.request=request;this.viewURL=viewURL;this.uploadImage=uploadImage;
    this.state=readState(state);this.history=new History();this.selected=new Set();this.tab="scene";
    this.draw=false;this.openDetails=new Set();this.catalog={loras:[],embeddings:[],snapref:[],images:[]};this.catalogLoaded=false;
    this.lastSnaprefStats=null;this.refURL="";this.localRef=false;this.previewSerial=0;this.destroyed=false;
    this.root=el("section","moss-composition");this.root.tabIndex=0;
    this.header=el("header","mc-header");this.body=el("div","mc-body");
    this.workspace=el("div","mc-workspace");this.tools=el("div","mc-tools");
    this.board=el("div","mc-board");this.canvas=el("div","mc-canvas");this.canvas.tabIndex=0;
    this.canvas.setAttribute("aria-label","Composition canvas");
    // ComfyUI's capture-phase graph-history listener skips editable surfaces.
    // This canvas owns shortcuts, but it must never accept text insertion.
    this.canvas.contentEditable="true";this.canvas.spellcheck=false;
    this.canvas.addEventListener("beforeinput",e=>e.preventDefault());
    this.canvas.addEventListener("paste",e=>e.preventDefault());
    this.ref=el("img","mc-ref");this.ref.alt="";this.ref.draggable=false;
    this.grid=el("div","mc-grid");this.guides=el("div","mc-guides");this.guides.setAttribute("aria-hidden","true");this.golden=svgEl("svg",{class:"mc-golden-guide","aria-hidden":"true",preserveAspectRatio:"xMidYMid meet"});
    this.goldenGroup=svgEl("g");
    this.goldenSquares=svgEl("g",{class:"mc-golden-squares"});
    this.goldenSquares.append(...GOLDEN_GEOMETRY.squares.map(square=>svgEl("rect",square)));
    this.goldenGroup.append(this.goldenSquares,svgEl("path",{d:GOLDEN_GEOMETRY.path,class:"mc-golden-spiral"}));
    this.golden.append(this.goldenGroup);
    this.boxes=el("div","mc-boxes");this.canvas.append(this.ref,this.grid,this.guides,this.golden,this.boxes);
    this.board.append(this.canvas);this.layers=el("div","mc-layers");
    this.workspace.append(this.tools,this.board,this.layers);
    this.inspector=el("div","mc-inspector");this.tabs=el("div","mc-tabs");this.panel=el("div","mc-panel");
    this.inspector.append(this.tabs,this.panel);this.body.append(this.workspace,this.inspector);
    this.footer=el("footer","mc-footer");this.status=el("div","mc-status");this.root.append(this.header,this.body,this.footer);
    this.footer.append(this.status,btn("Export",()=>download("moss-composition.json",JSON.stringify(this.state,null,2)),"Export editable composition"),
      btn("Import",()=>this.importFile(),"Import editable composition JSON"));
    // Observe the board's allocated content box. It must never be sized
    // by the canvas or by the inspector's intrinsic content height.
    this.observer=new ResizeObserver(()=>this.fitCanvas());this.observer.observe(this.board);
    this.canvas.addEventListener("pointerdown",e=>this.pointerDown(e));
    this.canvas.addEventListener("pointermove",e=>this.pointerMove(e));
    this.canvas.addEventListener("pointerup",e=>this.pointerEnd(e));
    this.canvas.addEventListener("pointercancel",e=>this.pointerEnd(e,true));
    this.canvas.addEventListener("lostpointercapture",e=>{if(this.drag)this.pointerEnd(e,true)});
    this.root.addEventListener("keydown",e=>e.stopPropagation());
    this.keyListener=e=>{if(this.root.isConnected&&e.target instanceof Node&&this.root.contains(e.target))this.keyDown(e)};
    window.addEventListener("keydown",this.keyListener,true);
    for(const type of ["pointerdown","pointerup","mousedown","mouseup","dblclick","click","wheel","contextmenu","keyup","keypress"])
      this.root.addEventListener(type,e=>e.stopPropagation());
    this.render();this.message("Draw a region, or start with the scene prompt.");
    this.refreshCatalog();
  }
  destroy(){this.destroyed=true;window.removeEventListener("keydown",this.keyListener,true);this.observer.disconnect();this.previewSerial++;if(this.localRef&&this.refURL)URL.revokeObjectURL(this.refURL)}
  setState(raw){this.lastSnaprefStats=null;this.state=readState(raw);this.history=new History();this.selected.clear();this.tab="scene";this.render()}
  snapshot(){return JSON.stringify(this.state)}
  persist(){this.onChange(this.snapshot())}
  message(text,error=false){this.status.textContent=text;this.status.title=text;this.status.classList.toggle("error",error)}
  commit(fn, redraw=true){const before=this.snapshot();fn();this.history.remember(before,this.snapshot());this.persist();if(redraw)this.render()}
  undo(redo=false){const restored=this.history[redo?"redo":"undo"](this.snapshot());if(!restored)return;this.state=readState(restored);
    this.selected=new Set([...this.selected].filter(id=>this.state.regions.some(r=>r.id===id)));this.persist();this.render()}
  editText(control, set, after=null){
    let before=null;
    control.addEventListener("focus",()=>{before=this.snapshot()});
    control.addEventListener("input",()=>{if(before===null)before=this.snapshot();set(control.value);this.persist();if(after)after()});
    control.addEventListener("blur",()=>{if(before!==null){this.history.remember(before,this.snapshot());before=null;this.updateHistoryButtons()}});
    return control;
  }
  change(control,fn){control.addEventListener("change",()=>this.commit(()=>fn(control.value)));return control}
  get selectedRegions(){return this.state.regions.filter(r=>this.selected.has(r.id))}
  get region(){return this.selectedRegions.at(-1)}
  select(id,toggle=false){if(toggle){if(this.selected.has(id))this.selected.delete(id);else this.selected.add(id)}
    else this.selected=new Set(id?[id]:[]);
    this.tab=this.selected.size?"region":"scene";this.renderCanvas();this.renderLayers();this.renderTabs();this.renderPanel()}
  add(box,label="character"){if(this.state.regions.length>=128){this.message("Maximum 128 regions.",true);return}
    this.commit(()=>{const r=newRegion(this.state,box,label);this.state.regions.push(r);this.selected=new Set([r.id]);this.tab="region";this.draw=false})}
  duplicate(){const picked=this.selectedRegions;if(!picked.length)return;this.commit(()=>{
    const entries=picked.slice(0,128-this.state.regions.length).map(r=>duplicate(r,this.state));this.state.regions.push(...entries);this.selected=new Set(entries.map(r=>r.id));this.tab="region"
  })}
  remove(){if(!this.selectedRegions.some(r=>!r.locked))return;this.commit(()=>{
    this.state.regions=this.state.regions.filter(r=>!this.selected.has(r.id)||r.locked);
    this.selected=new Set(this.selectedRegions.map(r=>r.id));if(!this.selected.size)this.tab="scene"
  })}
  reorder(delta){const r=this.region;if(!r||this.selected.size!==1||r.locked)return;this.commit(()=>{
    const i=this.state.regions.indexOf(r),j=clamp(i+delta,0,this.state.regions.length-1);
    this.state.regions.splice(i,1);this.state.regions.splice(j,0,r)
  })}
  copy(){clipboard=this.selectedRegions.map(clone);if(clipboard.length)this.message("Copied "+clipboard.length+" region(s).")}
  paste(){if(!clipboard.length)return;this.commit(()=>{const entries=clipboard.slice(0,128-this.state.regions.length).map(r=>duplicate(r,this.state));if(!entries.length)return;
    this.state.regions.push(...entries);this.selected=new Set(entries.map(r=>r.id));this.tab="region"});this.message("Pasted region settings and geometry.")}
  render(){if(this.destroyed)return;this.renderHeader();this.renderTools();this.fitCanvas();this.renderCanvas();this.renderLayers();this.renderTabs();this.renderPanel()}
  renderHeader(){
    const s=this.state,k=s.settings, ratio=RATIOS.includes(k.target_ratio)?k.target_ratio:"custom";
    const ar=options([...RATIOS,["custom","Custom"]],ratio),meg=num(k.target_mp,0,MAX_CANVAS_MP,.1);
    ar.title="Aspect ratio";meg.title="Target megapixels (actual dimensions round to multiples of 16)";
    meg.setAttribute("aria-label","Target megapixels");
    const res=el("div","mc-resolution"),actual=el("span","mc-meta");
    const update=()=>{res.textContent=s.width+" × "+s.height;actual.textContent=(s.width*s.height/1e6).toFixed(3)+" MP actual"};
    const apply=()=>{const r=ar.value==="custom"?k.target_ratio:ar.value,n=Number(meg.value);
      if(!Number.isFinite(n)||n<.000001||n>MAX_CANVAS_MP){meg.value=k.target_mp;return}
      // Keep the input mounted so native spinner arrows and keyboard steps retain focus.
      this.commit(()=>setTargetResolution(s,r,n),false);
      update();this.updateHistoryButtons();this.fitCanvas();this.renderCanvas();
      if(this.tab==="advanced"||this.tab==="region"||this.tab==="preview")this.renderPanel()
    };
    ar.onchange=()=>{if(ar.value==="custom"){this.tab="advanced";this.renderTabs();this.renderPanel()}else apply()};
    meg.onchange=apply;update();
    this.header.replaceChildren(res,actual,spacer(),el("span","mc-meta","Ratio"),ar,el("span","mc-meta","Target MP"),meg);
  }
  updateHistoryButtons(){if(this.undoButton)this.undoButton.disabled=!this.history.undoStack.length;if(this.redoButton)this.redoButton.disabled=!this.history.redoStack.length}
  renderTools(){
    const select=btn("Select",()=>{this.draw=false;this.renderTools();this.renderCanvas()},"Select, drag and resize regions",this.draw?"":"active");
    const draw=btn("+ Draw region",()=>{this.draw=true;this.renderTools();this.renderCanvas();this.canvas.focus()},"Drag on canvas to create a region",this.draw?"active":"");
    const u=btn("Undo",()=>this.undo(),"Undo (Ctrl+Z)"),r=btn("Redo",()=>this.undo(true),"Redo (Ctrl+Shift+Z)");
    this.undoButton=u;this.redoButton=r;this.updateHistoryButtons();
    const snap=check("Snap",this.state.settings.snap,v=>this.commit(()=>this.state.settings.snap=v));
    const ref=btn("Reference",()=>this.chooseReference(),"Load a local reference underlay (session only)");
    this.tools.replaceChildren(select,draw,u,r,spacer(),snap,ref);
  }
  fitCanvas(){
    if (this.destroyed) return;
    const style = getComputedStyle(this.board);
    const px = value => parseFloat(value) || 0;
    const w = this.board.clientWidth - px(style.paddingLeft) - px(style.paddingRight);
    const h = this.board.clientHeight - px(style.paddingTop) - px(style.paddingBottom);
    const [cw,ch] = fitCanvasSize(w,h,this.state.width,this.state.height);
    // Hidden/collapsed widgets can briefly report zero. The observer fits
    // again when they are visible, without changing the graph node's size.
    if (!cw || !ch) return;
    const width = cw+"px", height = ch+"px";
    if (this.canvas.style.width !== width) this.canvas.style.width = width;
    if (this.canvas.style.height !== height) this.canvas.style.height = height;
    this.renderGrid();
  }
  renderGrid(){const s=this.state;this.grid.style.display=s.settings.show_grid?"block":"none";
    this.grid.style.backgroundImage="linear-gradient(to right,#bcc5cf55 1px,transparent 1px),linear-gradient(to bottom,#bcc5cf55 1px,transparent 1px)";
    this.grid.style.backgroundSize=Math.max(4,this.canvas.clientWidth*s.settings.grid/s.width)+"px "+Math.max(4,this.canvas.clientHeight*s.settings.grid/s.height)+"px";
    this.guides.style.display=s.settings.show_guides?"block":"none";
    const lines=[];
    for(const x of guidePositions(s.settings.guide_columns)){const l=el("span","mc-guide vertical");l.style.left=x*100+"%";lines.push(l)}
    for(const y of guidePositions(s.settings.guide_rows)){const l=el("span","mc-guide horizontal");l.style.top=y*100+"%";lines.push(l)}
    this.guides.replaceChildren(...lines);
    this.golden.style.display=s.settings.show_golden?"block":"none";
    if(s.settings.show_golden){
      this.golden.setAttribute("viewBox","0 0 "+s.width+" "+s.height);
      this.goldenGroup.setAttribute("transform",goldenTransform(s.width,s.height,s.settings).transform);
      this.golden.style.opacity=s.settings.golden_opacity;
      this.goldenSquares.style.display=s.settings.golden_rectangles?"":"none";
    }
  }
  renderCanvas(){
    if(this.destroyed)return;this.canvas.classList.toggle("drawing",this.draw);this.ref.style.opacity=this.state.settings.underlay_opacity;
    this.boxes.replaceChildren();const regs=this.state.regions;
    if(!regs.length&&!this.drag?.draft)this.boxes.append(el("div","mc-empty",this.draw?"Drag to place your first region":"Draw a region to define composition"));
    const build=(r,draft=false)=>{const b=el("div","mc-box");b.dataset.id=r.id;b.style.setProperty("--region",r.color);
      const [x0,y0,x1,y1]=r.box;Object.assign(b.style,{left:x0*100+"%",top:y0*100+"%",width:(x1-x0)*100+"%",height:(y1-y0)*100+"%"});
      b.classList.toggle("selected",draft||this.selected.has(r.id));b.classList.toggle("disabled",!r.enabled);b.classList.toggle("locked",r.locked);
      b.append(el("span","mc-boxname",r.name));if(!draft&&this.selected.has(r.id)&&this.selected.size===1&&!r.locked)
        for(const corner of ["nw","ne","sw","se"]){const h=el("span","mc-handle "+corner);h.dataset.corner=corner;b.append(h)}
      if(draft)b.style.pointerEvents="none";return b};
    for(const r of regs)this.boxes.append(build(r));
    if(this.drag?.draft)this.boxes.append(build({id:"draft",name:"New region",color:"#72d0c6",enabled:true,locked:false,box:this.drag.draft},true));
  }
  pointerPoint(e){const rect=this.canvas.getBoundingClientRect();return [clamp((e.clientX-rect.left)/rect.width),clamp((e.clientY-rect.top)/rect.height)]}
  pointerDown(e){
    if(e.button!==0)return;e.preventDefault();this.canvas.focus();
    const exact=this.pointerPoint(e),p=point(exact,this.state,e.altKey),boxEl=e.target.closest(".mc-box"),id=boxEl?.dataset.id;
    const before=this.snapshot();
    if(this.draw){this.drag={type:"draw",id:e.pointerId,start:p,before,draft:null};this.canvas.setPointerCapture(e.pointerId);return}
    if(!id){this.select(null);return}
    const region=this.state.regions.find(r=>r.id===id);if(!region)return;
    if(e.shiftKey){this.select(id,true);return}
    if(!this.selected.has(id))this.select(id);
    if(region.locked)return;
    const corner=e.target.dataset.corner;
    if(corner){this.drag={type:"resize",id:e.pointerId,rid:id,corner,box:[...region.box],before}}
    else {
      const items=this.selectedRegions.filter(r=>!r.locked).map(r=>({id:r.id,box:[...r.box]}));
      this.drag={type:"move",id:e.pointerId,start:exact,items,before,anchor:items.find(x=>x.id===id)?.box||items[0]?.box}
    }
    this.canvas.setPointerCapture(e.pointerId);
  }
  pointerMove(e){
    const d=this.drag;if(!d||d.id!==e.pointerId)return;const raw=this.pointerPoint(e),p=point(raw,this.state,e.altKey);
    if(d.type==="draw")d.draft=boxFromPoints(d.start,p,this.state);
    else if(d.type==="resize"){const r=this.state.regions.find(r=>r.id===d.rid);r.box=resizeBox(d.box,d.corner,p,this.state)}
    else if(d.anchor){
      const dx=raw[0]-d.start[0],dy=raw[1]-d.start[1],anchor=point([d.anchor[0]+dx,d.anchor[1]+dy],this.state,e.altKey);
      const result=moveGroup(d.items.map(x=>x.box),anchor[0]-d.anchor[0],anchor[1]-d.anchor[1]);
      d.items.forEach((item,i)=>this.state.regions.find(r=>r.id===item.id).box=result[i]);
    }
    this.renderCanvas();
  }
  pointerEnd(e,cancel=false){const d=this.drag;if(!d||d.id!==e.pointerId)return;this.drag=null;
    if(this.canvas.hasPointerCapture(e.pointerId))this.canvas.releasePointerCapture(e.pointerId);
    if(cancel){this.state=readState(d.before);this.render();return}
    if(d.type==="draw"){if(d.draft)this.add(d.draft);else this.renderCanvas();return}
    this.history.remember(d.before,this.snapshot());this.persist();this.render();
  }
  renderLayers(){
    const list=el("div","mc-layerlist");
    for(const r of [...this.state.regions].reverse()){
      const layer=el("div","mc-layer"+(this.selected.has(r.id)?" selected":""));layer.tabIndex=0;layer.setAttribute("role","button");
      const dot=el("span","mc-dot");dot.style.background=r.color;
      const name=el("span","mc-layername",r.name);name.title=r.name;
      const enabled=btn(r.enabled?"On":"Off",e=>{e.stopPropagation();this.commit(()=>r.enabled=!r.enabled)},r.enabled?"Disable region":"Enable region");
      const lock=btn(r.locked?"Locked":"Lock",e=>{e.stopPropagation();this.commit(()=>r.locked=!r.locked)},r.locked?"Unlock geometry":"Lock geometry");
      layer.append(dot,name,el("span","mc-meta",r.label),enabled,lock);
      layer.onclick=e=>this.select(r.id,e.shiftKey);layer.onkeydown=e=>{if(e.target===layer&&(e.key==="Enter"||e.key===" ")){e.preventDefault();this.select(r.id,e.shiftKey)}};
      list.append(layer)
    }
    const add=btn("+",()=>this.add(undefined),"Add default-size region"),up=btn("↑",()=>this.reorder(1),"Bring selected region forward"),down=btn("↓",()=>this.reorder(-1),"Send selected region backward"),
      dup=btn("Duplicate",()=>this.duplicate()),del=btn("Delete",()=>this.remove(),"Delete unlocked selected regions");
    up.disabled=down.disabled=this.selected.size!==1||!!this.region?.locked;dup.disabled=!this.selected.size;del.disabled=!this.selectedRegions.some(r=>!r.locked);
    this.layers.replaceChildren(row(el("strong","","Layers"),el("span","mc-meta",String(this.state.regions.length)),spacer(),add,up,down,dup,del),list);
    if(!this.state.regions.length)list.append(el("p","mc-hint","No regions yet. Add or draw a box."));
  }
  renderTabs(){this.tabs.replaceChildren(...[["scene","Scene"],["region","Region"],["advanced","Advanced"],["preview","Preview"]].map(([v,label])=>
    btn(label,()=>{this.tab=v;this.renderTabs();this.renderPanel()},label,this.tab===v?"active":"")))}
  detail(key,label,...children){const e=el("details");e.open=this.openDetails.has(key);e.append(el("summary","",label));const box=el("div","mc-detail");box.append(...children);e.append(box);
    e.ontoggle=()=>{if(e.open)this.openDetails.add(key);else this.openDetails.delete(key)};return e}
  textField(label,value,set,placeholder="",rows=0,after=null){
    return field(label,this.editText(rows?area(value,placeholder,rows):input(value,placeholder),set,after))
  }
  listField(label,value,set,placeholder="Separate with commas"){
    const wrap=el("div","mc-field"), control=this.editText(area(value.join(", "),placeholder,2),v=>{set(parseList(v));swatches()});
    control.setAttribute("aria-label",label);
    const chips=el("div","mc-swatches");function swatches(){chips.replaceChildren();for(const v of parseList(control.value))if(/^#[0-9a-f]{3,8}$/i.test(v)){
      const c=el("div","mc-swatch");c.style.background=v;c.title=v;chips.append(c)}}
    wrap.append(el("span","",label),control,chips);swatches();return wrap;
  }
  renderPanel(){
    const y=this.panel.scrollTop;this.panel.replaceChildren();
    if(this.tab==="scene")this.renderScene();
    else if(this.tab==="region")this.renderRegion();
    else if(this.tab==="advanced")this.renderAdvanced();
    else this.renderPreview();
    this.panel.scrollTop=y;
  }
  renderScene(){
    const s=this.state.summary;
    this.panel.append(el("h3","","Scene"),
      this.textField("Positive prompt",s.caption,v=>s.caption=v,"Describe the whole image, including the environment…",5),
      this.textField("Negative prompt",s.negative,v=>s.negative=v,"What should be avoided throughout the image?",3),
      this.listField("Medium / genre / style (meta)",s.meta,v=>s.meta=v,"digital painting, editorial illustration"),
      field("Canvas",this.change(options([["single","Single image"],["multi_panel","Multi-panel"],["collage","Collage"]],s.canvas),v=>s.canvas=v)),
      this.listField("Global palette",s.palette,v=>s.palette=v,"warm ochre, #173f5f, ivory"),
      this.adapterPanel(s,"loras","Global LoRAs"),
      this.adapterPanel(s,"embeddings","Global embeddings"),
      this.snaprefPanel(s,"Global SnapRef"));
  }
  renderRegion(){
    const rs=this.selectedRegions,r=this.region;
    if(!r){this.panel.append(el("p","mc-hint","Select a region on the canvas or in Layers."),btn("Add character",()=>this.add(undefined,"character"),"Add character","primary"),
      btn("Add object",()=>this.add(undefined,"object")),btn("Add text",()=>this.add(undefined,"text")));return}
    if(rs.length>1){this.panel.append(el("h3","",rs.length+" regions selected"),el("p","mc-hint","Drag selected regions together, or align their unlocked geometry."));
      const a=el("div","mc-columns");for(const [key,label] of [["left","Align left"],["right","Align right"],["top","Align top"],["bottom","Align bottom"],["center","Center horizontally"],["middle","Center vertically"],["distribute-x","Distribute horizontally"],["distribute-y","Distribute vertically"]])
        a.append(btn(label,()=>this.commit(()=>alignRegions(rs,key))));
      this.panel.append(a,btn("Copy selected",()=>this.copy()),btn("Duplicate selected",()=>this.duplicate()),btn("Delete selected",()=>this.remove()));return}
    const name=this.textField("Name",r.name,v=>r.name=v,"Region name",0,()=>{this.renderCanvas();this.renderLayers()});
    const color=input(r.color,"","color");color.title="Display color";this.change(color,v=>r.color=v);
    this.panel.append(row(el("h3","","Region"),spacer(),color),name,
      field("Type",this.change(options(LABELS,r.label),v=>r.label=v)),
      this.textField("Positive prompt",r.caption,v=>r.caption=v,"Describe the visible content in this box…",4),
      this.textField("Negative prompt",r.negative,v=>r.negative=v,"Avoid these features in this region (CFG > 1)",3));
    if(r.label==="text"){
      this.panel.append(this.textField("Exact visible text",r.text,v=>r.text=v,"Line breaks, spaces and punctuation are preserved.",3));
      const controls=[];
      for(const k of Object.keys(r.lettering)){
        const v=r.lettering[k],label=(k[0].toUpperCase()+k.slice(1)).replaceAll("_"," ");
        controls.push(LETTERING[k]?this.presetField(label,v,LETTERING[k],x=>r.lettering[k]=x):this.textField(label,v,x=>r.lettering[k]=x,"Optional description"))
      }
      this.panel.append(this.detail("lettering","Lettering & speech bubbles",...controls));
    } else {
      this.panel.append(this.detail("presets","Composition presets",...Object.entries(PRESETS).map(([k,values])=>
        this.presetField(k==="focus"?"Depth of field / focus":k[0].toUpperCase()+k.slice(1),r.presets[k],values,v=>r.presets[k]=v))));
    }
    this.panel.append(this.listField("Regional tags",r.tags,v=>r.tags=v,"brown hoodie, seated, expressive"),
      this.listField("Regional palette",r.palette,v=>r.palette=v,"white, rust, #876c51"));
    this.panel.append(this.adapterPanel(r,"loras","LoRAs"),this.adapterPanel(r,"embeddings","Embeddings"),this.snaprefPanel(r,"SnapRef"));
    const coords=el("div","mc-coords");r.box.forEach((v,i)=>{const dim=i%2?this.state.height:this.state.width,n=num(Math.round(v*dim),0,dim,1);n.disabled=r.locked;
      this.change(n,value=>{const val=Number(value);if(!Number.isFinite(val))return;const bound=i<2?clamp(val/dim,0,r.box[i+2]-Math.min(1/dim,r.box[i+2]-r.box[i])):clamp(val/dim,r.box[i-2]+Math.min(1/dim,r.box[i]-r.box[i-2]),1);r.box[i]=bound});
      coords.append(field(["X₁","Y₁","X₂","Y₂"][i],n))});
    this.panel.append(this.detail("geometry","Geometry & templates",coords,row(check("Enabled",r.enabled,v=>this.commit(()=>r.enabled=v)),
      check("Lock geometry",r.locked,v=>this.commit(()=>r.locked=v))),btn("Save region template",()=>this.saveTemplate(r)),this.templatePicker()));
  }
  presetField(label,value,values,set){
    const control=this.editText(input(value,"Optional preset or custom description"),set);
    const data=el("datalist");data.id="mc-preset-"+uid();control.setAttribute("list",data.id);
    for(const preset of values){const option=el("option");option.value=preset;data.append(option)}
    const wrap=field(label,control);wrap.append(data);return wrap;
  }
  async refreshCatalog(){
    try{const value=await this.request("/catalog");if(this.destroyed)return;this.catalog=value;this.catalogLoaded=true;
      if(["scene","region"].includes(this.tab)&&!this.root.contains(document.activeElement))this.renderPanel()}
    catch(e){if(!this.destroyed)this.message("Model catalog unavailable: "+e.message,true)}
  }
  adapterPanel(region,kind,label){
    const entries=region[kind],list=el("div","mc-detail");
    for(const a of entries){
      const card=el("div","mc-adapter");
      const files=this.catalog[kind]||[];
      const file=input(a.file,"Select or type model filename");const id="mc-"+uid();file.setAttribute("list",id);
      const data=el("datalist");data.id=id;for(const name of files){const opt=el("option");opt.value=name;data.append(opt)}
      this.editText(file,v=>a.file=v.trim());
      const strength=num(a.strength,kind==="loras"?-4:0,4,.05);
      this.change(strength,v=>{if(Number.isFinite(Number(v)))a.strength=clamp(Number(v),kind==="loras"?-4:0,4)});
      const del=btn("Remove",()=>this.commit(()=>entries.splice(entries.indexOf(a),1)));
      card.append(row(check("Enabled",a.enabled,v=>this.commit(()=>a.enabled=v)),spacer(),el("span","mc-meta","Strength"),strength,del),field("Model file",file),data);
      if(kind==="embeddings"){
        const concepts=this.editText(input(a.concepts,"@concept, @other:0.8"),v=>a.concepts=v);
        const query=input("","Search vocabulary…"),results=el("div","mc-search-results");let serial=0,timer;
        const find=async(offset=0)=>{const n=++serial;if(!a.file){results.textContent="Select an embedding file first.";return}
          try{const result=await this.request("/concepts?"+new URLSearchParams({file:a.file,q:query.value,offset:String(offset)}));
            if(n!==serial||!results.isConnected)return;if(!offset)results.replaceChildren();
            if(result.standalone){results.textContent="Standalone concept · leave concept names empty.";return}
            for(const item of result.concepts){results.append(btn(item,()=>{this.commit(()=>{a.concepts=[a.concepts.trim(),item].filter(Boolean).join(", ")},false);concepts.value=a.concepts}))}
            if(result.next_offset!==null){const more=btn("More…",()=>{more.remove();find(result.next_offset)});results.append(more)}
            if(!result.matched)results.textContent="No matching concepts.";
          }catch(e){if(n===serial)results.textContent=e.message}
        };
        query.oninput=()=>{clearTimeout(timer);timer=setTimeout(()=>find(),250)};
        card.append(field("Concepts / weighted names",concepts),row(query,btn("Search",()=>find())),results);
      }
      list.append(card)
    }
    const add=btn("+ Add "+(kind==="loras"?"LoRA":"embedding"),()=>{this.openDetails.add(this.tab+":"+kind);this.commit(()=>{if(entries.length<32)entries.push({file:"",strength:1,enabled:true,...(kind==="embeddings"?{concepts:""}:{})})});if(!this.catalogLoaded)this.refreshCatalog()});
    add.disabled=entries.length>=32;
    const reload=btn("Refresh files",async()=>{await this.refreshCatalog();if(!this.destroyed)this.renderPanel()});
    list.append(row(add,reload));
    return this.detail(this.tab+":"+kind,label+" ("+activeAdapters(region,kind).length+" active)",list);
  }
  snaprefPanel(scope,label){
    const s=scope.snapref,key=this.tab+":snapref", list=el("div","mc-detail");
    const numberField=(label,key,max=2,hint="")=>field(label,this.change(num(s[key],0,max,.05),v=>{if(Number.isFinite(Number(v)))s[key]=clamp(Number(v),0,max)}),hint);
    const catalogField=(label,value,files,set,placeholder)=>{
      const control=input(value,placeholder),data=el("datalist");data.id="mc-file-"+uid();control.setAttribute("list",data.id);
      for(const file of files||[]){const o=el("option");o.value=file;data.append(o)}
      const wrap=field(label,this.change(control,v=>set(v.trim())));wrap.append(data);return wrap;
    };
    list.append(row(check("Enabled",s.enabled,v=>this.commit(()=>s.enabled=v)),spacer(),
      btn("Refresh files",async()=>{await this.refreshCatalog();if(!this.destroyed)this.renderPanel()})));
    if(s.enabled){
      list.append(el("p","mc-hint","Connect the MOSS / FLUX.2 VAE input. References are saved in ComfyUI input files."),
        catalogField("SnapRef adapter",s.adapter,this.catalog.snapref,v=>s.adapter=v,"Select adapter .safetensors"),
        field("Mode",this.change(options(["Auto","Character","Style","Character & Style","Mix"],s.mode),v=>s.mode=v)),
        row(numberField("Strength","strength"),numberField("Fidelity","fidelity",1)),
        field("Character background",this.change(options([["auto","Auto"],["keep","Keep"],["remove","Remove"]],s.background),v=>s.background=v)),
        check("Multi-character adapter (if available)",s.multi_character,v=>this.commit(()=>s.multi_character=v)));
      if(["Mix","Character & Style"].includes(s.mode))list.append(row(numberField("Character strength","character_strength"),numberField("Style strength","style_strength")));
      for(const [i,ref] of s.images.entries()){
        const card=el("div","mc-adapter");
        const picker=el("input");picker.type="file";picker.accept="image/png,image/jpeg,image/webp,image/bmp,image/avif";picker.hidden=true;
        const upload=btn("Upload image",()=>picker.click());
        upload.disabled=!this.uploadImage;
        picker.onchange=async()=>{
          const file=picker.files?.[0];if(!file)return;
          upload.disabled=true;this.message("Uploading SnapRef image…");
          try{
            const r=await this.uploadImage(file);
            if(this.destroyed)return;
            if((this.state.summary===scope||this.state.regions.includes(scope))&&s.images.includes(ref)){
              this.commit(()=>{ref.file=[r.subfolder,r.name].filter(Boolean).join("/")});
              this.message("SnapRef image uploaded.");this.refreshCatalog();
            }
          }catch(e){if(!this.destroyed)this.message("SnapRef upload failed: "+e.message,true)}
          finally{upload.disabled=false;picker.value=""}
        };
        card.append(row(el("strong","","Reference "+(i+1)),spacer(),upload,btn("Remove",()=>this.commit(()=>s.images.splice(s.images.indexOf(ref),1))),picker),
          catalogField("Input image",ref.file,this.catalog.images,v=>ref.file=v,"Select an input image or upload"));
        if(ref.file&&this.viewURL){
          const bits=ref.file.split("/"),filename=bits.pop(),thumb=el("img","mc-snap-thumb");
          thumb.alt="Reference "+(i+1);thumb.draggable=false;thumb.loading="lazy";
          thumb.src=this.viewURL({filename,subfolder:bits.join("/"),type:"input"});card.append(thumb);
        }
        card.append(field("Weight",this.change(num(ref.weight,0,2,.05),v=>{if(Number.isFinite(Number(v)))ref.weight=clamp(Number(v),0,2)})));
        if(s.mode==="Mix")card.append(field("Role",this.change(options([["char","Character"],["style","Style"],["cs","Character & Style"]],ref.role),v=>ref.role=v)));
        list.append(card);
      }
      const add=btn("+ Add reference",()=>this.commit(()=>s.images.push({file:"",weight:1,role:s.images.length?"style":"char"})));
      add.disabled=s.images.length>=8;list.append(add);
    }
    const count=s.enabled?s.images.filter(i=>i.file&&i.weight>0).length:0;
    return this.detail(key,label+" ("+count+" active)",list);
  }
  compositionGuides(k){
    // Keep the independent grid and spiral controls together; no settings
    // modify geometry, snapping, or the compiled prompt.
    const numeric=(label,key,min,max,step,mult=1)=>{
      const control=num(Number((k[key]*mult).toFixed(4)),min,max,step);
      control.addEventListener("change",()=>{
        const v=Number(control.value);
        if(control.value.trim()!==""&&Number.isFinite(v)){
          this.commit(()=>k[key]=clamp(v,min,max)/mult,false);
          this.renderGrid();this.updateHistoryButtons();
        }
        // Keep spinner focus while adjusting the overlay.
        control.value=Number((k[key]*mult).toFixed(4));
      });
      return field(label,control);
    };
    const controls=[
      check("Show composition grid",k.show_guides,v=>this.commit(()=>k.show_guides=v)),
      row(field("Columns",this.change(num(k.guide_columns,1,16,1),v=>k.guide_columns=clamp(Math.round(Number(v)||1),1,16))),
          field("Rows",this.change(num(k.guide_rows,1,16,1),v=>k.guide_rows=clamp(Math.round(Number(v)||1),1,16)))),
      el("p","mc-hint","Independent of pixel snapping. 3 × 3 is the rule of thirds."),
      check("Show golden ratio spiral",k.show_golden,v=>this.commit(()=>k.show_golden=v))
    ];
    if(k.show_golden)controls.push(
      row(numeric("Rotation (°)","golden_angle",0,360,15),numeric("Scale (%)","golden_scale",25,200,5,100)),
      row(check("Flip horizontal",k.golden_flip_x,v=>this.commit(()=>k.golden_flip_x=v)),
          check("Flip vertical",k.golden_flip_y,v=>this.commit(()=>k.golden_flip_y=v))),
      row(numeric("Center X (%)","golden_x",0,100,5,100),numeric("Center Y (%)","golden_y",0,100,5,100)),
      numeric("Opacity (%)","golden_opacity",10,100,5,100),
      check("Show construction squares",k.golden_rectangles,v=>this.commit(()=>k.golden_rectangles=v)),
      btn("Reset golden guide",()=>this.commit(()=>Object.assign(k,defaultGoldenGuide(),{show_golden:true})))
    );
    return this.detail("guides","Composition guides",...controls);
  }
  renderAdvanced(){
    const s=this.state,k=s.settings,w=num(s.width,16,16384,16),h=num(s.height,16,16384,16);
    const size=()=>{if(!Number.isFinite(Number(w.value))||!Number.isFinite(Number(h.value)))return;this.commit(()=>{setExactDimensions(s,w.value,h.value)})};w.onchange=h.onchange=size;
    const cols=el("div","mc-columns");cols.append(field("Width",w),field("Height",h));
    this.panel.append(el("h3","","Advanced"),cols,
      field("Prompt format",this.change(options(MODES,k.output_mode),v=>k.output_mode=v)),
      check("Automatic positional descriptions",k.auto_position,v=>this.commit(()=>k.auto_position=v)),
      field("Regional adapter edge feather",this.change(num(k.feather,0,.5,.01),v=>k.feather=clamp(Number(v),0,.5)),"Fraction of canvas per edge, limited to half the region size."),
      field("Snap grid (pixels)",this.change(num(k.grid,1,256,1),v=>k.grid=clamp(Number(v),1,256))),
      row(check("Snap to grid",k.snap,v=>this.commit(()=>k.snap=v)),check("Show pixel grid",k.show_grid,v=>this.commit(()=>k.show_grid=v))),
      this.compositionGuides(k),
      this.detail("snapref_limits","SnapRef settings",
        ...(this.lastSnaprefStats?[el("p","mc-hint","Last encoding: "+this.lastSnaprefStats.tokens.toLocaleString()+" retained tokens across "+this.lastSnaprefStats.streams+" streams"+(this.lastSnaprefStats.budget?" / "+this.lastSnaprefStats.budget.toLocaleString()+" budget":""))]:[]),
        field("Max pixels per reference",this.change(num(k.snapref_max_pixels,0,268435456,65536),v=>{if(v.trim()!==""&&Number.isFinite(Number(v)))k.snapref_max_pixels=clamp(Math.round(Number(v)),0,268435456)}),
          "524,288 = upstream default (about 0.52 MP). 0 = original resolution, rounded to multiples of 16."),
        btn("Reset reference cap",()=>this.commit(()=>k.snapref_max_pixels=DEFAULT_REFERENCE_PIXELS)),
        field("Total reference token budget",this.change(num(k.snapref_token_budget,0,1048576,1024),v=>{if(v.trim()!==""&&Number.isFinite(Number(v)))k.snapref_token_budget=clamp(Math.round(Number(v)),0,1048576)}),
          "0 = unlimited (upstream default). Separate character/style banks both count. Large banks can exhaust VRAM."),
        check("Auto-fit references to token budget",k.snapref_auto_fit,v=>this.commit(()=>k.snapref_auto_fit=v)),
        el("p","mc-hint","When enabled with a nonzero budget, references may be resized further before encoding. Foreground removal can reduce the retained token count.")),
      field("Reference opacity",this.change(num(k.underlay_opacity,0,1,.05),v=>k.underlay_opacity=clamp(Number(v),0,1))),
      row(btn("Load reference",()=>this.chooseReference()),btn("Clear reference",()=>this.setReference(""))),
      this.detail("templates","Region templates",this.templatePicker(),btn("Export templates",()=>download("moss-region-templates.json",JSON.stringify(loadTemplates(),null,2))),btn("Import templates",()=>this.importTemplates())),
      el("p","mc-hint","Regional negatives require CFG above 1. In overlaps, the higher negative layer wins. LoRA and embedding overlaps use greatest adapter strength, then layer order. Regional SnapRef uses topmost active reference layer; global SnapRef stacks."));
  }
  async renderPreview(){
    const seq=++this.previewSerial, panel=this.panel, snapshot=this.snapshot();
    const refresh=btn("Refresh",()=>this.renderPanel()),title=row(el("h3","","Final prompt"),spacer(),refresh),body=el("div","mc-detail", "Compiling…");
    panel.append(title,body);
    try{
      const result=await this.request("/compile",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({composition:snapshot})});
      if(seq!==this.previewSerial||this.tab!=="preview"||!body.isConnected)return;
      body.replaceChildren(el("span","mc-meta","Output: "+result.mode),row(btn("Copy positive",()=>this.copyText(result.prompt)),btn("Copy native JSON",()=>this.copyText(result.native_json))));
      const pre=el("pre","mc-code",result.prompt||"(empty prompt)");body.append(pre);
      if(result.warnings.length)for(const warning of result.warnings)body.append(el("p","mc-warning",warning));
      body.append(el("h3","","Negative conditioning"),el("span","mc-meta","Global negative (outside regional masks)"),el("pre","mc-code",result.negative.global||"(empty)"));
      for(const region of result.negative.regions){body.append(el("span","mc-meta",region.name),el("pre","mc-code",region.prompt))}
      if(result.negative.regions.length)body.append(el("p","mc-hint","Negative regions are encoded separately with full-canvas masks. Higher regions win overlap; fully covered masks are skipped."));
      body.append(btn("Copy negative plan",()=>this.copyText(JSON.stringify(result.negative,null,2))));
    }catch(e){if(body.isConnected){body.replaceChildren(el("p","mc-warning",e.message));this.message(e.message,true)}}
  }
  async copyText(text){try{await navigator.clipboard.writeText(text);this.message("Copied.")}catch{this.message("Clipboard unavailable. Select and copy the preview text.",true)}}
  saveTemplate(r){try{const entries=loadTemplates();const copy=clone(r);copy.locked=false;entries.push({id:uid(),name:r.name,region:copy});saveTemplates(entries);this.message("Saved template: "+r.name);this.renderPanel()}catch(e){this.message(e.message,true)}}
  templatePicker(){
    const templates=loadTemplates();const select=options([["","Choose template…"],...templates.map(t=>[t.id,t.name])],"");
    const apply=btn("Add",()=>{const t=templates.find(x=>x.id===select.value);if(!t)return;
      if(this.state.regions.length>=128){this.message("Maximum 128 regions.",true);return}
      this.commit(()=>{const r=readState({...defaultState(),regions:[{...clone(t.region),id:uid(),locked:false}]}).regions[0];this.state.regions.push(r);this.selected=new Set([r.id]);this.tab="region"})});
    const remove=btn("Remove",()=>{if(!select.value)return;try{saveTemplates(templates.filter(t=>t.id!==select.value));this.renderPanel()}catch(e){this.message(e.message,true)}});
    return row(select,apply,remove)
  }
  selectFile(accept,fn){const f=el("input");f.type="file";f.accept=accept;f.onchange=()=>{const file=f.files?.[0];if(file)fn(file)};f.click()}
  async validate(value){const result=await this.request("/compile",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({composition:JSON.stringify(value)})});return readState(result.state||value)}
  importFile(){this.selectFile(".json,application/json",async file=>{try{
      if(file.size>2*1024*1024)throw Error("Composition files must be at most 2 MiB.");
      const replacement=await this.validate(JSON.parse(await file.text()));
      if(!confirm("Replace this composition? You can undo the import."))return;
      this.commit(()=>{this.state=replacement;this.selected.clear();this.tab="scene"});this.message("Imported composition.")
    }catch(e){this.message("Import failed: "+e.message,true)}})}
  importTemplates(){this.selectFile(".json,application/json",async file=>{try{
    if(file.size>2*1024*1024)throw Error("Template file too large.");const incoming=JSON.parse(await file.text());
    if(!Array.isArray(incoming)||incoming.length>128)throw Error("Invalid template list.");
    const state=defaultState();state.regions=incoming.map(t=>({...t.region,id:uid()}));const validated=await this.validate(state);
    const entries=loadTemplates();validated.regions.forEach(r=>entries.push({id:uid(),name:r.name,region:r}));saveTemplates(entries);this.renderPanel();this.message("Imported "+incoming.length+" templates.")
  }catch(e){this.message("Template import failed: "+e.message,true)}})}
  chooseReference(){this.selectFile("image/*",file=>{this.setReference(URL.createObjectURL(file),true);this.message("Session-only reference loaded. Use IMAGE input for workflow-linked references.")})}
  setReference(url,local=false){if(this.localRef&&this.refURL&&this.refURL!==url)URL.revokeObjectURL(this.refURL);
    this.refURL=url;this.localRef=local;this.ref.style.display=url?"block":"none";if(url)this.ref.src=url;else this.ref.removeAttribute("src");
    this.ref.onerror=()=>{if(url===this.refURL)this.message("Reference could not be loaded.",true)}}
  executed(message){const refs=message?.moss_composition_reference;if(!this.localRef)this.setReference(refs?.[0]?this.viewURL(refs[0]):"");
    this.lastSnaprefStats=message?.moss_composition_snapref_stats?.[0]||null;
    if(this.tab==="advanced"&&!this.root.contains(document.activeElement))this.renderPanel();
    const stats=this.lastSnaprefStats;
    if(message?.moss_composition_warnings?.length)this.message(message.moss_composition_warnings.join(" · "));
    else this.message(stats?"Composition encoded · SnapRef "+stats.tokens.toLocaleString()+" tokens":"Composition encoded.")}
  keyDown(e){
    const typing=e.target.matches?.("input,textarea,select")||(e.target.isContentEditable&&!this.canvas.contains(e.target));
    // Keep editor keyboard events away from graph shortcuts, including text editing.
    if(typing)return;
    const mod=e.ctrlKey||e.metaKey, key=e.key.toLowerCase();
    let handled=true;
    if(mod&&key==="z")this.undo(e.shiftKey);else if(mod&&key==="y")this.undo(true);
    else if(mod&&key==="c")this.copy();else if(mod&&key==="v")this.paste();
    else if(mod&&key==="d")this.duplicate();else if(key==="delete"||key==="backspace")this.remove();
    else if(key==="escape"){if(this.drag){const id=this.drag.id;this.pointerEnd({pointerId:id},true)}else{this.draw=false;this.select(null);this.renderTools()}}
    else if(["arrowleft","arrowright","arrowup","arrowdown"].includes(key)&&this.selected.size){
      const rs=this.selectedRegions.filter(r=>!r.locked),n=e.shiftKey?16:1;
      const dx=(key==="arrowleft"?-n:key==="arrowright"?n:0)/this.state.width,dy=(key==="arrowup"?-n:key==="arrowdown"?n:0)/this.state.height;
      this.commit(()=>moveGroup(rs.map(r=>r.box),dx,dy).forEach((box,i)=>rs[i].box=box))
    }else handled=false;
    if(handled){e.preventDefault();e.stopImmediatePropagation()}
  }
}
