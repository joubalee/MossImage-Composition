import {defaultGoldenGuide} from "./guides.mjs";
export const colors = ["#5dc5bd", "#f39b75", "#8babf5", "#d2a5f0", "#e7ce67", "#8ed39a", "#e688b1", "#a8b5cd"];
export const clone = value => JSON.parse(JSON.stringify(value));
export const clamp = (n, low = 0, high = 1) => Math.max(low, Math.min(high, n));
export const uid = () => globalThis.crypto?.randomUUID?.() ?? ("r-" + Date.now().toString(36) + "-" + Math.random().toString(36).slice(2));
export const defaultSnapref = () => ({enabled:false,adapter:"",mode:"Auto",strength:1,fidelity:1,
  background:"auto",character_strength:1,style_strength:1,multi_character:false,images:[]});
const readSnapref = v => ({...defaultSnapref(),...v,images:(v?.images||[]).map((i,n)=>({file:"",weight:1,role:n?"style":"char",...i}))});
export const RATIOS = ["1:1","3:2","2:3","4:3","3:4","5:4","4:5","16:9","9:16","21:9","9:21"];
export const MAX_CANVAS_MP = 268.435456;
export const DEFAULT_REFERENCE_PIXELS = 524288;
export function ratioFor(w,h){return RATIOS.find(r=>{const[a,b]=r.split(":").map(Number);return Math.abs(w/h-a/b)<.018})||w+":"+h}
export function actualMP(w,h){return w*h/1e6}
const targetForDimensions=(w,h)=>Math.min(MAX_CANVAS_MP,Number(actualMP(w,h).toFixed(actualMP(w,h)<.01?4:2)));
export const defaultState = () => ({
  version: 1, width: 1024, height: 1024,
  summary: {caption: "", negative: "", meta: [], canvas: "single", palette: [], loras: [], embeddings: [], snapref: defaultSnapref()},
  regions: [], settings: {output_mode: "auto", auto_position: false, snap: true, grid: 16, feather: .05, underlay_opacity: .65, show_grid: false, show_guides:true, guide_columns:3, guide_rows:3, ...defaultGoldenGuide(), target_mp:1.05, target_ratio:"1:1", snapref_max_pixels:DEFAULT_REFERENCE_PIXELS, snapref_token_budget:0, snapref_auto_fit:false}
});
export function newRegion(state, box = [.2, .2, .8, .8], label = "character") {
  const n = state.regions.length;
  let i = n + 1;
  const title = label[0].toUpperCase() + label.slice(1);
  while (state.regions.some(r => r.name === title + " " + i)) i++;
  return {id: uid(), name: title + " " + i, label, box: [...box], color: colors[n % colors.length],
    enabled: true, locked: false, caption: "", negative: "", text: "", tags: [], palette: [],
    presets: {framing: "", angle: "", focus: "", lens: ""},
    lettering: {usage: "", shape: "", structure: "", font: "", weight: "", size: "", color: "", outline: "", shadow: "", direction: "", bubble_fill: "", bubble_border: "", border_weight: "", tail: "", surface: ""},
    loras: [], embeddings: [], snapref: defaultSnapref()};
}
export function readState(raw) {
  const v = typeof raw === "string" ? JSON.parse(raw) : clone(raw);
  if (!v || v.version !== 1 || !Array.isArray(v.regions) || !Number.isInteger(v.width) || !Number.isInteger(v.height) ||
      v.width < 16 || v.height < 16 || v.width > 16384 || v.height > 16384 || v.width % 16 || v.height % 16)
    throw Error("Invalid composition state or unsupported version.");
  const base = defaultState(), ids = new Set();
  const regions = v.regions.map(r => {
    if (!r?.id || ids.has(r.id) || !Array.isArray(r.box) || r.box.length !== 4 ||
        r.box.some(n => !Number.isFinite(n) || n < 0 || n > 1) || r.box[0] >= r.box[2] || r.box[1] >= r.box[3])
      throw Error("Invalid region ID or geometry.");
    ids.add(r.id);
    const d = newRegion(base, r.box, r.label || "object");
    return {...d, ...r, presets: {...d.presets, ...r.presets}, lettering: {...d.lettering, ...r.lettering}, snapref: readSnapref(r.snapref)};
  });
  return {...base, ...v, summary: {...base.summary, ...v.summary, snapref: readSnapref(v.summary?.snapref)}, settings: {...base.settings, target_mp:targetForDimensions(v.width,v.height), target_ratio:ratioFor(v.width,v.height), ...v.settings}, regions};
}
export function parseList(value) {
  return value.split(/[,\n]+/).map(s => s.trim()).filter(Boolean);
}
export function resolution(ratio, megapixels) {
  const [a,b] = ratio.split(":").map(Number);
  if (![a,b,megapixels].every(n => Number.isFinite(n) && n > 0)) throw Error("Invalid ratio or megapixels.");
  const area = megapixels * 1e6;
  return [clamp(Math.round(Math.sqrt(area*a/b)/16)*16,16,16384), clamp(Math.round(Math.sqrt(area*b/a)/16)*16,16,16384)];
}
export function setTargetResolution(state, ratio, megapixels) {
  const value=Number(megapixels);
  if(!Number.isFinite(value)||value<.000001||value>MAX_CANVAS_MP)throw Error("Invalid target megapixels.");
  [state.width,state.height]=resolution(ratio,value);
  state.settings.target_mp=value;state.settings.target_ratio=ratio;
}
export function setExactDimensions(state,w,h){
  [state.width,state.height]=dimensions(w,h);
  state.settings.target_mp=targetForDimensions(state.width,state.height);
  state.settings.target_ratio=ratioFor(state.width,state.height);
}
export function guidePositions(divisions){
  return Array.from({length:Math.max(0,divisions-1)},(_,i)=>(i+1)/divisions);
}
export function dimensions(w,h) {
  return [w,h].map(v => clamp(Math.round(Number(v)/16)*16,16,16384));
}
export function gridCoord(n, dimension, grid, snap) {
  if (!snap || n === 0 || n === 1) return clamp(n);
  return clamp(Math.round(n * dimension / grid) * grid / dimension);
}
export function point(p, state, invertSnap = false) {
  const snap = !!state.settings.snap !== invertSnap;
  return [gridCoord(p[0],state.width,state.settings.grid,snap),gridCoord(p[1],state.height,state.settings.grid,snap)];
}
export function boxFromPoints(a,b,state) {
  const [x0,x1] = [a[0],b[0]].sort((x,y)=>x-y), [y0,y1] = [a[1],b[1]].sort((x,y)=>x-y);
  if ((x1-x0)*state.width < 2 || (y1-y0)*state.height < 2) return null;
  return [x0,y0,x1,y1];
}
export function moveBox(box, dx, dy) {
  dx = clamp(dx, -box[0], 1-box[2]); dy = clamp(dy, -box[1], 1-box[3]);
  return [box[0]+dx,box[1]+dy,box[2]+dx,box[3]+dy].map(n=>clamp(n));
}
export function moveGroup(boxes,dx,dy) {
  if (!boxes.length) return [];
  dx = clamp(dx,-Math.min(...boxes.map(b=>b[0])),1-Math.max(...boxes.map(b=>b[2])));
  dy = clamp(dy,-Math.min(...boxes.map(b=>b[1])),1-Math.max(...boxes.map(b=>b[3])));
  return boxes.map(b=>moveBox(b,dx,dy));
}
export function resizeBox(box, corner, p, state) {
  const result = [...box], minX = Math.min(2/state.width,box[2]-box[0]), minY = Math.min(2/state.height,box[3]-box[1]);
  if (corner.includes("w")) result[0]=clamp(p[0],0,box[2]-minX);
  if (corner.includes("e")) result[2]=clamp(p[0],box[0]+minX,1);
  if (corner.includes("n")) result[1]=clamp(p[1],0,box[3]-minY);
  if (corner.includes("s")) result[3]=clamp(p[1],box[1]+minY,1);
  return result;
}
export function alignRegions(regions, how) {
  const rs = regions.filter(r=>!r.locked);
  if (rs.length < 2) return;
  const axis = ["left","right","center","distribute-x"].includes(how) ? 0 : 1;
  const start = Math.min(...rs.map(r=>r.box[axis])), end = Math.max(...rs.map(r=>r.box[axis+2]));
  if (how.startsWith("distribute")) {
    const sorted = [...rs].sort((a,b)=>a.box[axis]-b.box[axis]);
    const sizes = sorted.map(r=>r.box[axis+2]-r.box[axis]);
    const gap = (end-start-sizes.reduce((a,b)=>a+b,0))/(rs.length-1);
    let p=start;
    sorted.forEach((r,i)=>{const size=sizes[i]; const n=clamp(p,0,1-size); r.box[axis]=n; r.box[axis+2]=n+size; p+=size+gap});
  } else {
    for (const r of rs) {
      const size=r.box[axis+2]-r.box[axis];
      const n = ["left","top"].includes(how) ? start : ["right","bottom"].includes(how) ? end-size : (start+end-size)/2;
      r.box[axis]=n; r.box[axis+2]=n+size;
    }
  }
}
export class History {
  undoStack=[]; redoStack=[];
  remember(before, after) {
    if (before===after) return;
    this.undoStack.push(before);
    if (this.undoStack.length>100) this.undoStack.shift();
    this.redoStack=[];
  }
  undo(current) {
    if (!this.undoStack.length) return null;
    this.redoStack.push(current); return this.undoStack.pop();
  }
  redo(current) {
    if (!this.redoStack.length) return null;
    this.undoStack.push(current); return this.redoStack.pop();
  }
}
export function duplicate(region, state, offset=true) {
  const r=clone(region); r.id=uid(); r.name += " copy"; r.locked=false;
  if(offset) r.box=moveBox(r.box,.025,.025);
  return r;
}
export const activeAdapters = (r,kind) => r[kind].filter(a=>a.enabled && a.file && a.strength!==0);
