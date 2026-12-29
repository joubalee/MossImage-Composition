import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { CompositionEditor } from "./editor.mjs";
import { defaultState } from "./state.mjs";
import { configureEditorWidget, EDITOR_MIN_HEIGHT, DEFAULT_NODE_SIZE } from "./layout.mjs";

const style = document.createElement("link");
style.rel = "stylesheet";
style.href = new URL("./style.css", import.meta.url).href;
document.head.append(style);

async function request(path, opts) {
  const response = await api.fetchApi("/moss_composition" + path, opts);
  const json = await response.json();
  if (!response.ok || json.error) throw Error(json.error || "Server request failed");
  return json;
}

async function uploadImage(file) {
  const body=new FormData();
  body.append("image",file);body.append("type","input");body.append("subfolder","moss_composition");
  const response=await api.fetchApi("/upload/image",{method:"POST",body});
  if(!response.ok)throw Error("Image upload failed ("+response.status+")");
  return response.json();
}

function mount(node, initializeSize = true) {
  if(node._mossComposition)return;
  const widget=node.widgets?.find(w=>w.name==="composition");
  if(!widget)return;
  const saved=widget.value;
  let editor;
  try {
    editor=new CompositionEditor({state:saved||defaultState(),
      onChange:value=>{widget.value=value;node.setDirtyCanvas?.(true,true);node.graph?.setDirtyCanvas?.(true,true)},
      request,uploadImage,viewURL:ref=>api.apiURL("/view?"+new URLSearchParams(ref))});
  } catch(error) {
    // Leave the raw saved widget visible if the state cannot be loaded; never
    // silently overwrite a damaged workflow.
    console.error("MOSS Composition: invalid saved state",error);return;
  }
  widget.serialize=true;
  widget.options={...widget.options,serialize:true,hidden:true};
  widget.hidden=true;widget.type="hidden";widget.computeSize=()=>[0,-4];
  if(widget.element)widget.element.style.display="none";
  const dom=node.addDOMWidget("composition_editor","MOSS_COMPOSITION_EDITOR",editor.root,
    {serialize:false,hideOnZoom:false,hideInPanel:true,vueNodeRenderer:"native",getMinHeight:()=>EDITOR_MIN_HEIGHT});
  configureEditorWidget(dom);
  node._mossComposition=editor;
  if (initializeSize) node.setSize?.(DEFAULT_NODE_SIZE.map((min, i) => Math.max(node.size?.[i] || 0, min)));
}

app.registerExtension({
  name:"MOSSImage.Composition",
  async beforeRegisterNodeDef(nodeType,nodeData) {
    if(nodeData.name!=="MOSSImageComposition")return;
    const proto=nodeType.prototype;
    const created=proto.onNodeCreated;
    proto.onNodeCreated=function(...args){const result=created?.apply(this,args);mount(this);return result};
    const configure=proto.onConfigure;
    proto.onConfigure=function(...args){
      const result=configure?.apply(this,args);mount(this, false);
      const w=this.widgets?.find(w=>w.name==="composition");
      if(w&&this._mossComposition)try{this._mossComposition.setState(w.value)}catch(e){this._mossComposition.message("Saved state could not load: "+e.message,true)}
      return result;
    };
    const executed=proto.onExecuted;
    proto.onExecuted=function(message){const result=executed?.call(this,message);this._mossComposition?.executed(message);return result};
    const removed=proto.onRemoved;
    proto.onRemoved=function(...args){this._mossComposition?.destroy();this._mossComposition=null;return removed?.apply(this,args)};
  }
});
