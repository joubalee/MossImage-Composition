"""CPU tests against the actual installed ComfyUI API (optional outside ComfyUI)."""
import importlib
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
PACKAGE="_moss_composition_tests"
package=types.ModuleType(PACKAGE)
package.__path__=[str(ROOT)]
sys.modules[PACKAGE]=package
composition=importlib.import_module(PACKAGE+".composition")
conditioning=importlib.import_module(PACKAGE+".conditioning")
store=importlib.import_module(PACKAGE+".embedding_store")
TORCH=importlib.util.find_spec("torch") is not None
COMFY=importlib.util.find_spec("comfy") is not None


def state():
    s=composition.default_state()
    s["width"]=64
    s["height"]=32
    s["summary"]["negative"]="global"
    s["regions"]=[
        {"id":"a","name":"A","box":[0,0,.75,1],"negative":"A bad",
         "loras":[{"file":"one","strength":.8},{"file":"two","strength":1.2},{"file":"zero","strength":0}],
         "embeddings":[{"file":"one","strength":.8},{"file":"two","strength":1.2}]},
        {"id":"b","name":"B","box":[.5,0,1,.5],"negative":"B bad",
         "loras":[{"file":"three","strength":1.1}],
         "embeddings":[{"file":"three","strength":1.1}]}
    ]
    return composition.parse_state(s)


@unittest.skipUnless(TORCH,"requires torch")
class NegativeTests(unittest.TestCase):
    def test_disjoint_masks_and_global_outside(self):
        import torch
        s=state()
        masks=conditioning.negative_masks(composition.negative_plan(s),64,32)
        torch.testing.assert_close(sum(masks),torch.ones(1,2,4))
        self.assertEqual(masks[0].tolist(),[[[0.,0.,0.,0.],[0.,0.,0.,1.]]])
        self.assertEqual(masks[1].tolist(),[[[1.,1.,0.,0.],[1.,1.,1.,0.]]])
        self.assertEqual(masks[2].tolist(),[[[0.,0.,1.,1.],[0.,0.,0.,0.]]])
        class Clip:
            def tokenize(self,text):return text
            def encode_from_tokens_scheduled(self,tokens):return [[tokens,{"original":True}]]
        out=conditioning.encode_negative(Clip(),s)
        self.assertEqual([x[0] for x in out],["global","global\nA bad","global\nB bad"])
        for _,meta in out:
            self.assertFalse(meta["set_area_to_bounds"])
            self.assertNotIn("area",meta)
            self.assertTrue(meta["original"])
        s["regions"]=[]
        self.assertEqual(conditioning.encode_negative(Clip(),s),[["global",{"original":True}]])

    @unittest.skipUnless(COMFY,"requires ComfyUI")
    def test_core_mask_keeps_full_latent_and_partition(self):
        import torch
        from comfy.samplers import get_area_and_mult, resolve_areas_and_cond_masks_multidim
        s=state()
        dims=(2,4)
        masks=conditioning.negative_masks(composition.negative_plan(s),64,32)
        conds=[{"mask":m, "mask_strength":1., "set_area_to_bounds":False,
                "model_conds":{},"uuid":i} for i,m in enumerate(masks)]
        resolve_areas_and_cond_masks_multidim(conds,dims,"cpu")
        latent=torch.zeros(1,128,*dims)
        multipliers=[]
        for c in conds:
            result=get_area_and_mult(c,latent,torch.tensor([1.]))
            self.assertEqual(result.input_x.shape,latent.shape)
            self.assertIsNone(result.area)
            multipliers.append(result.mult)
        torch.testing.assert_close(sum(multipliers),torch.ones_like(latent))


@unittest.skipUnless(TORCH and COMFY,"requires torch and ComfyUI")
class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lora=importlib.import_module(PACKAGE+".regional_lora")
        cls.emb=importlib.import_module(PACKAGE+".regional_embeddings")

    def fake_model(self):
        import comfy.model_base
        from unittest.mock import Mock
        # No real weights or GPU allocation.
        mock=Mock()
        mock.model=Mock(spec=comfy.model_base.MOSSImage)
        mock.clone.return_value=Mock()
        return mock

    def test_lora_stack_same_region(self):
        import torch
        model=self.fake_model()
        with patch.object(self.lora.comfy.lora,"model_lora_keys_unet",return_value={}),patch.object(self.lora,"load_region_lora") as load:
            wrapped=self.lora.apply_loras(model,state())
        self.assertIs(wrapped,model.clone.return_value)
        self.assertEqual([c.args[4] for c in load.call_args_list],[0,0,1])
        self.assertEqual([c.args[3] for c in load.call_args_list],[.8,1.2,1.1])
        hook=wrapped.add_wrapper_with_key.call_args_list[-1].args[-1]
        self.assertEqual(hook.strengths,[1.2,1.1])
        _,masks=hook.masks(2,4,4,"cpu",torch.float32)
        self.assertEqual(len(masks),2)
        self.assertEqual(masks[0].flatten().tolist(),[1,1,1,0,1,1,1,0])
        self.assertEqual(masks[1].flatten().tolist(),[0,0,0,1,0,0,0,0])

    def test_lora_delta_hooks_stack(self):
        import torch
        from types import SimpleNamespace
        x=torch.ones(1,4,2);out=torch.zeros_like(x)
        a=SimpleNamespace(h=lambda x,span:torch.ones_like(span))
        b=SimpleNamespace(h=lambda x,span:torch.ones_like(span)*2)
        mask=torch.tensor([[[1.],[1.],[0.],[0.]]])
        hook=self.lora.make_hook([(0,a,None),(0,b,None)],[mask],0)
        hook(None,(x,),out)
        self.assertEqual(out.flatten().tolist(),[3,3,3,3,0,0,0,0])

    def test_embedding_stack_groups_tokens(self):
        import torch
        model=self.fake_model()
        positive=[[torch.zeros(1,3,4096),{}]]
        with patch.object(self.emb,"resolve_file",side_effect=lambda f:f),patch.object(self.emb,"load_prefix",side_effect=lambda f,c,s:(torch.ones(2,4096)*s,[s,s])):
            wrapped,marked=self.emb.apply_embeddings(model,positive,state())
        self.assertIs(wrapped,model.clone.return_value)
        self.assertNotIn("model_conds",positive[0][1])
        regions,prefix,biases=marked[0][1]["model_conds"][self.emb.KEY].cond
        self.assertEqual([r[1] for r in regions],[4,2])
        self.assertEqual([r[2] for r in regions],[1.2,1.1])
        self.assertEqual(prefix.shape,(6,4096))
        self.assertEqual(list(biases),[.8,.8,1.2,1.2,1.1,1.1])
        self.assertEqual(self.emb.image_owners(2,4,regions,"cpu").tolist(),[0,0,0,1,0,0,0,-1])

    def test_attention_gating(self):
        import torch
        regions=(((0,0,1,.5),2,1.),((0,.5,1,1),1,1.))
        q=k=torch.zeros(1,6,8);v=torch.zeros_like(q);v[:,2:4]=100.
        gate=self.emb.RegionalAttention(regions,1,2,4)
        output=gate(None,q,k,v,1,transformer_options={"block_type":"single"},_inside_attn_wrapper=True)
        self.assertGreater(float(output[0,0,0]),0)
        self.assertEqual(float(output[0,1,0]),0)
        self.assertEqual(float(output[0,5,0]),0)

    def test_no_adapters_is_noop(self):
        model=object();positive=object();s=composition.default_state()
        self.assertIs(self.lora.apply_loras(model,s),model)
        self.assertEqual(self.emb.apply_embeddings(model,positive,s),(model,positive))

    def test_node_routes_outputs(self):
        import torch
        node=importlib.import_module(PACKAGE+".nodes").MOSSImageComposition()
        s=state();model=self.fake_model()
        class Clip:
            def tokenize(self,text):return text
            def encode_from_tokens_scheduled(self,tokens):return [[torch.zeros(1,3,4096),{"encoded":tokens}]]
        with patch.object(self.lora,"apply_loras",return_value=model),patch.object(self.emb,"apply_embeddings",side_effect=lambda m,p,s:(m,p)):
            out=node.compose(model,Clip(),composition.dump(s))
        m,p,n,w,h,prompt=out["result"]
        self.assertIs(m,model);self.assertEqual((w,h),(64,32))
        self.assertEqual(p[0][1]["encoded"],prompt)
        self.assertEqual(len(n),3)
        self.assertIn("mask",n[0][1])
        self.assertNotIn("mask",p[0][1])


if __name__=="__main__":unittest.main()
