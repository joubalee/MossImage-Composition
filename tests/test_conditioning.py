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

    def test_identical_negative_prompts_share_one_prediction(self):
        import torch
        s=state()
        s["regions"][1]["negative"]=s["regions"][0]["negative"]
        masks=conditioning.negative_masks(composition.negative_plan(s),64,32)
        class Clip:
            def tokenize(self,text):return text
            def encode_from_tokens_scheduled(self,tokens):return [[tokens,{}]]
        out=conditioning.encode_negative(Clip(),s)
        self.assertEqual(len(out),2)
        torch.testing.assert_close(out[0][1]["mask"],masks[0])
        torch.testing.assert_close(out[1][1]["mask"],masks[1]+masks[2])
        torch.testing.assert_close(sum(meta["mask"] for _,meta in out),torch.ones(1,2,4))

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

    def test_compact_lora_matches_dense_with_feather_and_partial_projection(self):
        import torch
        from types import SimpleNamespace
        torch.manual_seed(48)
        x=torch.randn(2,12,4)
        original=torch.randn(2,12,6)
        masks=[torch.tensor([[[0.],[.3],[1.],[0.],[.8],[0.],[0.],[0.]]]),
               torch.ones(1,8,1),torch.zeros(1,8,1)]
        a=torch.randn(6,4)
        b=torch.randn(2,4)
        calls=[]
        def adapter(w):
            def h(x,span):
                calls.append(x.shape[-2])
                return torch.nn.functional.linear(x,w)
            return SimpleNamespace(h=h)
        entries=[(0,adapter(a),None),(0,adapter(b),(2,2)),
                 (1,adapter(a),None),(2,adapter(a),None)]
        out=original.clone()
        self.lora.make_hook(entries,masks,2)(None,(x,),out)
        self.assertEqual(calls,[3,3,8])  # compact, compact, dense; empty skipped
        expected=original.clone()
        for region,w,part in [(0,a,None),(0,b,(2,2)),(1,a,None),(2,a,None)]:
            span=expected[:,2:10]
            target=span if part is None else span.narrow(-1,*part)
            target.add_(torch.nn.functional.linear(x[:,2:10],w)*masks[region])
        torch.testing.assert_close(out,expected)
        torch.testing.assert_close(out[:,:2],original[:,:2])
        torch.testing.assert_close(out[:,10:],original[:,10:])

    def test_compact_actual_comfy_adapters(self):
        import torch
        from comfy.weight_adapter import LoRAAdapter,LoHaAdapter,LoKrAdapter
        torch.manual_seed(91)
        x=torch.randn(2,12,8)
        base=torch.randn(2,12,8)
        mask=torch.tensor([[[0.],[.4],[1.],[0.],[0.],[0.],[0.],[.7],[0.],[0.],[0.],[0.]]])
        def rand(*shape):return torch.randn(*shape)*.1
        adapters=[
            LoRAAdapter(set(),(rand(8,2),rand(2,8),2.,None,None,None)),
            LoHaAdapter(set(),(rand(8,2),rand(2,8),2.,rand(8,2),rand(2,8),None,None,None)),
            LoKrAdapter(set(),(rand(2,2),rand(4,4),None,None,None,None,None,None,None)),
        ]
        for adapter in adapters:
            with self.subTest(adapter=type(adapter).__name__):
                adapter.multiplier=-.7
                expected=base+adapter.h(x,base)*mask
                actual=base.clone()
                self.lora.make_hook([(0,adapter,None)],[mask],0)(None,(x,),actual)
                torch.testing.assert_close(actual,expected)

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

    def test_global_embeddings_use_native_conditioning_and_preserve_bias(self):
        import torch
        model=self.fake_model()
        s=composition.default_state()
        s["summary"]["embeddings"]=[{"file":"one","strength":1,"enabled":True}]
        s=composition.parse_state(s)
        context=torch.randn(2,3,4096)
        prefix=torch.randn(2,4096)
        old_mask=torch.tensor([[1,1,0],[1,0,0]])
        old_bias=torch.tensor([[.1,0.,-.5],[0.,.2,0.]])
        for weights,bias in [([0.,0.],None),([.1,-.2],None),([.1,-.2],old_bias)]:
            with self.subTest(weights=weights,existing=bias is not None):
                meta={"attention_mask":old_mask}
                if bias is not None: meta["context_attention_bias"]=bias
                with patch.object(self.emb,"resolve_file",return_value="one"),patch.object(self.emb,"load_prefix",return_value=(prefix,weights)):
                    returned,out=self.emb.apply_embeddings(model,[[context,meta]],s)
                self.assertIs(returned,model)
                model.clone.assert_not_called()
                torch.testing.assert_close(out[0][0],torch.cat((prefix[None].expand(2,-1,-1),context),dim=1))
                torch.testing.assert_close(out[0][1]["attention_mask"],torch.cat((torch.ones(2,2,dtype=old_mask.dtype),old_mask),dim=1))
                self.assertNotIn("model_conds",out[0][1])
                if any(weights) or bias is not None:
                    target=torch.cat((torch.tensor(weights)[None].expand(2,-1),bias if bias is not None else torch.zeros(2,3)),dim=1)
                    torch.testing.assert_close(out[0][1]["context_attention_bias"],target)
                else:
                    self.assertNotIn("context_attention_bias",out[0][1])
                self.assertIs(meta["attention_mask"],old_mask)

    def test_compact_attention_matches_masked_reference(self):
        import torch
        from comfy.ldm.modules.attention import attention_pytorch
        torch.manual_seed(19)
        regions=(((0,0,1,.75),2,.8),((0,.5,1,1),2,1.2))
        for text_only in (True,False):
            # Include shared global prefixes, overlap, and appended reference
            # keys; compare both zero-bias and arbitrarily weighted attention.
            h,w,text_len,global_count=2,4,8,1
            qlen=text_len if text_only else h*w+text_len
            klen=qlen if text_only else qlen+3
            q=torch.randn(2,qlen,16)
            k,v=torch.randn(2,klen,16),torch.randn(2,klen,16)
            gate=self.emb.RegionalAttention(regions,h,w,text_len,global_count)
            groups=self.emb.attention_groups(regions,h,w,text_len,qlen,klen,q.device,text_only,global_count)
            for mask in (None,torch.randn(2,1,1,klen)*.4):
                with self.subTest(text_only=text_only,weighted=mask is not None):
                    dense=torch.full((2,1,qlen,klen),float("-inf"))
                    bias=torch.zeros(2,1,1,klen) if mask is None else mask
                    for queries,allowed in groups:
                        values=bias.masked_fill(~allowed[None,None,None,:],float("-inf"))
                        dense[:,:,queries,:]=values.expand(-1,-1,queries.numel(),-1)
                    expected=attention_pytorch(q,k,v,2,mask=dense)
                    with patch.object(self.emb,"attention_pytorch",wraps=attention_pytorch) as fn:
                        actual=gate(None,q,k,v,2,mask=mask,transformer_options={"block_type":"text" if text_only else "single"})
                    torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
                    if mask is None:
                        self.assertTrue(all(c.kwargs.get("mask") is None for c in fn.call_args_list))
                        self.assertTrue(any(c.args[1].shape[1]<klen for c in fn.call_args_list))
                    else:
                        self.assertTrue(all(c.kwargs["mask"] is not None for c in fn.call_args_list))
            self.assertEqual(len(gate.plans),1)

    def test_regional_geometry_cache_and_backend_preservation(self):
        import torch
        regions=(((0.,0.,1.,.5),2,1.),)
        prefix=torch.randn(2,4096)
        context=torch.randn(1,3,4096)
        cache={}
        original=object()
        opts={"optimized_attention_override":original,"cond_or_uncond":[0]}
        seen=[]
        def execute(x,t,context,transformer_options,**kwargs):
            seen.append((context,transformer_options,kwargs))
            return x
        for width in (4,4,6):
            self.emb.regional_forward(execute,torch.zeros(1,128,2,width),torch.ones(1),context,opts,
                                      _cache=cache,**{self.emb.KEY:(regions,prefix,(0.,0.))})
        self.assertIs(seen[0][1]["optimized_attention_override"],seen[1][1]["optimized_attention_override"])
        self.assertIsNot(seen[0][1]["optimized_attention_override"],seen[2][1]["optimized_attention_override"])
        self.assertNotIn("context_attention_bias",seen[0][2])
        self.assertIs(opts["optimized_attention_override"],original)
        self.emb.regional_forward(execute,torch.zeros(1,128,2,4),torch.ones(1),context,opts,
                                  **{self.emb.KEY:((),prefix,(0.,0.),2)})
        self.assertIs(seen[-1][1]["optimized_attention_override"],original)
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
