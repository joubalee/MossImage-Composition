"""Scene and scoped SnapRef integration against a tiny actual Comfy MOSS transformer."""
import importlib
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
PKG = "_moss_snapref_tests"
pkg = types.ModuleType(PKG)
pkg.__path__ = [str(ROOT)]
sys.modules[PKG] = pkg
C = importlib.import_module(PKG + ".composition")


class StateTests(unittest.TestCase):
    def test_reference_settings_migration_and_validation(self):
        s=C.parse_state({"version":1,"regions":[]})
        k=s["settings"]
        self.assertEqual(k["snapref_max_pixels"],524288)
        self.assertEqual(k["snapref_token_budget"],0)
        self.assertFalse(k["snapref_auto_fit"])
        self.assertEqual((k["guide_columns"],k["guide_rows"]),(3,3))
        for key,val in (("snapref_token_budget",-1),("snapref_max_pixels",False),("guide_columns",0),("target_mp",0),("target_ratio","0:1")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                C.parse_state({"version":1,"settings":{key:val}})

    def test_old_state_and_new_adapter_roundtrip(self):
        s = C.default_state()
        s["summary"].pop("snapref")
        s["regions"] = [{"id":"x","box":[0,0,1,1]}]
        s = C.parse_state(s)
        self.assertFalse(C.active_snapref(s["regions"][0]))
        s["summary"]["snapref"].update(enabled=True, adapter="test", images=[{"file":"a.png"}])
        s["summary"]["loras"] = [{"file":"a","strength":.5}]
        s["summary"]["embeddings"] = [{"file":"b","concepts":"example"}]
        parsed = C.parse_state(s)
        self.assertTrue(C.active_snapref(parsed["summary"]))
        self.assertEqual(parsed["summary"]["snapref"]["images"][0]["role"], "char")
        self.assertNotIn("snapref", C.compile_state(parsed)["native_json"])
        with self.assertRaises(ValueError):
            s["summary"]["snapref"]["fidelity"] = 2
            C.parse_state(s)


@unittest.skipUnless(importlib.util.find_spec("comfy") and importlib.util.find_spec("torch"), "requires ComfyUI")
class SnapRefTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = importlib.import_module(PKG + ".regional_snapref")
        cls.rt = cls.reg.RT
        cls.emb = importlib.import_module(PKG + ".regional_embeddings")

    def test_token_budget_and_auto_fit(self):
        sizes=[(1024,1024)]*5
        self.assertGreater(self.reg.reference_tokens(sizes,524288),8192)
        self.assertEqual(self.reg.fit_reference_cap(sizes,524288,0),524288)
        new_cap=self.reg.fit_reference_cap(sizes,524288,4096)
        self.assertLess(new_cap,524288)
        self.assertLessEqual(self.reg.reference_tokens(sizes,new_cap),4096)
        self.assertGreater(self.reg.reference_tokens(sizes,new_cap+1),4096)
        self.assertEqual(self.reg.reference_tokens([(1024,1024)],0),4096)
        self.assertLessEqual(self.reg.reference_tokens([(100000,16)],524288),2048)
        with self.assertRaisesRegex(ValueError,"minimum"):
            self.reg.fit_reference_cap(sizes,524288,4)

    def test_scoped_masks_and_shared_prefix(self):
        import torch
        left = ("a",(0,0,.75,1))
        right = ("b",(.5,0,1,1))
        same = ("c",(.5,0,1,1))
        masks = self.reg.scoped_masks([None,left,right,same,same],2,4,0,"cpu")
        self.assertEqual([idx.tolist() for idx,_ in masks],
                         [list(range(8)),[0,1,4,5],[],[2,3,6,7],[2,3,6,7]])
        groups = self.emb.attention_groups([((0,0,1,.5),1,1)],1,4,4,8,8,"cpu",False,1)
        for indices,allowed in groups:
            self.assertTrue(allowed[4])   # scene prefix
            if 3 in indices.tolist():
                self.assertFalse(allowed[5]) # region prefix is private

    def test_scene_lora_applies_model_only(self):
        from unittest.mock import Mock
        import comfy.sd
        import comfy.utils
        import folder_paths
        g = importlib.import_module(PKG + ".global_adapters")
        model, patched = Mock(), Mock()
        state = C.default_state()
        state["summary"]["loras"] = [{"file":"global.safetensors","enabled":True,"strength":.6},
                                     {"file":"off.safetensors","enabled":False,"strength":1}]
        with patch.object(folder_paths,"get_full_path_or_raise",return_value="/test/global.safetensors"), \
             patch.object(comfy.utils,"load_torch_file",return_value={"weights":1}), \
             patch.object(comfy.sd,"load_lora_for_models",return_value=(patched,None)) as apply:
            self.assertIs(g.apply_global_loras(model,state),patched)
            apply.assert_called_once_with(model,None,{"weights":1},.6,0)

    def test_catalog_and_reference_path(self):
        import tempfile
        from PIL import Image
        assets = self.reg.assets
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/"nested").mkdir()
            image=root/"nested"/"test.png"
            Image.new("RGB",(16,16)).save(image)
            with patch.object(assets.folder_paths,"get_input_directory",return_value=d):
                self.assertEqual(assets.input_images(),["nested/test.png"])
                self.assertEqual(assets.image_path("nested/test.png"),str(image))
                for bad in ("../test.png",str(image),"missing.png"):
                    with self.assertRaises(ValueError):
                        assets.image_path(bad)

    def test_real_moss_scoped_forward_cache_and_prefix(self):
        import torch
        import comfy.ops
        import comfy.patcher_extension as pe
        from comfy.ldm.moss_image.model import MOSSImage
        from comfy.model_patcher import ModelPatcher
        from importlib import import_module
        delta = import_module(PKG+".snapref_core.lora").Delta
        torch.manual_seed(43)
        dm = MOSSImage(dim=64,ffn_dim=128,num_heads=2,num_layers=1,text_dim=4096,
                       fused_qkv=True,dtype=torch.float32,device="cpu",operations=comfy.ops.manual_cast)
        with torch.inference_mode():
            for p in dm.parameters():
                p.copy_(torch.randn_like(p)*.08)
        base = torch.nn.Module()
        base.diffusion_model = dm
        mp = ModelPatcher(base,torch.device("cpu"),torch.device("cpu"))
        empty = types.SimpleNamespace(layer=lambda i:{})
        draw = types.SimpleNamespace(layer=lambda i:{"q":delta(torch.randn(2,64)*.1,torch.randn(64,2)*.1,1),
                                                     "o":delta(torch.ones(2,64)*.1,torch.ones(64,2)*.1,1)})
        # Stable drawing bank, independent synthetic references.
        weights = draw.layer(0)
        draw.layer = lambda i:weights
        ad = types.SimpleNamespace(path="synthetic",token="synthetic",name="synthetic",meta={},
                                   lam=torch.ones(1,2)*.5,on=lambda device,dtype:(empty,draw,None))
        r1 = self.rt.Reader(ad,[self.rt.Reference(torch.randn(1,128,2,2))],base_model=base)
        r2 = self.rt.Reader(ad,[self.rt.Reference(torch.randn(1,128,2,2))],base_model=base)
        x, t, ctx = torch.randn(1,128,2,4),torch.ones(1),torch.randn(1,5,4096)
        prefix = ((),torch.randn(2,4096),(0.,0.),2)
        mp.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL,self.emb.KEY,self.emb.regional_forward)
        left = ("left",(0,0,.5,1))
        with torch.inference_mode(), patch.object(self.reg.AD,"load",return_value=ad),patch.object(self.reg.AD,"release_all"):
            base_opts = {"wrappers":mp.wrappers,"cond_or_uncond":[0]}
            before = dm(x,t,ctx,base_opts,**{self.emb.KEY:prefix})
            self.rt.STORE.clear()
            local = self.reg.ScopedReaders([(left,r1)],0).patch(mp)
            opts = {"wrappers":local.wrappers,"cond_or_uncond":[0]}
            after = dm(x,t,ctx,opts,**{self.emb.KEY:prefix})
            self.assertGreater((before[:,:,:,:2]-after[:,:,:,:2]).abs().max().item(),1e-6)
            torch.testing.assert_close(before[:,:,:,2:],after[:,:,:,2:],rtol=1e-5,atol=1e-6)
            self.assertEqual(self.rt.STORE.cache[0].f_shift,7)
            previous = self.rt.STORE.encodes
            torch.testing.assert_close(after,dm(x,t,ctx,opts,**{self.emb.KEY:prefix}))
            self.assertEqual(self.rt.STORE.encodes,previous)
            # Global and local banks coexist; global changes formerly untouched half.
            both = self.reg.ScopedReaders([(None,r2),(left,r1)],0).patch(mp)
            out = dm(x,t,ctx,{"wrappers":both.wrappers,"cond_or_uncond":[0]},**{self.emb.KEY:prefix})
            self.assertGreater((after[:,:,:,2:]-out[:,:,:,2:]).abs().max().item(),1e-6)
            self.assertEqual(len(self.rt.STORE.cache),2)
            self.assertEqual([c.f_shift for c in self.rt.STORE.cache],[7,7])
            # Native scene prefixes already appear in context before SnapRef.
            # The reference positions and prediction must match the old
            # delayed-prefix path without a special model wrapper.
            native=self.emb.prepend_global([[ctx,{}]],prefix[1],prefix[2])[0][0]
            native_out=dm(x,t,native,{"wrappers":both.wrappers,"cond_or_uncond":[0]})
            torch.testing.assert_close(native_out,out,rtol=1e-5,atol=1e-6)
            self.assertEqual([c.f_shift for c in self.rt.STORE.cache],[7,7])
            self.assertEqual(self.rt.STORE.encodes,previous+2)
            weighted=((),prefix[1],(.75,-.25),2)
            delayed=dm(x,t,ctx,{"wrappers":both.wrappers,"cond_or_uncond":[0]},
                       **{self.emb.KEY:weighted})
            native,meta=self.emb.prepend_global([[ctx,{}]],prefix[1],weighted[2])[0]
            direct=dm(x,t,native,{"wrappers":both.wrappers,"cond_or_uncond":[0]},**meta)
            torch.testing.assert_close(direct,delayed,rtol=1e-5,atol=1e-6)
            # Regional prefixes still use spatial gating and align cached
            # reference positions; test both masked and compact SDPA paths.
            regions=(((0.,0.,1.,.5),2,1.),)
            for biases in ((0.,0.),(.5,-.5)):
                mixed=(regions,prefix[1],biases)
                regional_out=dm(x,t,ctx,{"wrappers":both.wrappers,"cond_or_uncond":[0]},
                                **{self.emb.KEY:mixed})
                self.assertTrue(torch.isfinite(regional_out).all())
                self.assertEqual(regional_out.shape,out.shape)
                self.assertEqual([c.f_shift for c in self.rt.STORE.cache],[7,7])
            # Fidelity 1: negative row has no read.
            neg = dm(x,t,ctx,{"wrappers":both.wrappers,"cond_or_uncond":[1]})
            stock_neg = dm(x,t,ctx,{"cond_or_uncond":[1]})
            torch.testing.assert_close(neg,stock_neg)
        self.rt.STORE.clear()
