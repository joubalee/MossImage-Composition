import copy
import json
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from composition import compile_state, default_state, parse_state, centered_box


def region(**kwargs):
    return {"id":"r1","name":"Character A","label":"character","box":[.1,.2,.6,.8],
            "caption":"white hair",**kwargs}


class CompilerTests(unittest.TestCase):
    def test_empty_scene_plain_text(self):
        s = default_state()
        s["summary"]["caption"] = "A cozy room"
        self.assertEqual(compile_state(s)["prompt"], "A cozy room")

    def test_all_native_fields_and_order(self):
        s = default_state()
        s.update(width=1536, height=1024)
        s["summary"].update(caption="Two panels", meta=["comic","ink"], canvas="multi_panel", palette=["#f0d2ac"])
        s["regions"] = [
            region(id="bg", label="object", caption="interior", box=[0,0,1,1]),
            region(tags=["hoodie"], palette=["brown", "white"], negative="blue hair",
                   loras=[{"file":"x.safetensors"}], embeddings=[{"file":"b.safetensors"}]),
            region(id="text", label="text", caption="lettering", text=' "Hello" | 😀\n  world ', lettering={"usage":"speech bubble","direction":"vertical"}),
            region(id="off", enabled=False),
        ]
        out=compile_state(s)
        self.assertEqual(out["mode"],"layout_json")
        j=json.loads(out["prompt"])
        self.assertEqual(j["summary"],{"caption":"Two panels","meta":["comic","ink"],"canvas":"multi_panel","palette":["#f0d2ac"]})
        self.assertEqual(j["items"][0]["bbox"],[-512,-768,512,768])
        self.assertEqual(j["items"][1]["bbox"],[-308,-615,308,154])
        self.assertEqual(j["items"][1]["tags"],["hoodie"])
        self.assertEqual(j["items"][1]["palette"],["brown","white"])
        self.assertEqual(j["items"][2]["text"],s["regions"][2]["text"])
        self.assertIn("speech bubble", j["items"][2]["caption"])
        self.assertEqual(len(j["items"]),3)
        self.assertEqual(set(j),{"summary","items","bbox_coord_space","bbox_format"})
        self.assertNotIn("blue hair",out["prompt"])
        self.assertNotIn("safetensors",out["prompt"])
        self.assertEqual(out["negative"]["regions"][0]["prompt"],"blue hair")

    def test_negative_plan_and_presets(self):
        s=default_state()
        s["summary"]["negative"]="blur"
        s["regions"]=[region(negative="blue fur", presets={"focus":"shallow depth of field"}),region(id="x",negative="off",enabled=False)]
        out=compile_state(s)
        self.assertEqual(out["negative"]["global"],"blur")
        self.assertEqual(out["negative"]["regions"][0]["prompt"],"blur\nblue fur")
        self.assertIn("shallow depth of field",out["layout"]["items"][0]["caption"])
        self.assertNotIn("Placement",out["prompt"])
        s["settings"]["auto_position"]=True
        self.assertIn("Placement",compile_state(s)["prompt"])

    def test_modes(self):
        s=default_state();s["regions"]=[region()]
        for mode in ("auto","layout_json","hybrid","caption"):
            s["settings"]["output_mode"]=mode
            out=compile_state(s)
            if mode=="caption":
                self.assertEqual(out["prompt"],"white hair")
            else:
                self.assertIn("abs_centralized",out["prompt"])
        s["regions"]=[];s["settings"]["output_mode"]="layout_json"
        self.assertEqual(compile_state(s)["mode"],"caption")

    def test_validation(self):
        s=default_state();s["regions"]=[region()]
        for change in ({"width":17},{"height":False},{"version":True},
                       {"regions":[region(box=[0,0,0,1])]}, {"regions":[region(),region()]},
                       {"regions":[region(box=[0,0,1,float("nan")])]},
                       {"regions":[region(embeddings=[{"file":"x","strength":-1}])]},
                       {"summary":{"canvas":"unknown"}},{"summary":{"palette":"blue"}},
                       {"regions":[region(color="red")]}):
            with self.subTest(change=change),self.assertRaises(ValueError):
                parse_state({**s,**change})
        original=copy.deepcopy(s)
        compile_state(s)
        self.assertEqual(s,original)

    def test_golden_guide_is_visual_only_and_roundtrips(self):
        s=default_state()
        s["summary"]["caption"]="A quiet park"
        baseline=compile_state(s)
        s["settings"].update(show_guides=False, show_golden=True, golden_angle=125,
                             golden_flip_x=True, golden_flip_y=True, golden_scale=1.25,
                             golden_opacity=.55, golden_x=.2, golden_y=.8, golden_rectangles=False)
        compiled=compile_state(s)
        self.assertEqual(compiled["prompt"],baseline["prompt"])
        self.assertEqual(compiled["native_json"],baseline["native_json"])
        self.assertEqual(compiled["state"]["settings"],s["settings"])
        self.assertFalse(parse_state({"version":1,"regions":[]})["settings"]["show_golden"])
        for key,val in (("golden_angle",361),("golden_scale",0),("golden_x",1.1),("golden_opacity",.01),("golden_flip_x",1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                parse_state({"version":1,"settings":{key:val}})

    def test_rounding(self):
        self.assertEqual(centered_box([1/3,1/3,2/3,2/3], 48, 48),[-8,-8,8,8])


if __name__=="__main__":
    unittest.main()
