"""Integrity checks for the bundled UI workflow; no model loading required."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from composition import compile_state


class WorkflowTests(unittest.TestCase):
    def test_kromoss_workflow(self):
        workflow = json.loads((ROOT / "workflows/MOSS_Composition_Kromoss.json").read_text())
        nodes = {n["id"]: n for n in workflow["nodes"]}
        self.assertEqual(len(nodes), len(workflow["nodes"]))
        links = {link[0]: link for link in workflow["links"]}
        self.assertEqual(len(links), len(workflow["links"]))
        self.assertEqual(workflow["last_node_id"], max(nodes))
        self.assertEqual(workflow["last_link_id"], max(links))
        for lid, source, slot, target, input_slot, kind in links.values():
            output = nodes[source]["outputs"][slot]
            input_ = nodes[target]["inputs"][input_slot]
            self.assertIn(lid, output["links"])
            self.assertEqual(input_["link"], lid)
            self.assertEqual(kind, output["type"])
            self.assertEqual(kind, input_["type"])
            self.assertLess(nodes[source]["order"], nodes[target]["order"])
        for n in nodes.values():
            for idx, input_ in enumerate(n["inputs"]):
                lid = input_["link"]
                if lid is not None:
                    self.assertEqual(links[lid][3:5], [n["id"], idx])
            for idx, output in enumerate(n["outputs"]):
                for lid in output["links"] or []:
                    self.assertEqual(links[lid][1:3], [n["id"], idx])
        by_type = {n["type"]: n for n in nodes.values()}
        self.assertEqual(set(by_type), {
            "UNETLoader", "CLIPLoader", "LoraLoaderModelOnly",
            "MOSSImageComposition", "EmptyFlux2LatentImage", "KSampler",
            "VAELoader", "VAEDecode", "SaveImage",
        })
        comp = by_type["MOSSImageComposition"]
        compiled = compile_state(comp["widgets_values"][0])
        self.assertEqual(compiled["mode"], "layout_json")
        self.assertEqual(len(compiled["state"]["regions"]),2)
        self.assertIn("anthropomorphic dog man",compiled["state"]["regions"][0]["caption"])
        self.assertIn("anthropomorphic cat woman",compiled["state"]["regions"][1]["caption"])
        self.assertEqual(compiled["state"],json.loads((ROOT/"examples/park_bench.json").read_text()))
        for r in compiled["state"]["regions"]:
            self.assertEqual(r["label"],"character")
            self.assertTrue(r["enabled"])
            self.assertFalse(r["locked"])
        for scope in [compiled["state"]["summary"]]+compiled["state"]["regions"]:
            self.assertEqual(scope["loras"],[])
            self.assertEqual(scope["embeddings"],[])
            self.assertFalse(scope["snapref"]["enabled"])
            self.assertEqual(scope["snapref"]["images"],[])
        self.assertEqual(comp["widgets_values_named"]["composition"], comp["widgets_values"][0])
        latent = by_type["EmptyFlux2LatentImage"]
        self.assertEqual(latent["widgets_values"][:2], [compiled["width"], compiled["height"]])
        for i, name in enumerate(("width", "height")):
            _, source, slot, *_ = links[latent["inputs"][i]["link"]]
            self.assertEqual(source, comp["id"])
            self.assertEqual(comp["outputs"][slot]["name"], name)
        sampler = by_type["KSampler"]
        for name in ("model", "positive", "negative"):
            inp=next(i for i in sampler["inputs"] if i["name"]==name)
            _, source, slot, *_ = links[inp["link"]]
            self.assertEqual(source, comp["id"])
            self.assertEqual(comp["outputs"][slot]["name"], name)
        self.assertGreater(sampler["widgets_values_named"]["cfg"], 1)
        self.assertEqual(by_type["LoraLoaderModelOnly"]["widgets_values_named"]["strength_model"], .7)
        self.assertIsNone(next(i for i in comp["inputs"] if i["name"]=="reference_image")["link"])
        vae = by_type["VAELoader"]
        self.assertIn(next(i for i in comp["inputs"] if i["name"]=="vae")["link"],vae["outputs"][0]["links"])
        self.assertEqual(set(workflow["extra"]),{"ds"})


if __name__ == "__main__":
    unittest.main()
