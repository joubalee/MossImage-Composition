"""Registration and route invocation without starting a network listener."""
import asyncio
import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]


@unittest.skipUnless(importlib.util.find_spec("aiohttp"),"requires aiohttp")
class RegistrationTests(unittest.TestCase):
    def test_package_registers_one_node_and_namespaced_routes(self):
        from aiohttp import web
        routes=web.RouteTableDef()
        server=types.SimpleNamespace(PromptServer=types.SimpleNamespace(instance=types.SimpleNamespace(routes=routes)))
        folder=types.SimpleNamespace(get_filename_list=lambda name:[])
        name="_moss_composition_registration"
        spec=importlib.util.spec_from_file_location(name, ROOT/"__init__.py",submodule_search_locations=[str(ROOT)])
        module=importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules,{"server":server,"folder_paths":folder,name:module}):
            spec.loader.exec_module(module)
            self.assertEqual(list(module.NODE_CLASS_MAPPINGS),["MOSSImageComposition"])
            self.assertEqual(module.WEB_DIRECTORY,"./web")
            self.assertEqual({r.path for r in routes},{"/moss_composition/catalog","/moss_composition/concepts","/moss_composition/compile"})
            node=module.NODE_CLASS_MAPPINGS["MOSSImageComposition"]
            state=node.INPUT_TYPES()["required"]["composition"][1]["default"]
            handler=next(r.handler for r in routes if r.path.endswith("/compile"))
            class Request:
                async def json(self):return {"composition":state}
            response=asyncio.run(handler(Request()))
            body=json.loads(response.text)
            self.assertEqual(response.status,200)
            self.assertEqual(body["state"]["version"],1)
            self.assertEqual(body["mode"],"caption")
            class BadRequest:
                async def json(self):return {"composition":"{}"}
            response=asyncio.run(handler(BadRequest()))
            self.assertEqual(response.status,400)
