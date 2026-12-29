"""Read-only local model catalog and the exact CPU prompt preview."""
import asyncio

from .composition import compile_state
from .embedding_store import list_files, resolve_file, search


def register_routes():
    from aiohttp import web
    import folder_paths
    from server import PromptServer

    routes = PromptServer.instance.routes

    @routes.get("/moss_composition/catalog")
    async def catalog(request):
        def work():
            from .snapref_assets import adapter_files, input_images
            return {"loras": folder_paths.get_filename_list("loras"), "embeddings": list_files(),
                    "snapref": adapter_files(), "images": input_images()}
        try:
            return web.json_response(await asyncio.to_thread(work))
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @routes.get("/moss_composition/concepts")
    async def concepts(request):
        try:
            result = await asyncio.to_thread(search, resolve_file(request.query.get("file", "")),
                                             request.query.get("q", ""), int(request.query.get("offset", 0)), 50)
            return web.json_response(result)
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @routes.post("/moss_composition/compile")
    async def compile_preview(request):
        try:
            body = await request.json()
            result = compile_state(body.get("composition"))
            return web.json_response(result)
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)
