from .nodes import MOSSImageComposition

NODE_CLASS_MAPPINGS = {"MOSSImageComposition": MOSSImageComposition}
NODE_DISPLAY_NAME_MAPPINGS = {"MOSSImageComposition": "MOSS Image Composition"}
WEB_DIRECTORY = "./web"

# Standalone prompt compiler/tests work outside ComfyUI.
try:
    from server import PromptServer
except ImportError:
    PromptServer = None
if PromptServer is not None and getattr(PromptServer, "instance", None) is not None:
    from .routes import register_routes
    register_routes()

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
