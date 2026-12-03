"""Self-contained Plato Key calibration, dataset management and inference."""
from . import collector_routes, processing_routes, prepare_routes, review_routes
from . import rewrite_jobs, calibration_routes
from . import update_routes

WEB_DIRECTORY = "./web"
NODE_CLASS_MAPPINGS = {}

from .pk_calibration.nodes import comfy_entrypoint
