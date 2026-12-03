"""Self-contained Plato Key calibration, dataset management and inference."""
from . import collector_routes, processing_routes, prepare_routes, review_routes
from . import rewrite_jobs, calibration_routes
from . import anima_benchmark_routes, anima_evaluation_routes, update_routes

WEB_DIRECTORY = "./web"

from .pk_calibration.nodes import comfy_entrypoint
