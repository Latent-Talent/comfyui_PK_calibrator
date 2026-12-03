"""Application-wide Plato Keys tools; no workflow nodes registered."""
from . import collector_routes, processing_routes, prepare_routes, review_routes
from . import rewrite_jobs, calibration_routes

WEB_DIRECTORY = "./web"
NODE_CLASS_MAPPINGS = {}
