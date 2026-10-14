"""ASGI entry point: uvicorn kp.service.app:app"""

from kp.common.observability import configure_logging
from kp.service.api import create_app

configure_logging("INFO")
app = create_app()
