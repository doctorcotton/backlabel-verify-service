from backlabel_verify_service.bootstrap.service_builder import build_default_service
from backlabel_verify_service.presentation.api import create_app

app = create_app(service=build_default_service())
