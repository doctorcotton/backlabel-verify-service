"""默认组合根与启动装配。"""

from backlabel_verify_service.bootstrap.service_builder import (
    build_agent_field_eval_service,
    build_default_service,
)

__all__ = [
    "build_agent_field_eval_service",
    "build_default_service",
]
