from __future__ import annotations

from backlabel_verify_service.application.field_ambiguity_audit_service import (
    FieldAmbiguityAuditService,
)
from backlabel_verify_service.application.field_decision_service import (
    FieldDecisionService,
)
from backlabel_verify_service.application.ports import (
    DocumentRegionPlanner,
    LosslessRegionCropper,
    PromptRegistry,
    VisionModelClient,
)
from backlabel_verify_service.application.provider_fanout_service import (
    ProviderFanoutService,
)
from backlabel_verify_service.data.agent_env_config import (
    agent_audit_confusion_sets,
    agent_enable_pixel_audit,
    agent_logprob_margin_threshold,
    agent_pixel_refine_max_calls_per_field,
    agent_pixel_refine_padding_px,
)
from backlabel_verify_service.data.agent_referee_gateway import (
    OpenAiAgentsRefereeGateway,
)
from backlabel_verify_service.data.agent_runtime_settings import (
    AgentRuntimeSettings,
    load_agent_runtime_settings,
)
from backlabel_verify_service.data.document_field_capture_runtime import (
    OpenAiDocumentFieldCaptureRuntime,
)
from backlabel_verify_service.data.field_workflow_runtime import (
    OpenAiAgentsFieldWorkflowRuntime,
)
from backlabel_verify_service.data.glyph_pixel_refiner import (
    build_glyph_pixel_refiner_for_client,
)
from backlabel_verify_service.data.glyph_window_localizer import (
    ProjectionGlyphWindowLocalizer,
)


class AgentRuntimeFactory:
    def __init__(
        self,
        prompt_registry: PromptRegistry,
        *,
        settings: AgentRuntimeSettings | None = None,
    ) -> None:
        self._prompt_registry = prompt_registry
        self._settings = settings or load_agent_runtime_settings()

    def build_referee_gateway(self) -> "OpenAiAgentsRefereeGateway":
        return OpenAiAgentsRefereeGateway(
            prompt_registry=self._prompt_registry,
            model_config=self._settings.referee,
        )

    def build_document_field_capture_runtime(
        self,
        *,
        document_region_planner: DocumentRegionPlanner,
        lossless_region_cropper: LosslessRegionCropper,
    ) -> "OpenAiDocumentFieldCaptureRuntime":
        return OpenAiDocumentFieldCaptureRuntime(
            prompt_registry=self._prompt_registry,
            document_region_planner=document_region_planner,
            lossless_region_cropper=lossless_region_cropper,
        )

    def build_field_workflow_runtime(
        self,
        *,
        providers: list[VisionModelClient],
        provider_fanout_service: ProviderFanoutService,
        field_decision_service: FieldDecisionService,
    ) -> "OpenAiAgentsFieldWorkflowRuntime":
        return OpenAiAgentsFieldWorkflowRuntime(
            prompt_registry=self._prompt_registry,
            model_config=self._settings.manager,
            providers=providers,
            provider_fanout_service=provider_fanout_service,
            field_decision_service=field_decision_service,
            field_ambiguity_audit_service=FieldAmbiguityAuditService(
                glyph_window_localizer=ProjectionGlyphWindowLocalizer(),
                margin_threshold=agent_logprob_margin_threshold(),
                confusion_sets=agent_audit_confusion_sets(),
                padding_px=agent_pixel_refine_padding_px(),
                max_calls_per_field=agent_pixel_refine_max_calls_per_field(),
                enabled=agent_enable_pixel_audit(),
            ),
            glyph_pixel_refiners={
                provider.provider_name: build_glyph_pixel_refiner_for_client(
                    client=provider,
                    system_prompt=self._prompt_registry.render("pixel_glyph_refine"),
                )
                for provider in providers
            },
        )
