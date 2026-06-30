from __future__ import annotations

import hashlib
import json
from pathlib import Path

from backlabel_verify_service.application.models import (
    TokenLogprob,
    TokenLogprobCandidate,
    VisionModelRequest,
    VisionModelResponse,
)
from backlabel_verify_service.application.ports import VisionModelClient
from backlabel_verify_service.observability.api_cache_stats import api_cache_stats


class CachedVisionModelClient:
    def __init__(
        self,
        *,
        inner: VisionModelClient,
        cache_dir: Path,
        model: str,
    ) -> None:
        self._inner = inner
        self._cache_dir = cache_dir
        self._model = model
        self.provider_name = inner.provider_name

    async def generate_json(self, request: VisionModelRequest) -> VisionModelResponse:
        cache_key = self._build_cache_key(request)
        cache_path = self._cache_dir / f"{cache_key}.json"
        if cache_path.exists():
            api_cache_stats.record_ocr_hit()
            return self._load_response(cache_path)
        api_cache_stats.record_ocr_miss()
        response = await self._inner.generate_json(request)
        self._write_response(cache_path, response)
        return response

    def _build_cache_key(self, request: VisionModelRequest) -> str:
        prompt_digest = hashlib.sha256(request.system_prompt.encode("utf-8")).hexdigest()
        field_key = request.field_key or ""
        digest = hashlib.sha256(
            b"|".join(
                [
                    hashlib.sha256(request.image_bytes).digest(),
                    field_key.encode("utf-8"),
                    request.user_prompt.encode("utf-8"),
                    prompt_digest.encode("ascii"),
                    self.provider_name.encode("utf-8"),
                    self._model.encode("utf-8"),
                ]
            )
        ).hexdigest()
        return digest

    def _load_response(self, cache_path: Path) -> VisionModelResponse:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        return VisionModelResponse(
            output_text=str(payload["outputText"]),
            prompt_tokens=int(payload["promptTokens"]) if payload.get("promptTokens") is not None else None,
            completion_tokens=int(payload["completionTokens"])
            if payload.get("completionTokens") is not None
            else None,
            token_logprobs=[
                TokenLogprob(
                    token=str(item["token"]),
                    logprob=float(item["logprob"]) if item.get("logprob") is not None else None,
                    top_candidates=[
                        TokenLogprobCandidate(
                            token=str(candidate["token"]),
                            logprob=float(candidate["logprob"]) if candidate.get("logprob") is not None else None,
                        )
                        for candidate in item.get("topCandidates", [])
                    ],
                )
                for item in payload.get("tokenLogprobs", [])
            ],
            supports_logprobs=bool(payload.get("supportsLogprobs", False)),
            request_id=str(payload["requestId"]) if payload.get("requestId") is not None else None,
        )

    def _write_response(self, cache_path: Path, response: VisionModelResponse) -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "outputText": response.output_text,
            "promptTokens": response.prompt_tokens,
            "completionTokens": response.completion_tokens,
            "supportsLogprobs": response.supports_logprobs,
            "requestId": response.request_id,
            "tokenLogprobs": [
                {
                    "token": item.token,
                    "logprob": item.logprob,
                    "topCandidates": [
                        {
                            "token": candidate.token,
                            "logprob": candidate.logprob,
                        }
                        for candidate in item.top_candidates
                    ],
                }
                for item in response.token_logprobs
            ],
        }
        temp_path = cache_path.with_suffix(".json.tmp")
        temp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        temp_path.replace(cache_path)

    @property
    def inner(self) -> VisionModelClient:
        return self._inner
