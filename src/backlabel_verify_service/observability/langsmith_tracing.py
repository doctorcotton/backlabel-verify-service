from __future__ import annotations

import functools
import inspect
import os
from collections.abc import Callable
from typing import Any, Literal, TypeVar

RunType = Literal["chain", "tool", "llm", "retriever", "embedding", "prompt", "parser"]

F = TypeVar("F", bound=Callable[..., Any])


def is_langsmith_enabled() -> bool:
    tracing = os.getenv("LANGSMITH_TRACING", "").strip().lower()
    if tracing in {"0", "false", "no", "off", ""}:
        return False
    if tracing in {"1", "true", "yes", "on"}:
        return bool(os.getenv("LANGSMITH_API_KEY", "").strip())
    return bool(os.getenv("LANGSMITH_API_KEY", "").strip())


def sanitize_vision_inputs(value: object) -> object:
    if isinstance(value, bytes):
        return {"byteLength": len(value), "kind": "bytes"}
    if isinstance(value, dict):
        sanitized: dict[str, object] = {}
        for key, item in value.items():
            if key in {"image_bytes", "file_bytes", "source_file_bytes"} and isinstance(item, bytes):
                sanitized[key] = {"byteLength": len(item), "kind": "bytes"}
            elif key in {"api_key", "apiKey", "authorization"}:
                sanitized[key] = "***"
            else:
                sanitized[key] = sanitize_vision_inputs(item)
        return sanitized
    if isinstance(value, list):
        return [sanitize_vision_inputs(item) for item in value]
    if isinstance(value, tuple):
        return [sanitize_vision_inputs(item) for item in value]
    return value


def bind_run_metadata(**metadata: object) -> None:
    if not is_langsmith_enabled():
        return
    try:
        from langsmith.run_helpers import get_current_run_tree
    except ImportError:
        return
    run_tree = get_current_run_tree()
    if run_tree is None:
        return
    filtered = {key: value for key, value in metadata.items() if value is not None}
    if not filtered:
        return
    if run_tree.metadata is None:
        run_tree.metadata = {}
    run_tree.metadata.update(filtered)


def traceable_stage(
    name: str,
    *,
    run_type: RunType = "chain",
) -> Callable[[F], F]:
    def decorator(func: F) -> F:
        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: object, **kwargs: object) -> object:
                if not is_langsmith_enabled():
                    return await func(*args, **kwargs)
                try:
                    from langsmith.run_helpers import traceable
                except ImportError:
                    return await func(*args, **kwargs)
                traced = traceable(
                    name=name,
                    run_type=run_type,
                    process_inputs=sanitize_vision_inputs,
                )(func)
                return await traced(*args, **kwargs)

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def sync_wrapper(*args: object, **kwargs: object) -> object:
            if not is_langsmith_enabled():
                return func(*args, **kwargs)
            try:
                from langsmith.run_helpers import traceable
            except ImportError:
                return func(*args, **kwargs)
            traced = traceable(
                name=name,
                run_type=run_type,
                process_inputs=sanitize_vision_inputs,
            )(func)
            return traced(*args, **kwargs)

        return sync_wrapper  # type: ignore[return-value]

    return decorator
