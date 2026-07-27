from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TypeAlias

from backlabel_verify_service.application.review_tool_registry import JsonValue

PI_REVIEW_PROTOCOL_VERSION = "pi-review-runtime/v1"
MAX_PI_IMAGE_FRAME_BYTES = 16 * 1024 * 1024

PythonMessageType: TypeAlias = str
SidecarMessageType: TypeAlias = str


class PiProtocolError(ValueError):
    pass


@dataclass(slots=True, frozen=True)
class PiProtocolMessage:
    protocol: str
    message_type: str
    run_id: str
    payload: dict[str, JsonValue]


def encode_message(message: PiProtocolMessage) -> bytes:
    if message.protocol != PI_REVIEW_PROTOCOL_VERSION:
        raise PiProtocolError(f"不支持的协议版本: {message.protocol}")
    return (
        json.dumps(
            {
                "protocol": message.protocol,
                "type": message.message_type,
                "runId": message.run_id,
                "payload": message.payload,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
    )


def decode_message(line: bytes) -> PiProtocolMessage:
    if len(line) > MAX_PI_IMAGE_FRAME_BYTES:
        raise PiProtocolError("Pi 协议帧超过 16 MiB")
    try:
        raw = json.loads(line)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise PiProtocolError("Pi 协议帧不是有效 JSON") from error
    if not isinstance(raw, dict):
        raise PiProtocolError("Pi 协议帧必须是 JSON 对象")
    protocol = raw.get("protocol")
    message_type = raw.get("type")
    run_id = raw.get("runId")
    payload = raw.get("payload", {})
    if protocol != PI_REVIEW_PROTOCOL_VERSION:
        raise PiProtocolError(f"不支持的协议版本: {protocol}")
    if not isinstance(message_type, str) or not message_type:
        raise PiProtocolError("Pi 协议帧缺少 type")
    if not isinstance(run_id, str) or not run_id:
        raise PiProtocolError("Pi 协议帧缺少 runId")
    if not isinstance(payload, dict):
        raise PiProtocolError("Pi 协议 payload 必须是 JSON 对象")
    return PiProtocolMessage(
        protocol=protocol,
        message_type=message_type,
        run_id=run_id,
        payload=payload,
    )
