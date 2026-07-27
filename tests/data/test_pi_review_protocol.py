from __future__ import annotations

import pytest

from backlabel_verify_service.data.pi_review_protocol import (
    PI_REVIEW_PROTOCOL_VERSION,
    PiProtocolError,
    PiProtocolMessage,
    decode_message,
    encode_message,
)


def test_pi_protocol_jsonl_round_trip() -> None:
    message = PiProtocolMessage(
        protocol=PI_REVIEW_PROTOCOL_VERSION,
        message_type="tool_result",
        run_id="run-1",
        payload={"toolCallId": "call-1", "ok": True},
    )

    encoded = encode_message(message)

    assert encoded.endswith(b"\n")
    assert decode_message(encoded) == message


def test_pi_protocol_rejects_wrong_version() -> None:
    with pytest.raises(PiProtocolError, match="不支持的协议版本"):
        decode_message(
            b'{"protocol":"pi-review-runtime/v2","type":"ready",'
            b'"runId":"run-1","payload":{}}\n'
        )
