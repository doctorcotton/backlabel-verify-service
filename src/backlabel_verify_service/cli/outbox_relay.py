from __future__ import annotations

import asyncio
import signal

from backlabel_verify_service.bootstrap.distributed_runtime import (
    build_distributed_runtime,
)
from backlabel_verify_service.data.distributed.outbox_relay import (
    RedisStreamOutboxRelay,
)
from backlabel_verify_service.data.runtime_settings import load_runtime_settings
from backlabel_verify_service.observability.json_logging import configure_json_logging


async def _run() -> None:
    configure_json_logging()
    settings = load_runtime_settings()
    resources = build_distributed_runtime(settings)
    assert settings.redis is not None
    relay = RedisStreamOutboxRelay(
        resources.session_factory,
        resources.redis,
        settings.redis,
        resources.gate,
    )
    loop = asyncio.get_running_loop()
    for event in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(event, relay.stop)
    try:
        await relay.run()
    finally:
        await resources.close()


def main() -> None:
    asyncio.run(_run())


if __name__ == "__main__":
    main()
