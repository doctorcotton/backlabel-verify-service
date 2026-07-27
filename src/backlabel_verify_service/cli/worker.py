from __future__ import annotations

import asyncio
import signal
from socket import gethostname
from uuid import uuid4

from backlabel_verify_service.bootstrap.distributed_runtime import (
    build_distributed_runtime,
)
from backlabel_verify_service.data.distributed.worker import BacklabelWorker
from backlabel_verify_service.data.runtime_settings import load_runtime_settings
from backlabel_verify_service.observability.json_logging import configure_json_logging


async def _run() -> None:
    configure_json_logging()
    settings = load_runtime_settings()
    worker_id = f"{gethostname()}-{uuid4().hex[:8]}"
    resources = build_distributed_runtime(settings, worker_id=worker_id)
    readiness = await resources.readiness()
    failed_checks = [
        name for name, status in readiness.items() if status != "ok"
    ]
    if failed_checks:
        await resources.close()
        raise RuntimeError(
            f"Worker readiness 检查失败: {','.join(failed_checks)}"
        )
    worker = BacklabelWorker(resources, worker_id=worker_id)
    loop = asyncio.get_running_loop()
    for event in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(event, worker.stop)
    try:
        await worker.run()
    finally:
        await resources.close()


def main() -> None:
    asyncio.run(_run())


if __name__ == "__main__":
    main()
