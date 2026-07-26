from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from backlabel_verify_service.data.mineru_structured_document_parser import (
    MineruStructuredDocumentParser,
)

REAL_PDF_PATH = os.getenv("MINERU_REAL_PDF_PATH", "").strip()

if os.getenv("RUN_REAL_MINERU_API") != "1":
    pytestmark = pytest.mark.skip(reason="未设置 RUN_REAL_MINERU_API=1，跳过 MinerU 官方 API 专项测试")
elif not os.getenv("MINERU_API_KEY"):
    pytestmark = pytest.mark.skip(reason="未设置 MINERU_API_KEY，跳过 MinerU 官方 API 专项测试")
elif not REAL_PDF_PATH:
    pytestmark = pytest.mark.skip(reason="未设置 MINERU_REAL_PDF_PATH，跳过 MinerU 官方 API 专项测试")
elif not Path(REAL_PDF_PATH).exists():
    pytestmark = pytest.mark.skip(reason="MINERU_REAL_PDF_PATH 指向的文件不存在，跳过 MinerU 官方 API 专项测试")
else:
    pytestmark = [pytest.mark.real_file, pytest.mark.mineru_api]


async def test_real_mineru_api_parse_pdf_returns_structured_blocks() -> None:
    sample_path = Path(REAL_PDF_PATH)
    parser = MineruStructuredDocumentParser()

    parsed = await parser.parse(
        filename=sample_path.name,
        content_type="application/pdf",
        file_bytes=sample_path.read_bytes(),
    )

    assert parsed.parser_name == "mineru-api-vlm"
    assert len(parsed.pages) > 0
    assert parsed.raw_summary["mineruTaskId"]
    assert parsed.raw_summary["mineruTraceId"]
    assert parsed.raw_summary["remoteState"] == "done"

    print(
        json.dumps(
            {
                "filename": parsed.filename,
                "pageCount": len(parsed.pages),
                "blockCount": len(parsed.blocks),
                "mineruTaskId": parsed.raw_summary["mineruTaskId"],
                "mineruTraceId": parsed.raw_summary["mineruTraceId"],
            },
            ensure_ascii=False,
        )
    )
