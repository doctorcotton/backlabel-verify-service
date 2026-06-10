# backlabel-verify-service

包装背标文字核对服务，首版提供：

- `ocr_only`
- `vlm_only`
- `ocr_then_llm`

三条可插拔 pipeline 的统一任务编排、统一比对内核和统一报告结构。

## 开发

```bash
uv sync --extra dev
uv run pytest
uv run uvicorn backlabel_verify_service.app:app --reload
```

## 当前接口

- `POST /api/v1/verify`
- `GET /api/v1/tasks/{taskId}`
- `GET /api/v1/tasks/{taskId}/artifacts`
- `GET /api/v1/pipelines`
- `POST /api/v1/benchmarks/verify`
- `GET /api/v1/health`

## 当前实现说明

- 当前 provider 为内置 `mock` 适配器，用来验证多引擎编排和统一报告链路
- 输入已按统一视觉入口建模，后续可替换成真实栅格化、ROI、OCR、VLM、LLM provider
- 任务存储目前为内存仓储，便于快速试错；后续可替换成数据库与对象存储
