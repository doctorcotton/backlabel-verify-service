# 分布式运行运维合同

## 进程职责

- Migration Job：`uv run alembic upgrade head`，必须先于新版 API/Worker 发布。
- API Pod：`uv run uvicorn backlabel_verify_service.app:app --host 0.0.0.0 --port 8000`。
- Worker Pod：`uv run backlabel-worker`，消费 Redis Streams 并执行任务。
- Outbox relay：Worker 已内置 relay；也可独立运行 `uv run backlabel-outbox-relay`。
- API/Worker 都不会自动执行迁移。

## ConfigMap

```dotenv
BACKLABEL_RUNTIME_MODE=distributed
BACKLABEL_ENVIRONMENT=production
BACKLABEL_DATABASE_POOL_SIZE=10
BACKLABEL_DATABASE_MAX_OVERFLOW=20
BACKLABEL_REDIS_TASK_STREAM=backlabel:tasks
BACKLABEL_REDIS_CONSUMER_GROUP=backlabel-workers
BACKLABEL_MAX_CONCURRENT_TASKS=8
BACKLABEL_MAX_PENDING_TASKS=64
BACKLABEL_WORKER_CONCURRENCY=2
BACKLABEL_TASK_LEASE_SECONDS=180
BACKLABEL_TASK_HEARTBEAT_SECONDS=30
BACKLABEL_PROVIDER_CONCURRENCY_LIMITS={"jojo-ocr":3}
BACKLABEL_ARTIFACT_BACKEND=oss
BACKLABEL_OSS_REGION=auto
BACKLABEL_OSS_KEY_PREFIX=production
BACKLABEL_OSS_ADDRESSING_STYLE=virtual
AGENT_ACTIVE_PROFILE=jojo
AGENT_PROFILE_JOJO_BASE_URL=https://max.jojocode.com/v1
AGENT_PROFILE_JOJO_MODEL=gpt-5.6-terra
AGENT_PROFILE_JOJO_API_MODE=responses
AGENT_PROFILE_JOJO_TIMEOUT_SECONDS=120
AGENT_PROFILE_JOJO_OCR_NAME=jojo-ocr
AGENT_PROFILE_JOJO_OCR_MAX_CONCURRENCY=3
```

`BACKLABEL_MAX_CONCURRENT_TASKS + BACKLABEL_MAX_PENDING_TASKS` 是所有 Pod 共用的硬容量。
本地 benchmark 不连接这套 admission gate，只受 `--concurrency` 控制。

## Secret

```dotenv
BACKLABEL_DATABASE_URL=postgresql+asyncpg://USER:PASSWORD@HOST:5432/DB
BACKLABEL_REDIS_URL=rediss://USER:PASSWORD@HOST:6379/0
BACKLABEL_OSS_ENDPOINT=https://OSS_ENDPOINT
BACKLABEL_OSS_BUCKET=BUCKET
BACKLABEL_OSS_ACCESS_KEY_ID=ACCESS_KEY_ID
BACKLABEL_OSS_ACCESS_KEY_SECRET=ACCESS_KEY_SECRET
BACKLABEL_OSS_SECURITY_TOKEN=
AGENT_PROFILE_JOJO_API_KEY=
```

凭据只允许由 K8s Secret 注入。JSON 日志和评测报告不得包含这些值。

## Probe

- Liveness：`GET /health`，不访问外部依赖。
- Readiness：`GET /ready`，检查 PostgreSQL、Redis、OSS，失败返回 `503`。
- 建议由 Deployment 使用 `startupProbe` 保护冷启动，`readinessProbe` 指向 `/ready`，
  `livenessProbe` 指向 `/health`；具体阈值由运维平台维护。

## 可靠性语义

- 提交事务同时写 `QUEUED` 任务和 outbox，relay 用 `FOR UPDATE SKIP LOCKED` 发布。
- Redis consumer group 允许消息重复；PostgreSQL 原子 claim 和终态检查保证单一终态。
- Worker lease 180 秒，每 30 秒续租；崩溃后由其他 Worker 回收过期 lease。
- 可重试基础设施错误最多执行 3 次，退避 5 秒、30 秒；业务和配置错误不重试。
- artifact key 为 `环境/任务/artifact/SHA-256`；相同内容重复写入得到相同对象键，索引 upsert 幂等。
- 关闭 Worker 时先停止拉取，等待当前任务；取消时释放 lease 并重新写入 outbox。

## 发布顺序

1. 部署/验证 PostgreSQL、Redis、OSS Secret 与网络策略。
2. 独立 Migration Job 执行 `alembic upgrade head`。
3. 发布 Worker，确认 consumer group 和 `/ready` 依赖均正常。
4. 发布 API，观察 `503 task_queue_saturated`、outbox backlog、lease 与 provider 并发指标。
5. 不使用本仓 Compose 或文档内容覆盖集团现有 K8s、Dockerfile 和平台探针策略。
