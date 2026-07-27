# 分布式运行运维合同

## 进程职责

- Migration Job：`uv run alembic upgrade head`，必须先于新版 API/Worker 发布。
- API Pod：`uv run uvicorn backlabel_verify_service.app:app --host 0.0.0.0 --port 8000`。
- Worker Pod：`uv run backlabel-worker`，消费 Redis Streams 并执行任务。
- Pi Sidecar：仅与 Worker 同 Pod，通过共享 Unix Socket 提供受控证据编排；
  API Pod 不运行 Sidecar。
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
BACKLABEL_AGENT_RUNTIME_ENGINE=openai_agents
BACKLABEL_PI_CANARY_PERCENT=0
BACKLABEL_PI_SOCKET_PATH=/var/run/backlabel-pi/agent.sock
BACKLABEL_PI_MAX_TURNS=8
BACKLABEL_PI_MAX_TOOL_CALLS=20
BACKLABEL_PI_MAX_PROVIDER_TOOL_CALLS=8
BACKLABEL_PI_RUN_TIMEOUT_SECONDS=180
BACKLABEL_PI_MAX_CONCURRENT_RUNS=2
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
BACKLABEL_PI_AGENT_API_KEY=
```

凭据只允许由 K8s Secret 注入。`BACKLABEL_PI_AGENT_API_KEY` 只注入 Pi
Sidecar，不能进入 API 容器、Python Worker 协议、JSON 日志或评测报告。

## Probe

- Liveness：`GET /health`，不访问外部依赖。
- API Readiness：`GET /ready` 检查 PostgreSQL、Redis、OSS；本地一体化运行且
  新任务可能选择 Pi 时也检查 Socket。
- Worker 启动前执行同一 readiness preflight；当新任务可能选择 Pi 时必须
  检查 Sidecar Socket，失败即拒绝启动。API Pod 不要求本地 Sidecar。
- 建议由 Deployment 使用 `startupProbe` 保护冷启动，`readinessProbe` 指向 `/ready`，
  `livenessProbe` 指向 `/health`；具体阈值由运维平台维护。

## 可靠性语义

- 提交事务同时写 `QUEUED` 任务和 outbox，relay 用 `FOR UPDATE SKIP LOCKED` 发布。
- Redis consumer group 允许消息重复；PostgreSQL 原子 claim 和终态检查保证单一终态。
- Worker lease 180 秒，每 30 秒续租；崩溃后由其他 Worker 回收过期 lease。
- 可重试基础设施错误最多执行 3 次，退避 5 秒、30 秒；业务和配置错误不重试。
- artifact key 为 `环境/任务/artifact/SHA-256`；相同内容重复写入得到相同对象键，索引 upsert 幂等。
- 关闭 Worker 时先停止拉取，等待当前任务；取消时释放 lease 并重新写入 outbox。
- `agent_runtime_engine` 在任务提交时持久化；重试沿用原引擎，禁止同一
  attempt 因 Sidecar 故障静默切换到旧 Runtime。
- Pi 每个模型 turn 先向 Python Host 获取 `pi-agent-manager` 全局 provider
  lease；OCR 工具继续使用原 provider lease、熔断和并发保护。

## Pi Sidecar Pod 合同

- Node 版本固定 `>=22.19.0`，依赖锁定
  `@earendil-works/pi-agent-core@0.82.1` 与
  `@earendil-works/pi-ai@0.82.1`。
- Worker 与 Sidecar 共享 `emptyDir`，挂载点 `/var/run/backlabel-pi`；
  Socket 为 `/var/run/backlabel-pi/agent.sock`。不新增公共 HTTP 路由。
- Sidecar 使用非 root 用户、只读根文件系统，不挂载 ServiceAccount
  Token；仅工作目录和 Socket `emptyDir` 可写。
- NetworkPolicy 只允许 Sidecar 访问公司模型 Gateway；禁止任意外网。
- 生产 manifest 只暴露认证的五个审核能力，不包含
  `bash/read/write/edit` 或任意网络工具。
- 本仓只提供通信和配置合同；不得用本地 Compose 覆盖集团 K8s、
  Dockerfile、探针阈值或 Secret 管理。

## Canary、排空与回滚

1. UAT 将 `BACKLABEL_AGENT_RUNTIME_ENGINE=pi_agent`，先完成质量门禁。
2. 生产设置 `canary`，按 5% → 25% → 50% → 100% 推进；每阶段至少观察
   24 小时并满足样本量。
3. 回滚只把新任务比例设为 0；已经持久化为 `pi_agent` 的任务仍由
   Sidecar 执行，Sidecar 必须保留到这些任务排空。
4. 观察 `backlabel_pi_runtime_events_total`、
   `backlabel_pi_tool_calls_total`、`backlabel_pi_tool_duration_ms`、
   `backlabel_pi_provider_lease_wait_ms` 和 `backlabel_pi_model_tokens_total`。
5. Pi 100% 稳定至少 7 天后，才允许另开分支删除
   `openai-agents` Python 依赖。

## 发布顺序

1. 部署/验证 PostgreSQL、Redis、OSS Secret 与网络策略。
2. 独立 Migration Job 执行 `alembic upgrade head`。
3. 发布 Worker，确认 consumer group 和 `/ready` 依赖均正常。
4. 发布 API，观察 `503 task_queue_saturated`、outbox backlog、lease 与 provider 并发指标。
5. 不使用本仓 Compose 或文档内容覆盖集团现有 K8s、Dockerfile 和平台探针策略。
