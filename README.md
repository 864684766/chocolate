# 巧克力 · RAG 数据喂养（双服务写库端）

独立 **Feeder** 服务：多媒体清洗 → embedding → 写 PostgreSQL + Neo4j（与 media.ai 共用数据面，media.ai 只读检索）。

## 架构边界

| 组件 | 职责 |
|------|------|
| **巧克力（本仓库）** | `POST/GET /feed/v1/*` 喂养 API + 多媒体 processing |
| **media.ai** | Chat / Hybrid RAG / 知识库只读 |
| **巧克力 Web** | `E:\test\chocolate-web` 运营上传台 |

**已移除**（C1 瘦身）：Chroma、Meilisearch、检索编排、Agent、LLM 适配器、旧 `/ingestion` `/agent` 路由。

## Python 环境

| 项 | 约定 |
|----|------|
| Python | `>=3.13,<3.14` |
| 虚拟环境 | 项目内 `.venv`（见 `poetry.toml`） |

```powershell
cd E:\test\chocolate
.\scripts\bootstrap_env.ps1
```

## API

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/health` | 服务健康 |
| GET | `/feed/v1/capabilities` | 支持的数据源 |
| POST | `/feed/v1/jobs` | 创建喂养 Job |
| GET | `/feed/v1/jobs/{id}` | 查询 Job |

```powershell
poetry run uvicorn main:app --port 8001
```

## 配置

复制 `.env.example` 为 `.env`，填写 `DATABASE_URL`、`NEO4J_*`、`FEED_EMBEDDING_*`。

契约详见 media.ai `docs/ARCHITECTURE.html` sec-13.1。项目内文档索引见 `docs/README.md`（旧 RAG 文档已删除）。

## 本地联调（双服务 + 共享库）

**不需要** Traefik / Celery / Redis。仅共享 PostgreSQL + Neo4j：

```powershell
# 1. 数据面
cd E:\test\deploy
copy .env.example .env
docker compose up -d

# 2. 巧克力（:8001）
cd E:\test\chocolate
copy .env.example .env   # DATABASE_URL 指向 127.0.0.1:5432
poetry run uvicorn main:app --port 8001

# 3. chocolate-web（:5174）
cd E:\test\chocolate-web
pnpm dev
```

media.ai（:8000）与 media-web（:5173）共用同一 `DATABASE_URL`。详见 media.ai `docs/ARCHITECTURE.html#sec-13-2`。

## 测试

```powershell
poetry run pytest tests/test_feed_*.py -q
```

## 目录（精简后）

```
app/
├── api/           # feed.py、health.py
├── feed/          # 写 PG+Neo4j、Job、embedding
├── rag/
│   ├── data_ingestion/   # 上传校验
│   ├── processing/       # 多媒体提取/分块
│   └── service/          # ingestion_helpers
└── infra/         # 日志、配置、模型加载（OCR/ASR）
```
