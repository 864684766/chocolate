# 巧克力文档索引

> **权威文档**在 media.ai：`docs/ARCHITECTURE.html` 第 13 章（Feeder 契约 + 本地联调拓扑）。

本仓库仅保留运行说明，旧 RAG/Agent/Chroma/Meilisearch 文档已删除。

## 快速链接

| 文档 | 说明 |
|------|------|
| [../README.md](../README.md) | 安装、API、本地联调命令 |
| [../.env.example](../.env.example) | 环境变量（DATABASE_URL、NEO4J、embedding） |
| [../../media.ai/docs/ARCHITECTURE.html#sec-13-1](../../media.ai/docs/ARCHITECTURE.html#sec-13-1) | `/feed/v1` API 契约 |
| [../../media.ai/docs/ARCHITECTURE.html#sec-13-2](../../media.ai/docs/ARCHITECTURE.html#sec-13-2) | 双服务 + 共享库本地联调 |
| [../../deploy/docker-compose.yml](../../deploy/docker-compose.yml) | 仅 PG + Neo4j 数据面 |

## 配置

| 文件 | 说明 |
|------|------|
| `config/app_config.json` | 服务器端口、ingestion 扩展名、OCR/ASR/caption、metadata |
| `config/stopwords.txt` | 关键词抽取停用词表 |

## 测试

```powershell
poetry run pytest tests/test_feed_*.py -q
```
