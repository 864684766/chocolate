"""FastAPI 应用模块初始化（巧克力喂养双服务写库端）。"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.feed.storage.pg_session import create_tables_if_needed
from app.infra.exceptions.exceptions import register_exception_handlers
from app.infra.logging import setup_logging
from .feed import router as feed_router
from .health import router as health_router


def create_app() -> FastAPI:
    """创建并配置 FastAPI 应用。"""
    setup_logging()
    _ensure_tables()
    app = FastAPI(
        title="巧克力 Feed API",
        version="0.2.0",
        description="RAG 数据喂养双服务：多媒体清洗后写 PG + Neo4j",
    )
    register_exception_handlers(app)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health_router, tags=["system"])
    app.include_router(feed_router)
    return app


def _ensure_tables() -> None:
    """启动时创建 PG 表（若已配置 DATABASE_URL）。"""
    try:
        create_tables_if_needed()
    except Exception:
        return
