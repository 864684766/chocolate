"""PG Session 工厂。"""

from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.feed.feed_settings import load_database_url
from app.feed.storage.pg_models import Base


def is_database_configured() -> bool:
    """是否配置了 DATABASE_URL。"""
    return bool(load_database_url())


def create_tables_if_needed() -> None:
    """创建 documents/chunks 表（若不存在）。"""
    engine = _build_engine()
    Base.metadata.create_all(bind=engine)


@contextmanager
def pg_session_scope():
    """提供 PG Session 上下文。"""
    engine = _build_engine()
    factory = sessionmaker(bind=engine)
    session = factory()
    try:
        yield session
    finally:
        session.close()


def _build_engine():
    """构造 SQLAlchemy Engine。"""
    url = load_database_url()
    if not url:
        raise RuntimeError("未配置 DATABASE_URL")
    return create_engine(url, pool_pre_ping=True)
