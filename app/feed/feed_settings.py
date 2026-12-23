"""从环境变量读取喂养配置。"""

import os

from app.feed import feed_constants as fc


def load_database_url() -> str:
    """读取 DATABASE_URL。"""
    return os.getenv("DATABASE_URL", "").strip()


def load_neo4j_settings() -> tuple[str, str, str]:
    """读取 Neo4j 连接三元组 uri/user/password。"""
    uri = os.getenv("NEO4J_URI", "").strip()
    user = os.getenv("NEO4J_USER", "neo4j").strip()
    password = os.getenv("NEO4J_PASSWORD", "").strip()
    return uri, user, password


def load_embedding_settings() -> tuple[str, int]:
    """读取 embedding provider 与 dimension。"""
    provider = os.getenv("FEED_EMBEDDING_PROVIDER", fc.DEFAULT_EMBEDDING_PROVIDER).strip()
    raw_dim = os.getenv("FEED_EMBEDDING_DIMENSION", str(fc.DEFAULT_EMBEDDING_DIMENSION))
    return provider, int(raw_dim)


def load_zhipu_api_key() -> str:
    """读取智谱 API Key。"""
    return os.getenv("ZHIPU_API_KEY", "").strip()


def load_zhipu_api_base() -> str:
    """读取智谱 API Base。"""
    default_base = "https://open.bigmodel.cn/api/paas/v4"
    return os.getenv("ZHIPU_API_BASE", default_base).strip()


def is_database_configured() -> bool:
    """是否已配置 DATABASE_URL。"""
    return bool(load_database_url())
