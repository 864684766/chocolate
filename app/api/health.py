"""巧克力喂养服务健康检查。"""

from datetime import datetime, timezone

from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.feed.feed_settings import is_database_configured, load_neo4j_settings

router = APIRouter()


class HealthPayload(BaseModel):
    """健康检查响应体。"""

    status: str = Field(description="healthy 或 degraded")
    service: str = Field(default="巧克力-feed", description="服务名")
    database_configured: bool = Field(description="是否配置 DATABASE_URL")
    neo4j_configured: bool = Field(description="是否配置 Neo4j")
    timestamp: str = Field(description="UTC 时间戳")


@router.get("/health", response_model=HealthPayload)
def health_check() -> HealthPayload:
    """返回喂养服务可用性摘要。"""
    neo4j_uri, _, neo4j_password = load_neo4j_settings()
    db_ok = is_database_configured()
    neo4j_ok = bool(neo4j_uri and neo4j_password)
    status = "healthy" if db_ok else "degraded"
    return HealthPayload(
        status=status,
        database_configured=db_ok,
        neo4j_configured=neo4j_ok,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
