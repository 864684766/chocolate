"""SQLAlchemy PG 模型（与 media.ai documents/chunks 表一致）。"""

from datetime import datetime, timezone

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from app.feed.feed_constants import TABLE_CHUNKS, TABLE_DOCUMENTS


class Base(DeclarativeBase):
    """ORM 基类。"""


def utc_now() -> datetime:
    """返回 UTC 当前时间。"""
    return datetime.now(timezone.utc)


class DocumentModel(Base):
    """documents 表。"""

    __tablename__ = TABLE_DOCUMENTS

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), nullable=False)
    source: Mapped[str] = mapped_column(String(255), default="")
    text: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)


class ChunkModel(Base):
    """chunks 表。"""

    __tablename__ = TABLE_CHUNKS

    chunk_id: Mapped[str] = mapped_column(String(160), primary_key=True)
    document_id: Mapped[str] = mapped_column(String(128), ForeignKey(f"{TABLE_DOCUMENTS}.id"))
    project_id: Mapped[str] = mapped_column(String(64), nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    source: Mapped[str] = mapped_column(String(255), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)
