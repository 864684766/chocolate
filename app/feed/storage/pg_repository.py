"""PG documents/chunks 写入。"""

from sqlalchemy.orm import Session

from app.feed.feed_models import FeedChunk, FeedDocument
from app.feed.storage.pg_models import ChunkModel, DocumentModel


class PgFeedRepository:
    """PG 喂养仓储。"""

    def __init__(self, session: Session) -> None:
        """绑定 Session。"""
        self._session = session

    def upsert_document(self, document: FeedDocument) -> None:
        """写入或覆盖文档。"""
        row = self._session.get(DocumentModel, document.document_id)
        if row is None:
            row = DocumentModel(id=document.document_id)
            self._session.add(row)
        row.project_id = document.project_id
        row.source = document.source
        row.text = document.text
        self._session.commit()

    def replace_chunks(self, document_id: str, chunks: list[FeedChunk]) -> int:
        """覆盖写入 chunks。"""
        self._delete_chunks(document_id)
        for chunk in chunks:
            self._session.add(_to_chunk_model(chunk))
        self._session.commit()
        return len(chunks)

    def _delete_chunks(self, document_id: str) -> None:
        """删除旧 chunks。"""
        query = self._session.query(ChunkModel)
        query.filter(ChunkModel.document_id == document_id).delete()
        self._session.commit()


def _to_chunk_model(chunk: FeedChunk) -> ChunkModel:
    """FeedChunk 转 ORM。"""
    return ChunkModel(
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        project_id=chunk.project_id,
        chunk_index=chunk.index,
        text=chunk.text,
        source=chunk.source,
    )
