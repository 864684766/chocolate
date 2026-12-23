"""按 media.ai 契约写入 PG + Neo4j。"""

from app.feed.feed_models import FeedChunk, FeedDocument
from app.feed.feed_settings import load_embedding_settings
from app.feed.storage.neo4j_writer import Neo4jFeedWriter
from app.feed.storage.pg_repository import PgFeedRepository
from app.feed.zhipu_embedder import build_embedder


class MediaAiFeedWriter:
    """喂养写库编排。"""

    def __init__(self, pg_repo: PgFeedRepository, neo4j_writer: Neo4jFeedWriter) -> None:
        """绑定仓储。"""
        self._pg_repo = pg_repo
        self._neo4j_writer = neo4j_writer
        provider, dimension = load_embedding_settings()
        self._embedder = build_embedder(provider, dimension)

    def write(self, document: FeedDocument, chunks: list[FeedChunk]) -> int:
        """写入文档与 chunks。

        返回:
            int: 写入 chunk 数量。
        """
        if not chunks:
            self._pg_repo.upsert_document(document)
            return 0
        texts = [chunk.text for chunk in chunks]
        embeddings = self._embedder.embed_texts(texts)
        self._pg_repo.upsert_document(document)
        written = self._pg_repo.replace_chunks(document.document_id, chunks)
        self._neo4j_writer.write_document_chunks(document, chunks, embeddings)
        return written
