"""Neo4j Chunk 写入（对齐 media.ai neo4j_chunk_writer）。"""

from neo4j import GraphDatabase

from app.feed import feed_constants as fc
from app.feed.feed_models import FeedChunk, FeedDocument
from app.feed.feed_settings import load_neo4j_settings

MERGE_DOCUMENT_CYPHER = (
    f"MERGE (d:{fc.LABEL_DOCUMENT} {{id: $document_id}}) "
    "SET d.project_id = $project_id, d.source = $source"
)
MERGE_CHUNK_CYPHER = (
    f"MATCH (d:{fc.LABEL_DOCUMENT} {{id: $document_id}}) "
    f"MERGE (c:{fc.LABEL_CHUNK} {{id: $chunk_id}}) "
    "SET c.text = $text, c.embedding = $embedding, "
    "c.chunk_index = $chunk_index, c.project_id = $project_id, c.source = $source "
    f"MERGE (d)-[:{fc.REL_HAS_CHUNK}]->(c)"
)
MERGE_NEXT_EDGE_CYPHER = (
    f"MATCH (a:{fc.LABEL_CHUNK} {{id: $from_chunk_id}}) "
    f"MATCH (b:{fc.LABEL_CHUNK} {{id: $to_chunk_id}}) "
    f"MERGE (a)-[:{fc.REL_NEXT}]->(b)"
)


class Neo4jFeedWriter:
    """Neo4j 喂养写入器。"""

    def __init__(self) -> None:
        """初始化 Driver。"""
        uri, user, password = load_neo4j_settings()
        if not uri or not password:
            self._driver = None
            return
        self._driver = GraphDatabase.driver(uri, auth=(user, password))

    def is_configured(self) -> bool:
        """是否可用。"""
        return self._driver is not None

    def write_document_chunks(
        self,
        document: FeedDocument,
        chunks: list[FeedChunk],
        embeddings: list[list[float]],
    ) -> int:
        """写入文档与 chunks。"""
        if self._driver is None:
            return 0
        with self._driver.session() as session:
            session.run(
                MERGE_DOCUMENT_CYPHER,
                document_id=document.document_id,
                project_id=document.project_id,
                source=document.source,
            )
            for chunk, embedding in zip(chunks, embeddings):
                session.run(
                    MERGE_CHUNK_CYPHER,
                    document_id=chunk.document_id,
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    embedding=embedding,
                    chunk_index=chunk.index,
                    project_id=chunk.project_id,
                    source=chunk.source,
                )
            _link_next_edges(session, chunks)
        return len(chunks)


def _link_next_edges(session, chunks: list[FeedChunk]) -> None:
    """建 NEXT 边。"""
    for previous, current in zip(chunks, chunks[1:]):
        session.run(
            MERGE_NEXT_EDGE_CYPHER,
            from_chunk_id=previous.chunk_id,
            to_chunk_id=current.chunk_id,
        )
