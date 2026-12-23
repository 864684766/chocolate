"""喂养契约单元测试：chunk_id 与 hashing embedder。"""

from app.feed.chunk_id_helper import build_chunk_id
from app.feed.chunk_mapper import map_processed_chunks
from app.feed.hashing_embedder import HashingEmbedder
from app.rag.processing.interfaces import ProcessedChunk


def test_build_chunk_id_format() -> None:
    """chunk_id 应为 document_id:index。"""
    assert build_chunk_id("doc-1", 0) == "doc-1:0"
    assert build_chunk_id("doc-1", 3) == "doc-1:3"


def test_map_processed_chunks_reindexes() -> None:
    """映射后 index 从 0 连续编号。"""
    chunks = [
        ProcessedChunk(text="第一段", id="c0", meta={}),
        ProcessedChunk(text="第二段", id="c1", meta={}),
    ]
    mapped = map_processed_chunks(chunks, "d1", "demo", "chocolate:d1")
    assert mapped[0].chunk_id == "d1:0"
    assert mapped[1].chunk_id == "d1:1"
    assert mapped[0].project_id == "demo"


def test_hashing_embedder_dimension() -> None:
    """哈希向量维度与配置一致。"""
    embedder = HashingEmbedder(dimension=256)
    vectors = embedder.embed_texts(["hello", "world"])
    assert len(vectors) == 2
    assert len(vectors[0]) == 256
