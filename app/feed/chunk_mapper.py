"""将 processing 产出映射为 FeedChunk 列表。"""

from app.feed.chunk_id_helper import build_chunk_id
from app.feed.feed_models import FeedChunk
from app.rag.processing.interfaces import ProcessedChunk


def map_processed_chunks(
    chunks: list[ProcessedChunk],
    document_id: str,
    project_id: str,
    source: str,
) -> list[FeedChunk]:
    """重编号 chunk 并生成 media.ai 格式 id。

    参数:
        chunks: 处理流水线输出。
        document_id: 目标文档 id。
        project_id: 项目 id。
        source: 来源前缀。

    返回:
        list[FeedChunk]: 可写库的 chunk 列表。
    """
    result: list[FeedChunk] = []
    for index, chunk in enumerate(chunks):
        result.append(
            FeedChunk(
                chunk_id=build_chunk_id(document_id, index),
                document_id=document_id,
                project_id=project_id,
                index=index,
                text=chunk.text,
                source=source,
            ),
        )
    return result
