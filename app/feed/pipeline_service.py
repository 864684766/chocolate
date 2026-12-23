"""喂养流水线：processing → 映射 → 写 PG/Neo4j。"""

from app.feed.chunk_mapper import map_processed_chunks
from app.feed.feed_constants import JOB_STATUS_COMPLETED, JOB_STATUS_FAILED, JOB_STATUS_RUNNING
from app.feed.feed_models import FeedDocument, FeedJobRecord
from app.feed.job_store import update_job
from app.feed.media_ai_feed_writer import MediaAiFeedWriter
from app.feed.storage.neo4j_writer import Neo4jFeedWriter
from app.feed.storage.pg_repository import PgFeedRepository
from app.feed.storage.pg_session import pg_session_scope
from app.rag.processing.interfaces import RawSample
from app.rag.processing.pipeline import ProcessingPipeline
from app.rag.processing.quality_checker import SimpleQualityAssessor


def run_feed_pipeline(job: FeedJobRecord, samples: list[RawSample], source: str) -> FeedJobRecord:
    """执行喂养并更新 Job 状态。"""
    job.status = JOB_STATUS_RUNNING
    update_job(job)
    try:
        chunks = _process_samples(samples)
        feed_chunks = map_processed_chunks(chunks, job.document_id, job.project_id, source)
        document = _build_document(job, chunks, source)
        written = _write_to_storage(document, feed_chunks)
        job.chunks_written = written
        job.status = JOB_STATUS_COMPLETED
    except Exception as exc:
        job.status = JOB_STATUS_FAILED
        job.error_message = str(exc)
    update_job(job)
    return job


def _process_samples(samples: list[RawSample]):
    """运行 processing 流水线。"""
    pipeline = ProcessingPipeline(quality=SimpleQualityAssessor())
    return pipeline.run(samples)


def _build_document(job: FeedJobRecord, chunks, source: str) -> FeedDocument:
    """拼接全文作为 document.text。"""
    parts = [chunk.text for chunk in chunks if chunk.text.strip()]
    return FeedDocument(
        document_id=job.document_id,
        project_id=job.project_id,
        source=source,
        text="\n\n".join(parts),
    )


def _write_to_storage(document: FeedDocument, feed_chunks: list) -> int:
    """写入 PG 与 Neo4j。"""
    with pg_session_scope() as session:
        writer = MediaAiFeedWriter(PgFeedRepository(session), Neo4jFeedWriter())
        return writer.write(document, feed_chunks)
