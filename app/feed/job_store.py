"""喂养 Job 内存存储。"""

import threading
import uuid
from typing import Dict

from app.feed.feed_constants import JOB_STATUS_PENDING
from app.feed.feed_models import FeedJobRecord

_store: Dict[str, FeedJobRecord] = {}
_lock = threading.Lock()


def create_job(project_id: str, document_id: str) -> FeedJobRecord:
    """创建 pending Job。"""
    job_id = str(uuid.uuid4())
    record = FeedJobRecord(
        job_id=job_id,
        project_id=project_id,
        document_id=document_id,
        status=JOB_STATUS_PENDING,
    )
    with _lock:
        _store[job_id] = record
    return record


def get_job(job_id: str) -> FeedJobRecord | None:
    """读取 Job。"""
    with _lock:
        return _store.get(job_id)


def update_job(record: FeedJobRecord) -> None:
    """更新 Job。"""
    with _lock:
        _store[record.job_id] = record
