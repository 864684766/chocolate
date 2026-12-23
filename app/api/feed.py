"""POST /feed/v1/jobs 与 GET /feed/v1/jobs/{id}。"""

from typing import List, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.feed.capabilities_service import build_capabilities_payload
from app.feed.feed_constants import FEED_API_PREFIX
from app.feed.feed_settings import is_database_configured
from app.feed.job_store import create_job, get_job
from app.rag.service.ingestion_helpers import (
    build_upload_items,
    classify_or_400,
    make_raw_sample_objects,
    run_manual_upload,
)

router = APIRouter(prefix=FEED_API_PREFIX, tags=["feed"])


@router.get("/capabilities")
def get_capabilities() -> dict:
    """返回支持的数据源类型。"""
    return build_capabilities_payload()


@router.post("/jobs")
async def create_feed_job(
    project_id: str = Form(...),
    document_id: str = Form(...),
    dataset: Optional[str] = Form(None),
    files: List[UploadFile] = File(...),
) -> dict:
    """创建异步喂养 Job。"""
    _require_database()
    accepted, rejected = classify_or_400(files)
    job = create_job(project_id=project_id.strip(), document_id=document_id.strip())
    job.accepted_count = len(accepted)
    job.rejected = rejected
    items = await build_upload_items(accepted, dataset)
    raw_list = run_manual_upload(items)
    samples = make_raw_sample_objects(raw_list)
    source = f"chocolate:{document_id}"
    from app.feed.job_runner import spawn_feed_job

    spawn_feed_job(job, samples, source)
    return _job_to_dict(job)


@router.get("/jobs/{job_id}")
def fetch_feed_job(job_id: str) -> dict:
    """查询 Job 状态。"""
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job 不存在: {job_id}")
    return _job_to_dict(job)


def _require_database() -> None:
    """未配置 PG 时 503。"""
    if not is_database_configured():
        raise HTTPException(status_code=503, detail="未配置 DATABASE_URL")


def _job_to_dict(job) -> dict:
    """Job 转 JSON。"""
    return job.model_dump()
