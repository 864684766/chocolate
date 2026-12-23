"""后台线程执行喂养 Job。"""

import threading

from app.feed.feed_models import FeedJobRecord
from app.rag.processing.interfaces import RawSample


def spawn_feed_job(job: FeedJobRecord, samples: list[RawSample], source: str) -> None:
    """在后台线程跑喂养流水线。"""
    thread = threading.Thread(
        target=_run_in_thread,
        args=(job, samples, source),
        daemon=True,
    )
    thread.start()


def _run_in_thread(job: FeedJobRecord, samples: list[RawSample], source: str) -> None:
    """线程入口（延迟导入 processing 重依赖）。"""
    from app.feed.pipeline_service import run_feed_pipeline

    try:
        run_feed_pipeline(job, samples, source)
    except Exception:
        return
