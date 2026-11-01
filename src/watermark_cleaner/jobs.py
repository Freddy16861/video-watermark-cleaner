"""Background job queue: one worker thread runs removal jobs one after another (one GPU)."""

from __future__ import annotations

import logging
import queue
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .i18n import get_language, set_language, tr

LOGGER = logging.getLogger(__name__)


@dataclass
class Job:
    id: str
    title: str
    run: Callable[["Job"], Path]
    state: str = "queued"          # queued | running | done | failed | cancelled
    stage: str = "排队中"
    progress: float = 0.0          # 0..1 within the current stage
    message: str = ""
    output: Optional[Path] = None
    created: float = field(default_factory=time.time)
    finished: Optional[float] = None
    cancel_requested: bool = False
    lang: str = field(default_factory=get_language)

    def update(self, stage: Optional[str] = None, progress: Optional[float] = None) -> None:
        if stage is not None:
            self.stage = stage
        if progress is not None:
            self.progress = max(0.0, min(1.0, progress))

    def cancelled(self) -> bool:
        return self.cancel_requested

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "state": self.state,
            "stage": tr(self.stage),
            "progress": round(self.progress, 4),
            "message": self.message,
            "output_name": self.output.name if self.output else None,
            "created": self.created,
            "finished": self.finished,
        }


class JobManager:
    def __init__(self) -> None:
        self._jobs: Dict[str, Job] = {}
        self._queue: "queue.Queue[str]" = queue.Queue()
        self._lock = threading.Lock()
        self._worker = threading.Thread(target=self._loop, name="wmc-jobs", daemon=True)
        self._worker.start()

    def submit(self, title: str, run: Callable[[Job], Path]) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], title=title, run=run)
        with self._lock:
            self._jobs[job.id] = job
        self._queue.put(job.id)
        return job

    def get(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def list(self) -> List[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created, reverse=True)

    def cancel(self, job_id: str) -> None:
        job = self._jobs.get(job_id)
        if job and job.state in ("queued", "running"):
            job.cancel_requested = True
            if job.state == "queued":
                job.state, job.stage, job.finished = "cancelled", "已取消", time.time()

    def remove_finished(self) -> None:
        with self._lock:
            for job_id in [j.id for j in self._jobs.values() if j.state in ("done", "failed", "cancelled")]:
                del self._jobs[job_id]

    def busy(self) -> bool:
        return any(j.state == "running" for j in self._jobs.values())

    def _loop(self) -> None:
        while True:
            job_id = self._queue.get()
            job = self._jobs.get(job_id)
            if job is None or job.state != "queued":
                continue
            job.state, job.stage = "running", "准备中"
            set_language(job.lang)
            try:
                job.output = job.run(job)
                job.state, job.stage, job.progress = "done", "已完成", 1.0
            except Exception as exc:  # report every failure to the UI
                if job.cancel_requested:
                    job.state, job.stage, job.message = "cancelled", "已取消", ""
                else:
                    LOGGER.error("任务 %s 失败：%s\n%s", job.id, exc, traceback.format_exc())
                    job.state, job.stage, job.message = "failed", "失败", str(exc)
            finally:
                job.finished = time.time()
