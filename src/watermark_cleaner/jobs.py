"""Background removal queue with a configurable worker count and one GPU slot."""

from __future__ import annotations

import logging
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .i18n import get_language, set_language, tr

LOGGER = logging.getLogger(__name__)


class QueueFull(Exception):
    pass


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
    owner: str | None = None
    gpu: bool = False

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
    def __init__(self, workers=1, waiting_limit=None) -> None:
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.Condition()
        self._workers = workers
        self._waiting_limit = waiting_limit
        for index in range(workers):
            threading.Thread(target=self._loop, name=f"wmc-jobs-{index}", daemon=True).start()

    def submit(self, title: str, run: Callable[[Job], Path], *, owner=None, gpu=False) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], title=title, run=run, owner=owner, gpu=gpu)
        with self._lock:
            active = [j for j in self._jobs.values() if j.state in ("queued", "running")]
            if owner is not None and any(j.owner == owner for j in active):
                raise QueueFull(tr("你已有一个未完成的任务。"))
            if self._waiting_limit is not None:
                running = [j for j in active if j.state == "running"]
                slots = self._workers - len(running)
                gpu_busy = any(j.gpu for j in running)
                waiting = 0
                for pending in [j for j in active if j.state == "queued"] + [job]:
                    if slots and not (gpu_busy and pending.gpu):
                        slots -= 1
                        gpu_busy |= pending.gpu
                    else:
                        waiting += 1
                if waiting > self._waiting_limit:
                    raise QueueFull(tr("等待队列已满，请稍后再试。"))
            self._jobs[job.id] = job
            self._lock.notify_all()
        return job

    def get(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def list(self) -> List[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created, reverse=True)

    def cancel(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job and job.state in ("queued", "running"):
                job.cancel_requested = True
                if job.state == "queued":
                    job.state, job.stage, job.finished = "cancelled", "已取消", time.time()
                self._lock.notify_all()

    def remove_finished(self, owner=None) -> None:
        with self._lock:
            for job_id in [j.id for j in self._jobs.values()
                           if j.state in ("done", "failed", "cancelled") and (owner is None or j.owner == owner)]:
                del self._jobs[job_id]

    def busy(self) -> bool:
        with self._lock:
            return any(j.state == "running" for j in self._jobs.values())

    def _next_job(self):
        gpu_busy = any(j.gpu and j.state == "running" for j in self._jobs.values())
        return next((j for j in self._jobs.values() if j.state == "queued" and not (gpu_busy and j.gpu)), None)

    def _loop(self) -> None:
        while True:
            with self._lock:
                job = self._lock.wait_for(self._next_job)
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
                with self._lock:
                    job.finished = time.time()
                    self._lock.notify_all()
