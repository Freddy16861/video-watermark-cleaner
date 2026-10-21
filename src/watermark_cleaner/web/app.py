"""FastAPI web app: upload → detect / select watermark → preview → background removal job."""

from __future__ import annotations

import asyncio
import logging
import re
import uuid
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiofiles
import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import __version__, paths
from ..detector import detect_static_watermark
from ..engines import DEFAULT_ENGINE, ENGINES, describe_engines
from ..jobs import JobManager
from ..masking import MaskTrack
from ..pipeline import preview_frame, remove_watermark
from ..session import SessionManager
from ..tracking import Prompt, SamTracker, sharpen_candidates
from ..tracking import unavailable_reason as sam_unavailable_reason
from ..video_io import probe, read_frame
from ..workflow import EnginePool, build_track

LOGGER = logging.getLogger(__name__)

WEB_DIR = Path(__file__).parent
OUTPUT_DIR = paths.PROJECT_ROOT / "output"
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".flv", ".ts"}

app = FastAPI(title="Watermark Cleaner", version=__version__)
app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")

SESSIONS = SessionManager()
JOBS = JobManager()
ENGINE_POOL = EnginePool()
SAM_LOCK = asyncio.Lock()


# -- helpers --------------------------------------------------------------------------

def _session(session_id: str):
    try:
        return SESSIONS.load(session_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _jpeg(image: np.ndarray, quality: int = 88) -> Response:
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise HTTPException(status_code=500, detail="无法编码图片。")
    return Response(content=buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


def _resize(image: np.ndarray, width: int) -> np.ndarray:
    h, w = image.shape[:2]
    if width <= 0 or w <= width:
        return image
    return cv2.resize(image, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)


def _tint(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Overlay a mask as translucent green with a crisp outline."""
    out = frame.copy()
    sel = mask > 0
    green = np.array([71, 160, 32], np.float32)
    out[sel] = (out[sel].astype(np.float32) * 0.45 + green * 0.55).astype(np.uint8)
    contours, _ = cv2.findContours(sel.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (173, 255, 120), max(1, frame.shape[1] // 640))
    return out


def _object_payload(obj: Dict[str, Any]) -> Dict[str, Any]:
    keys = ("id", "kind", "label", "bbox", "area", "score", "track", "prompt", "refined")
    return {k: obj.get(k) for k in keys}


def _engine_options(name: str, settings: "Settings") -> Dict[str, Any]:
    if name == "minimax":
        return {"steps": settings.minimax_steps}
    if name == "opencv":
        return {"method": settings.opencv_method}
    return {}


async def _in_thread(func, *args, **kwargs):
    return await asyncio.get_running_loop().run_in_executor(None, partial(func, *args, **kwargs))


def _safe_stem(name: str) -> str:
    stem = re.sub(r'[\\/:*?"<>|\s]+', "_", Path(name).stem).strip("._") or "video"
    return stem[:80]


# -- request models -------------------------------------------------------------------

class Settings(BaseModel):
    dilate: int = Field(3, ge=0, le=40)
    feather: int = Field(3, ge=0, le=40)
    crf: int = Field(16, ge=0, le=40)
    minimax_steps: int = Field(6, ge=1, le=50)
    opencv_method: str = "telea"


class SegmentRequest(BaseModel):
    frame_index: int = 0
    points: List[List[float]] = []       # [x, y, 1|0] in video pixels
    box: Optional[List[float]] = None    # [x0, y0, x1, y1] in video pixels
    track: bool = False


class ObjectPatch(BaseModel):
    track: Optional[bool] = None


class PreviewRequest(BaseModel):
    object_ids: List[str]
    frame_index: int = 0
    engine: str = DEFAULT_ENGINE
    settings: Settings = Settings()


class JobRequest(BaseModel):
    session_id: str
    object_ids: List[str]
    engine: str = DEFAULT_ENGINE
    settings: Settings = Settings()


# -- pages & status -------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    html = (WEB_DIR / "templates" / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(html.replace("{{VERSION}}", __version__))


@app.get("/api/status")
async def status() -> Dict[str, Any]:
    gpu = None
    try:
        import torch

        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return {
        "version": __version__,
        "gpu": gpu,
        "engines": describe_engines(),
        "default_engine": DEFAULT_ENGINE,
        "sam": {"unavailable": sam_unavailable_reason()},
        "output_dir": str(OUTPUT_DIR),
        "busy": JOBS.busy(),
    }


# -- sessions ---------------------------------------------------------------------------

@app.post("/api/sessions")
async def create_session(video: UploadFile = File(...)) -> Dict[str, Any]:
    original = Path(video.filename or "video.mp4").name
    suffix = Path(original).suffix.lower()
    if suffix not in VIDEO_SUFFIXES:
        raise HTTPException(status_code=400, detail=f"不支持的文件类型 {suffix or '(无扩展名)'}，请上传视频文件。")
    session = SESSIONS.create()
    target = session.directory / f"input{suffix}"
    async with aiofiles.open(target, "wb") as fh:
        while chunk := await video.read(1 << 20):
            await fh.write(chunk)
    try:
        info = probe(target)
        if info.frame_count <= 0 or info.width <= 0:
            raise RuntimeError("视频没有可读取的画面。")
    except Exception as exc:
        SESSIONS.cleanup(session.session_id)
        raise HTTPException(status_code=400, detail=f"无法读取这个视频：{exc}") from exc
    meta = {
        "video_filename": target.name,
        "original_name": original,
        "info": {"width": info.width, "height": info.height, "fps": info.fps, "frame_count": info.frame_count},
        "objects": [],
    }
    session.save_metadata(meta)
    return {"session_id": session.session_id, **meta}


@app.post("/api/sessions/{session_id}/detect")
async def detect(session_id: str) -> Dict[str, Any]:
    session = _session(session_id)
    try:
        result = await _in_thread(detect_static_watermark, session.video_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"自动检测失败：{exc}") from exc
    sam_used = False
    if sam_unavailable_reason() is None:
        async with SAM_LOCK:
            try:
                await _in_thread(sharpen_candidates, result)
                sam_used = True
            except Exception as exc:  # detection still usable without SAM
                LOGGER.warning("SAM 精修失败：%s", exc)

    meta = session.load_metadata()
    for obj in [o for o in meta.get("objects", []) if o.get("kind") == "auto"]:
        session.remove_object(obj["id"])
    added = []
    info = meta.get("info", {})
    max_area = 0.12 * info.get("width", 1) * info.get("height", 1)  # no watermark covers this much
    plausible = [c for c in result.candidates if c.area <= max_area]
    for n, cand in enumerate(plausible[:12], 1):
        entry = {
            "id": cand.id[:16], "kind": "auto", "label": f"自动候选 {n}",
            "bbox": list(cand.bbox), "area": cand.area, "score": round(cand.score, 4),
            "track": False, "prompt": None, "refined": cand.refined,
        }
        added.append(_object_payload(session.add_object(entry, cand.mask)))
    return {"objects": added, "sam_used": sam_used}


@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str) -> Dict[str, Any]:
    session = _session(session_id)
    meta = session.load_metadata()
    return {"session_id": session_id, "info": meta.get("info"), "original_name": meta.get("original_name"),
            "objects": [_object_payload(o) for o in meta.get("objects", [])]}


@app.get("/api/sessions/{session_id}/frame/{frame_index}")
async def frame_image(session_id: str, frame_index: int, width: int = Query(960),
                      objects: str = Query("", description="逗号分隔的水印区域编号，叠加显示")) -> Response:
    session = _session(session_id)
    try:
        frame = await _in_thread(read_frame, session.video_path, max(0, frame_index))
    except RuntimeError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    ids = [i for i in objects.split(",") if i]
    if ids:
        mask = np.zeros(frame.shape[:2], np.uint8)
        for object_id in ids:
            try:
                mask = np.maximum(mask, session.load_mask(object_id))
            except KeyError:
                continue
        frame = _tint(frame, mask)
    return _jpeg(_resize(frame, width))


@app.post("/api/sessions/{session_id}/objects")
async def add_object(session_id: str, req: SegmentRequest) -> Dict[str, Any]:
    session = _session(session_id)
    reason = sam_unavailable_reason()
    if reason:
        raise HTTPException(status_code=400, detail=f"无法使用框选/点选：{reason}")
    if not req.points and not req.box:
        raise HTTPException(status_code=400, detail="请在画面上点一下或拖一个框。")
    prompt = Prompt(frame_index=req.frame_index,
                    points=[(p[0], p[1], bool(p[2]) if len(p) > 2 else True) for p in req.points],
                    box=tuple(req.box) if req.box else None)
    frame = await _in_thread(read_frame, session.video_path, max(0, req.frame_index))
    async with SAM_LOCK:
        try:
            tracker = await _in_thread(SamTracker.shared)
            mask = await _in_thread(tracker.segment, frame, prompt)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"分割失败：{exc}") from exc
    if not (mask > 0).any():
        raise HTTPException(status_code=422, detail="这个位置没有分割出物体，换个位置或改用拖框试试。")
    x, y, w, h = cv2.boundingRect((mask > 0).astype(np.uint8))
    manual = sum(1 for o in session.objects() if o.get("kind") == "manual") + 1
    entry = {
        "id": uuid.uuid4().hex[:16], "kind": "manual", "label": f"手动选区 {manual}",
        "bbox": [int(x), int(y), int(w), int(h)], "area": int((mask > 0).sum()), "score": None,
        "track": req.track, "refined": True,
        "prompt": {"frame_index": req.frame_index, "points": [list(p) for p in prompt.points],
                   "box": list(prompt.box) if prompt.box else None},
    }
    return _object_payload(session.add_object(entry, mask))


@app.patch("/api/sessions/{session_id}/objects/{object_id}")
async def patch_object(session_id: str, object_id: str, req: ObjectPatch) -> Dict[str, Any]:
    session = _session(session_id)
    changes = {k: v for k, v in req.model_dump().items() if v is not None}
    try:
        return _object_payload(session.update_object(object_id, **changes))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="水印区域不存在。") from exc


@app.delete("/api/sessions/{session_id}/objects/{object_id}")
async def delete_object(session_id: str, object_id: str) -> Dict[str, Any]:
    session = _session(session_id)
    try:
        session.remove_object(object_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="水印区域不存在。") from exc
    return {"ok": True}


@app.post("/api/sessions/{session_id}/preview")
async def preview(session_id: str, req: PreviewRequest) -> Response:
    session = _session(session_id)
    if req.engine not in ENGINES:
        raise HTTPException(status_code=400, detail=f"未知引擎：{req.engine}")
    objects = {o["id"]: o for o in session.objects()}
    ids = [i for i in req.object_ids if i in objects]
    if not ids:
        raise HTTPException(status_code=400, detail="请至少选择一个水印区域。")
    # Preview a single frame: every selected mask as drawn on its own frame (no tracking).
    mask = np.zeros((1, 1), np.uint8)
    for object_id in ids:
        m = session.load_mask(object_id)
        mask = m if mask.shape != m.shape else np.maximum(mask, m)
    track = MaskTrack.from_static(mask)

    lock = ENGINE_POOL.lock(req.engine)
    if not lock.acquire(timeout=0.5):
        raise HTTPException(status_code=409, detail="这个引擎正在处理任务，等任务结束后再预览，或换一个引擎。")
    try:
        engine = await _in_thread(ENGINE_POOL.get, req.engine, **_engine_options(req.engine, req.settings))
        _, cleaned = await _in_thread(preview_frame, session.video_path, track, engine, req.frame_index,
                                      req.settings.dilate, req.settings.feather)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"预览失败：{exc}") from exc
    finally:
        lock.release()
    return _jpeg(cleaned, 92)


# -- jobs -------------------------------------------------------------------------------

@app.post("/api/jobs")
async def create_job(req: JobRequest) -> Dict[str, Any]:
    session = _session(req.session_id)
    if req.engine not in ENGINES:
        raise HTTPException(status_code=400, detail=f"未知引擎：{req.engine}")
    reason = ENGINES[req.engine].availability()
    if reason:
        raise HTTPException(status_code=400, detail=f"{ENGINES[req.engine].label} 不可用：{reason}")
    if not [o for o in session.objects() if o["id"] in req.object_ids]:
        raise HTTPException(status_code=400, detail="请至少选择一个水印区域。")
    meta = session.load_metadata()
    original = meta.get("original_name", "video.mp4")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / f"{_safe_stem(original)}_去水印_{uuid.uuid4().hex[:6]}.mp4"
    settings, engine_name, object_ids = req.settings, req.engine, list(req.object_ids)

    def run(job) -> Path:
        def mask_progress(label: str, value: float) -> None:
            job.update(label, value)

        job.update("准备遮罩", 0)
        track = build_track(session, object_ids, progress=mask_progress, cancelled=job.cancelled)
        if any(o.get("track") for o in session.objects() if o["id"] in object_ids):
            SamTracker.release()
        job.update("加载模型", 0)
        lock = ENGINE_POOL.lock(engine_name)
        with lock:
            engine = ENGINE_POOL.get(engine_name, **_engine_options(engine_name, settings))
            job.update("去除水印", 0)
            return remove_watermark(
                session.video_path, output, track, engine,
                dilate_px=settings.dilate, feather_px=settings.feather, crf=settings.crf,
                progress=lambda done, total: job.update(None, done / max(total, 1)),
                cancelled=job.cancelled,
            )

    job = JOBS.submit(original, run)
    return job.to_dict()


@app.get("/api/jobs")
async def list_jobs() -> List[Dict[str, Any]]:
    return [j.to_dict() for j in JOBS.list()]


@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str) -> Dict[str, Any]:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="任务不存在。")
    JOBS.cancel(job_id)
    return job.to_dict()


@app.delete("/api/jobs")
async def clear_finished_jobs() -> Dict[str, Any]:
    JOBS.remove_finished()
    return {"ok": True}


@app.get("/api/jobs/{job_id}/download")
async def download(job_id: str, inline: bool = False) -> FileResponse:
    job = JOBS.get(job_id)
    if job is None or job.state != "done" or job.output is None or not job.output.exists():
        raise HTTPException(status_code=404, detail="成品不存在。")
    return FileResponse(job.output, media_type="video/mp4",
                        filename=None if inline else job.output.name,
                        content_disposition_type="inline" if inline else "attachment")


@app.post("/api/jobs/{job_id}/reveal")
async def reveal(job_id: str) -> Dict[str, Any]:
    """Open the output folder in Explorer with the file selected (local tool convenience)."""
    import subprocess
    import sys

    job = JOBS.get(job_id)
    if job is None or job.output is None or not job.output.exists():
        raise HTTPException(status_code=404, detail="成品不存在。")
    if sys.platform == "win32":
        subprocess.Popen(["explorer", "/select,", str(job.output)])
    return {"path": str(job.output)}


@app.exception_handler(Exception)
async def unhandled(_request, exc: Exception) -> JSONResponse:
    LOGGER.exception("未处理的错误：%s", exc)
    return JSONResponse(status_code=500, content={"detail": f"服务出错：{exc}"})
