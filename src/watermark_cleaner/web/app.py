"""FastAPI web app: upload → detect / select watermark → preview → background removal job.

Handles videos, still images, PDFs and Word documents in one session model: a video frame,
the image or a rendered page is the "frame" the user selects on; documents additionally
list watermark objects ("struct") that are deleted from the file instead of inpainted.
"""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import logging
import mimetypes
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

from .. import __version__, components, licensing, paths
from ..detector import detect_static_watermark
from ..engines import DEFAULT_DOCUMENT_ENGINE, DEFAULT_ENGINE, DEFAULT_IMAGE_ENGINE, ENGINES, describe_engines
from ..i18n import get_language, set_language, tr
from ..image_io import read_image, write_image
from ..jobs import JobManager
from ..masking import MaskTrack, solidify
from ..pipeline import clean_still, preview_frame, remove_watermark
from ..session import SessionManager
from ..tracking import Prompt, SamTracker, box_mask, sharpen_candidates
from ..tracking import unavailable_reason as sam_unavailable_reason
from ..documents.docx_doc import DocxDocument, word_convert_to_docx, word_unavailable_reason
from ..documents.pdf_doc import PdfDocument, VIEW_DPI, page_sizes, write_clean_pdf
from ..documents.pdf_doc import unavailable_reason as pdf_unavailable_reason
from ..video_io import probe
from ..still_detect import FlorenceDetector
from ..still_detect import unavailable_reason as detector_unavailable_reason
from ..workflow import (DOCUMENTS, WORD_LEGACY_SUFFIXES, EnginePool, build_track, docx_pages_pdf, docx_replacements,
                        find_on_docx, find_on_image, find_on_pdf, find_on_video, load_still, media_of, raster_pages,
                        render_pdf_file, session_media, shown_at, split_selection, still_mask)

LOGGER = logging.getLogger(__name__)

WEB_DIR = Path(__file__).parent
OUTPUT_DIR = paths.PROJECT_ROOT / "output"

app = FastAPI(title="Fremover", version=__version__)
app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")

SESSIONS = SessionManager()
JOBS = JobManager()
ENGINE_POOL = EnginePool()
SAM_LOCK = asyncio.Lock()
MEDIA_NAMES = {"video": "视频", "image": "图片", "pdf": "PDF", "docx": "Word 文档"}  # message ids, see tr()


@app.middleware("http")
async def ui_language(request, call_next):
    """Messages follow the language the page sends (X-UI-Lang), English by default."""
    set_language(request.headers.get("x-ui-lang") or request.query_params.get("lang"))
    return await call_next(request)


# -- helpers --------------------------------------------------------------------------

async def _require_license() -> None:
    """Refuse to process files when the commercial edition is not licensed (no-op in the
    personal edition). The page opens the license dialog on X-License-Required."""
    if not licensing.is_commercial():
        return
    try:
        await _in_thread(licensing.require_access)
    except licensing.LicenseError as exc:
        raise HTTPException(status_code=403, detail=str(exc), headers={"X-License-Required": exc.code}) from exc


def _session(session_id: str):
    try:
        return SESSIONS.load(session_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _jpeg(image: np.ndarray, quality: int = 88) -> Response:
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise HTTPException(status_code=500, detail=tr("无法编码图片。"))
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
    keys = ("id", "kind", "label", "bbox", "area", "score", "track", "prompt", "refined",
            "detail", "pages", "page", "preselect", "frames")
    return {k: obj.get(k) for k in keys}


def _check_engine(name: str, media: str) -> None:
    if name not in ENGINES:
        raise HTTPException(status_code=400, detail=tr("未知引擎：{name}", name=name))
    cls = ENGINES[name]
    need = "video" if media == "video" else "image"
    if need not in cls.media:
        raise HTTPException(status_code=400, detail=tr("{engine} 不能处理{media}，请换一个引擎。", engine=tr(cls.label), media=tr(MEDIA_NAMES.get(media, media))))
    reason = cls.availability()
    if reason:
        raise HTTPException(status_code=400, detail=tr("{engine} 不可用：{reason}", engine=tr(cls.label), reason=reason))


def _engine_options(name: str, settings: "Settings") -> Dict[str, Any]:
    if name == "minimax":
        return {"steps": settings.minimax_steps}
    if name == "opencv":
        return {"method": settings.opencv_method}
    return {}


async def _in_thread(func, *args, **kwargs):
    # run_in_executor does not carry context: copy it so the worker keeps the request's language
    ctx = contextvars.copy_context()
    return await asyncio.get_running_loop().run_in_executor(None, partial(ctx.run, func, *args, **kwargs))


def _safe_stem(name: str) -> str:
    stem = re.sub(r'[\\/:*?"<>|\s]+', "_", Path(name).stem).strip("._") or "file"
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
        "default_image_engine": DEFAULT_IMAGE_ENGINE,
        "sam": {"unavailable": sam_unavailable_reason()},
        "detector": {"unavailable": detector_unavailable_reason()},
        "default_document_engine": DEFAULT_DOCUMENT_ENGINE,
        "documents": {"pdf": pdf_unavailable_reason(), "word_preview": word_unavailable_reason()},
        "output_dir": str(OUTPUT_DIR),
        "busy": JOBS.busy(),
        "edition": paths.edition(),
    }


# -- license (commercial edition) -------------------------------------------------------

class ActivateRequest(BaseModel):
    code: str = Field(..., max_length=200)


@app.get("/api/license")
async def license_status() -> Dict[str, Any]:
    return await _in_thread(licensing.status)


@app.post("/api/license/activate")
async def license_activate(req: ActivateRequest) -> Dict[str, Any]:
    if not licensing.is_commercial():
        raise HTTPException(status_code=404, detail=tr("这个版本不需要授权。"))
    result = await _in_thread(licensing.client().activate, req.code)
    if result["allowed"]:
        return {"edition": "commercial", **result}
    # a rejected code leaves the current license (e.g. the trial) as it was
    current = await _in_thread(licensing.client().status, False)
    return {"edition": "commercial", **current, "activation_error": result["message"]}


@app.post("/api/license/refresh")
async def license_refresh() -> Dict[str, Any]:
    if not licensing.is_commercial():
        raise HTTPException(status_code=404, detail=tr("这个版本不需要授权。"))
    result = await _in_thread(licensing.client().refresh)
    return {"edition": "commercial", **result}


# -- desktop window -------------------------------------------------------------------------

DESKTOP_SHOW = None   # set by desktop.py: brings its window to the front


@app.post("/api/desktop/show")
async def desktop_show() -> Dict[str, Any]:
    """A second start of Fremover.exe asks the running copy to show its window."""
    if DESKTOP_SHOW is None:
        raise HTTPException(status_code=404, detail="not running as a desktop app")
    DESKTOP_SHOW()
    return {"ok": True}


# -- component packages (导入模型包) -------------------------------------------------------

IMPORT_TASK = components.ImportTask()


class ImportRequest(BaseModel):
    path: str = Field(..., max_length=4096)


@app.get("/api/components")
async def list_components() -> Dict[str, Any]:
    return {"packages": await _in_thread(components.installed), "import": IMPORT_TASK.snapshot()}


@app.post("/api/components/pick")
async def pick_component_file() -> Dict[str, Any]:
    """Open Windows' file dialog on this computer and return the chosen path (None if cancelled)."""
    try:
        return {"path": await _in_thread(components.pick_file)}
    except components.PackageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/components/import")
async def import_components(req: ImportRequest) -> Dict[str, Any]:
    if JOBS.busy():
        raise HTTPException(status_code=409, detail=tr("有去水印任务正在进行，等它完成后再导入组件包。"))
    path = Path(req.path.strip().strip('"'))
    if not path.is_file():
        raise HTTPException(status_code=400, detail=tr("找不到文件：{path}", path=path))
    ctx = contextvars.copy_context()   # keep the page's language for progress and errors

    def run(work) -> None:
        ENGINE_POOL.release_all()   # loaded models would keep the replaced files' old weights
        ctx.run(work)
    try:
        return IMPORT_TASK.start(path, run)
    except components.PackageError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/components/import")
async def import_progress() -> Dict[str, Any]:
    return IMPORT_TASK.snapshot()


@app.post("/api/components/import/cancel")
async def cancel_import() -> Dict[str, Any]:
    IMPORT_TASK.cancel()
    return IMPORT_TASK.snapshot()


# -- sessions ---------------------------------------------------------------------------

@app.post("/api/sessions")
async def create_session(file: UploadFile = File(...)) -> Dict[str, Any]:
    original = Path(file.filename or "file").name
    suffix = Path(original).suffix.lower()
    media = media_of(suffix)
    if media is None:
        raise HTTPException(status_code=400, detail=tr("不支持的文件类型 {suffix}，请上传视频、图片、PDF 或 Word 文档。", suffix=suffix or tr("(无扩展名)")))
    if media == "pdf" and pdf_unavailable_reason():
        raise HTTPException(status_code=400, detail=pdf_unavailable_reason())
    if suffix in WORD_LEGACY_SUFFIXES and word_unavailable_reason():
        raise HTTPException(status_code=400, detail=tr("{suffix} 需要先用 Word 转成 .docx（{reason}），请另存为 .docx 后上传。", suffix=suffix, reason=word_unavailable_reason()))
    session = SESSIONS.create()
    target = session.directory / f"input{suffix}"
    async with aiofiles.open(target, "wb") as fh:
        while chunk := await file.read(1 << 20):
            await fh.write(chunk)
    try:
        if suffix in WORD_LEGACY_SUFFIXES:
            target = await _in_thread(word_convert_to_docx, target, session.directory / "input.docx")
        info = await _in_thread(_probe_media, media, target)
    except Exception as exc:
        SESSIONS.cleanup(session.session_id)
        raise HTTPException(status_code=400, detail=tr("无法读取这个{media}：{error}", media=tr(MEDIA_NAMES[media]), error=exc)) from exc
    meta = {"media": media, "video_filename": target.name, "original_name": original, "info": info, "objects": []}
    session.save_metadata(meta)
    return {"session_id": session.session_id, **meta}


def _probe_media(media: str, path: Path) -> Dict[str, Any]:
    if media == "video":
        info = probe(path)
        if info.frame_count <= 0 or info.width <= 0:
            raise RuntimeError(tr("视频没有可读取的画面。"))
        return {"width": info.width, "height": info.height, "fps": info.fps, "frame_count": info.frame_count}
    if media == "image":
        image, _alpha = read_image(path)
        return {"width": image.shape[1], "height": image.shape[0], "fps": 0, "frame_count": 1}
    if media == "pdf":
        doc = PdfDocument(path)
        try:
            if doc.page_count == 0:
                raise RuntimeError(tr("PDF 没有页面。"))
            pages = [list(doc.page_size(i)) for i in range(doc.page_count)]
            return {"width": pages[0][0], "height": pages[0][1], "fps": 0, "frame_count": doc.page_count,
                    "pages": pages, "scanned": doc.looks_scanned()}
        finally:
            doc.close()
    doc = DocxDocument(path)  # docx: page count is known once Word has rendered it
    doc.close()
    return {"width": 0, "height": 0, "fps": 0, "frame_count": 0, "preview": word_unavailable_reason() is None}


@app.post("/api/sessions/{session_id}/detect")
async def detect(session_id: str) -> Dict[str, Any]:
    session = _session(session_id)
    media = session_media(session)
    if media == "image":
        return await _detect_stills(session, media, [])
    if media in ("pdf", "docx"):
        return await _detect_document(session, media)
    if detector_unavailable_reason() is None:
        found = []
        async with SAM_LOCK:
            try:
                found = await _in_thread(find_on_video, session)
            except Exception:  # the pixel-stability detector below still works
                LOGGER.exception("AI 识别视频水印失败")
        if found:
            for obj in [o for o in session.objects() if o.get("kind") == "auto"]:
                session.remove_object(obj["id"])
            added = [_object_payload(session.add_object(entry, mask)) for entry, mask in found]
            return {"objects": added, "sam_used": True, "info": session.load_metadata().get("info")}
    try:
        result = await _in_thread(detect_static_watermark, session.video_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=tr("自动检测失败：{error}", error=exc)) from exc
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
            "id": cand.id[:16], "kind": "auto", "label": tr("自动候选 {n}", n=n),
            "bbox": list(cand.bbox), "area": cand.area, "score": round(cand.score, 4),
            "track": False, "prompt": None, "refined": cand.refined,
        }
        added.append(_object_payload(session.add_object(entry, cand.mask)))
    return {"objects": added, "sam_used": sam_used, "info": info}


async def _detect_document(session, media: str) -> Dict[str, Any]:
    """List the watermark objects stored in a PDF / Word file (deleted, not inpainted)."""
    def analyze() -> List[Dict[str, Any]]:
        if media == "pdf":
            doc = DOCUMENTS.pdf(session)
            with doc.lock:
                return [{"key": c.key, "label": c.label, "detail": c.detail, "pages": c.pages,
                         "preselect": c.preselect} for c in doc.analyze()]
        doc = DocxDocument(session.video_path)
        try:
            return [{"key": c.id, "label": c.label, "detail": c.detail, "pages": None,
                     "preselect": c.preselect} for c in doc.analyze()]
        finally:
            doc.close()

    try:
        found = await _in_thread(analyze)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=tr("分析文档失败：{error}", error=exc)) from exc
    meta = session.load_metadata()
    info = meta.get("info", {})
    if media == "docx" and info.get("preview"):
        try:
            pdf_path = await _in_thread(docx_pages_pdf, session)
            pages = await _in_thread(_pdf_page_sizes, pdf_path)
            info.update({"width": pages[0][0], "height": pages[0][1], "frame_count": len(pages), "pages": pages})
        except Exception as exc:  # removal still works without Word's rendering
            LOGGER.warning("Word 页面预览失败：%s", exc)
            info.update({"preview": False, "preview_error": str(exc)})
    for obj in [o for o in meta.get("objects", []) if o.get("kind") == "struct"]:
        session.remove_object(obj["id"])
    meta = session.load_metadata()
    meta["info"] = info
    session.save_metadata(meta)
    added = []
    for item in found:
        entry = {"id": hashlib.sha1(item["key"].encode()).hexdigest()[:16], "kind": "struct", "key": item["key"],
                 "label": item["label"], "detail": item["detail"], "pages": item["pages"],
                 "preselect": item["preselect"], "bbox": None, "track": False, "prompt": None}
        added.append(_object_payload(session.add_object(entry)))
    return await _detect_stills(session, media, added)


async def _detect_stills(session, media: str, added: List[Dict[str, Any]]) -> Dict[str, Any]:
    """AI finding of watermarks drawn into pixels: the image, scanned pages, pictures in documents."""
    for obj in [o for o in session.objects() if o.get("kind") in ("auto", "media")]:
        session.remove_object(obj["id"])
    reason = detector_unavailable_reason()
    finder = {"image": find_on_image, "pdf": find_on_pdf, "docx": find_on_docx}[media]
    note = None
    if reason:
        note = tr("图片里的水印无法自动识别：{reason}。可以在画面上框选。", reason=reason)
    else:
        async with SAM_LOCK:
            try:
                found = await _in_thread(finder, session)
            except Exception as exc:  # the document objects found so far are still useful
                LOGGER.exception("自动识别失败")
                found, note = [], tr("自动识别图片里的水印失败：{error}", error=exc)
        for entry, mask in found:
            added.append(_object_payload(session.add_object(entry, mask)))
    return {"objects": added, "sam_used": False, "info": session.load_metadata().get("info"), "note": note}


def _pdf_page_sizes(path: Path) -> List[List[int]]:
    return page_sizes(path, VIEW_DPI)


@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str) -> Dict[str, Any]:
    session = _session(session_id)
    meta = session.load_metadata()
    return {"session_id": session_id, "media": meta.get("media", "video"), "info": meta.get("info"),
            "original_name": meta.get("original_name"),
            "objects": [_object_payload(o) for o in meta.get("objects", [])]}


@app.get("/api/sessions/{session_id}/frame/{frame_index}")
async def frame_image(session_id: str, frame_index: int, width: int = Query(960),
                      objects: str = Query("", description="逗号分隔的水印区域编号，叠加显示")) -> Response:
    session = _session(session_id)
    media = session_media(session)
    index = max(0, frame_index)
    try:
        frame = await _in_thread(load_still, session, index)
    except (RuntimeError, OSError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    ids = [i for i in objects.split(",") if i]
    if ids and media != "docx":
        struct, pixel = split_selection(session, ids)
        if media == "video":
            pixel = [o for o in pixel if shown_at(o, index)]
        mask = await _in_thread(still_mask, session, pixel, index if media == "pdf" else 0, frame.shape[:2])
        if struct and media == "pdf":
            doc = DOCUMENTS.pdf(session)

            def struct_mask() -> np.ndarray:
                with doc.lock:
                    return doc.removal_mask(index, {o["key"] for o in struct})
            removed = await _in_thread(struct_mask)
            if removed.shape == mask.shape:
                mask = np.maximum(mask, removed)
        frame = _tint(frame, mask)
    return _jpeg(_resize(frame, width))


@app.post("/api/sessions/{session_id}/objects")
async def add_object(session_id: str, req: SegmentRequest) -> Dict[str, Any]:
    session = _session(session_id)
    sam_off = sam_unavailable_reason() is not None
    if not req.points and not req.box:
        raise HTTPException(status_code=400, detail=tr("请在画面上点一下或拖一个框。"))
    if sam_off and not req.box:
        raise HTTPException(status_code=400, detail=tr("没有可用的 NVIDIA 显卡时不能点选，请在画面上拖一个框。"))
    media = session_media(session)
    if media == "docx":
        raise HTTPException(status_code=400, detail=tr("Word 文档请在列表里勾选识别出的水印；它们会从文件里直接删除。"))
    page = max(0, req.frame_index) if media == "pdf" else 0
    prompt = Prompt(frame_index=page if media != "video" else req.frame_index,
                    points=[(p[0], p[1], bool(p[2]) if len(p) > 2 else True) for p in req.points],
                    box=tuple(req.box) if req.box else None)
    frame = await _in_thread(load_still, session, page if media != "video" else max(0, req.frame_index))
    if sam_off:  # SAM needs CUDA; without it the dragged box itself is the mask
        mask = box_mask(frame.shape[:2], prompt.box)
    else:
        async with SAM_LOCK:
            try:
                tracker = await _in_thread(SamTracker.shared)
                mask = await _in_thread(tracker.segment, frame, prompt)
            except Exception as exc:
                raise HTTPException(status_code=500, detail=tr("分割失败：{error}", error=exc)) from exc
    if not (mask > 0).any():
        raise HTTPException(status_code=422, detail=tr("这个位置没有分割出物体，换个位置或改用拖框试试。"))
    if media != "video":  # stills: a solid shape inpaints cleaner than a ragged one
        mask = solidify(mask, max(2, min(frame.shape[:2]) // 300))
    x, y, w, h = cv2.boundingRect((mask > 0).astype(np.uint8))
    manual = sum(1 for o in session.objects() if o.get("kind") == "manual") + 1
    entry = {
        "id": uuid.uuid4().hex[:16], "kind": "manual", "label": tr("手动选区 {n}", n=manual),
        "bbox": [int(x), int(y), int(w), int(h)], "area": int((mask > 0).sum()), "score": None,
        "track": req.track and media != "image" and not (sam_off and media == "video"), "refined": not sam_off, "page": page,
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
        raise HTTPException(status_code=404, detail=tr("水印区域不存在。")) from exc


@app.delete("/api/sessions/{session_id}/objects/{object_id}")
async def delete_object(session_id: str, object_id: str) -> Dict[str, Any]:
    session = _session(session_id)
    try:
        session.remove_object(object_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=tr("水印区域不存在。")) from exc
    return {"ok": True}


@app.post("/api/sessions/{session_id}/preview")
async def preview(session_id: str, req: PreviewRequest) -> Response:
    await _require_license()
    session = _session(session_id)
    media = session_media(session)
    struct, pixel = split_selection(session, req.object_ids)
    if not struct and not pixel:
        raise HTTPException(status_code=400, detail=tr("请至少选择一个水印区域。"))
    if media == "video":
        return await _preview_video(session, req, pixel)

    index = max(0, req.frame_index) if media in ("pdf", "docx") else 0
    if media == "docx":
        return await _preview_docx(session, req, index, struct, pixel)
    keys = tuple(sorted(o["key"] for o in struct))
    try:
        frame = await _in_thread(load_still, session, index, keys)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=tr("预览失败：{error}", error=exc)) from exc
    mask = still_mask(session, pixel, index, frame.shape[:2]) if pixel else None
    if mask is None or not (mask > 0).any():
        return _jpeg(frame, 92)
    _check_engine(req.engine, media)
    lock = ENGINE_POOL.lock(req.engine)
    if not lock.acquire(timeout=0.5):
        raise HTTPException(status_code=409, detail=tr("这个引擎正在处理任务，等任务结束后再预览，或换一个引擎。"))
    try:
        engine = await _in_thread(ENGINE_POOL.get, req.engine, **_engine_options(req.engine, req.settings))
        cleaned = await _in_thread(clean_still, frame, mask, engine, req.settings.dilate, req.settings.feather)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=tr("预览失败：{error}", error=exc)) from exc
    finally:
        lock.release()
    return _jpeg(cleaned, 92)


async def _preview_docx(session, req: "PreviewRequest", index: int, struct, pixel) -> Response:
    """Word's rendering of the cleaned document: watermark elements removed, pictures inpainted."""
    keys = [o["key"] for o in struct]
    replacements, variant = None, ""
    try:
        if pixel:
            _check_engine(req.engine, "docx")
            lock = ENGINE_POOL.lock(req.engine)
            if not lock.acquire(timeout=0.5):
                raise HTTPException(status_code=409, detail=tr("这个引擎正在处理任务，等任务结束后再预览，或换一个引擎。"))
            try:
                engine = await _in_thread(ENGINE_POOL.get, req.engine, **_engine_options(req.engine, req.settings))
                replacements = await _in_thread(docx_replacements, session, pixel, lambda image, mask: clean_still(
                    image, mask, engine, req.settings.dilate, req.settings.feather))
            finally:
                lock.release()
            variant = f"{req.engine}|{req.settings.model_dump_json()}|{','.join(sorted(o['id'] for o in pixel))}"
        path = await _in_thread(docx_pages_pdf, session, keys, replacements, variant)
        frame = await _in_thread(render_pdf_file, path, index, VIEW_DPI)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=tr("预览失败：{error}", error=exc)) from exc
    return _jpeg(frame, 92)


async def _preview_video(session, req: "PreviewRequest", pixel: List[Dict[str, Any]]) -> Response:
    _check_engine(req.engine, "video")
    # Preview a single frame: every selected mask shown on it as drawn on its own frame (no tracking).
    pixel = [o for o in pixel if shown_at(o, req.frame_index)]
    if not pixel:  # nothing to remove on this frame
        return _jpeg(await _in_thread(load_still, session, max(0, req.frame_index)), 92)
    mask = np.zeros((1, 1), np.uint8)
    for obj in pixel:
        m = session.load_mask(obj["id"])
        mask = m if mask.shape != m.shape else np.maximum(mask, m)
    track = MaskTrack.from_static(mask)

    lock = ENGINE_POOL.lock(req.engine)
    if not lock.acquire(timeout=0.5):
        raise HTTPException(status_code=409, detail=tr("这个引擎正在处理任务，等任务结束后再预览，或换一个引擎。"))
    try:
        engine = await _in_thread(ENGINE_POOL.get, req.engine, **_engine_options(req.engine, req.settings))
        _, cleaned = await _in_thread(preview_frame, session.video_path, track, engine, req.frame_index,
                                      req.settings.dilate, req.settings.feather)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=tr("预览失败：{error}", error=exc)) from exc
    finally:
        lock.release()
    return _jpeg(cleaned, 92)


# -- jobs -------------------------------------------------------------------------------

@app.post("/api/jobs")
async def create_job(req: JobRequest) -> Dict[str, Any]:
    await _require_license()
    session = _session(req.session_id)
    media = session_media(session)
    struct, pixel = split_selection(session, req.object_ids)
    if not struct and not pixel:
        raise HTTPException(status_code=400, detail=tr("请至少选择一个水印区域。"))
    if pixel:
        _check_engine(req.engine, media)
    meta = session.load_metadata()
    original = meta.get("original_name", "file")
    suffix = Path(original).suffix.lower()
    if media == "video":
        suffix = ".mp4"
    elif media == "docx":
        suffix = ".docx"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / f"{_safe_stem(original)}_{tr('去水印')}_{uuid.uuid4().hex[:6]}{suffix}"
    settings, engine_name, object_ids = req.settings, req.engine, list(req.object_ids)

    def engine_for(job):
        job.update("加载模型", 0)
        return ENGINE_POOL.get(engine_name, **_engine_options(engine_name, settings))

    def run_video(job) -> Path:
        def mask_progress(label: str, value: float) -> None:
            job.update(label, value)

        job.update("准备遮罩", 0)
        FlorenceDetector.release()  # video engines want the memory
        track = build_track(session, object_ids, progress=mask_progress, cancelled=job.cancelled)
        SamTracker.release()  # also loaded by box selection; MiniMax needs nearly all of a 12 GB card
        with ENGINE_POOL.lock(engine_name):
            engine = engine_for(job)
            job.update("去除水印", 0)
            return remove_watermark(
                session.video_path, output, track, engine,
                dilate_px=settings.dilate, feather_px=settings.feather, crf=settings.crf,
                progress=lambda done, total: job.update(None, done / max(total, 1)),
                cancelled=job.cancelled,
            )

    def run_image(job) -> Path:
        image, alpha = read_image(session.video_path)
        mask = still_mask(session, pixel, 0, image.shape[:2])
        with ENGINE_POOL.lock(engine_name):
            engine = engine_for(job)
            job.update("去除水印", 0.2)
            cleaned = clean_still(image, mask, engine, settings.dilate, settings.feather)
        return write_image(output, cleaned, alpha)

    def run_pdf(job) -> Path:
        doc = PdfDocument(session.video_path)  # private copy: the cached one keeps serving the page view
        try:
            keys = {o["key"] for o in struct}
            pages = raster_pages(pixel, doc.page_count) if pixel else []

            def mask_for(index: int, shape) -> np.ndarray:
                return still_mask(session, pixel, index, shape)

            def progress(stage: str, value: float) -> None:
                job.update(stage, value)

            if not pages:
                return write_clean_pdf(doc, output, keys, progress=progress, cancelled=job.cancelled)
            with ENGINE_POOL.lock(engine_name):
                engine = engine_for(job)
                return write_clean_pdf(
                    doc, output, keys, raster_pages=pages, mask_for=mask_for,
                    clean=lambda image, mask: clean_still(image, mask, engine, settings.dilate, settings.feather),
                    progress=progress, cancelled=job.cancelled,
                )
        finally:
            doc.close()

    def run_docx(job) -> Path:
        replacements = None
        if pixel:
            with ENGINE_POOL.lock(engine_name):
                engine = engine_for(job)
                job.update("修补插图里的水印", 0.2)
                replacements = docx_replacements(session, pixel, lambda image, mask: clean_still(
                    image, mask, engine, settings.dilate, settings.feather))
        job.update("删除水印对象", 0.8)
        doc = DocxDocument(session.video_path)
        try:
            return doc.write_clean(output, {o["key"] for o in struct}, replacements)
        finally:
            doc.close()

    runner = {"video": run_video, "image": run_image, "pdf": run_pdf, "docx": run_docx}[media]
    job = JOBS.submit(original, runner)
    return job.to_dict()


@app.get("/api/jobs")
async def list_jobs() -> List[Dict[str, Any]]:
    return [j.to_dict() for j in JOBS.list()]


@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str) -> Dict[str, Any]:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=tr("任务不存在。"))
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
        raise HTTPException(status_code=404, detail=tr("成品不存在。"))
    media_type = mimetypes.guess_type(job.output.name)[0] or "application/octet-stream"
    return FileResponse(job.output, media_type=media_type,
                        filename=None if inline else job.output.name,
                        content_disposition_type="inline" if inline else "attachment")


@app.post("/api/jobs/{job_id}/reveal")
async def reveal(job_id: str) -> Dict[str, Any]:
    """Open the output folder in Explorer with the file selected (local tool convenience)."""
    import subprocess
    import sys

    job = JOBS.get(job_id)
    if job is None or job.output is None or not job.output.exists():
        raise HTTPException(status_code=404, detail=tr("成品不存在。"))
    if sys.platform == "win32":
        subprocess.Popen(["explorer", "/select,", str(job.output)])
    return {"path": str(job.output)}


@app.exception_handler(Exception)
async def unhandled(_request, exc: Exception) -> JSONResponse:
    LOGGER.exception("未处理的错误：%s", exc)
    return JSONResponse(status_code=500, content={"detail": tr("服务出错：{error}", error=exc)})
