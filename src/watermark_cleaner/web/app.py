from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import aiofiles
import cv2
import numpy as np
from fastapi import (
    BackgroundTasks,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
)
from fastapi.responses import FileResponse, HTMLResponse, Response

from ..backends import BackendFactory, ensure_backend
from ..detector import detect_static_watermark, encode_preview_image
from ..processor import WatermarkRemovalPipeline
from ..session import SessionManager


app = FastAPI(
    title="Watermark Cleaner",
    description="Template-free automatic video watermark removal with preview.",
    version="0.3.0",
)

TEMPLATE_DIR = Path(__file__).with_name("templates")
INDEX_HTML = TEMPLATE_DIR / "index.html"

SESSION_MANAGER = SessionManager()


def _safe_filename(filename: str | None, fallback: str) -> str:
    if not filename:
        return fallback
    return Path(filename).name


async def _save_upload(file: UploadFile, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    async with aiofiles.open(destination, "wb") as buffer:
        while True:
            chunk = await file.read(1 << 20)
            if not chunk:
                break
            await buffer.write(chunk)
    await file.close()


def _resize_for_preview(image: np.ndarray, max_width: int = 960) -> np.ndarray:
    height, width = image.shape[:2]
    if width <= max_width:
        return image
    scale = max_width / float(width)
    new_size = (int(width * scale), int(height * scale))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def _overlay_mask(frame: np.ndarray, mask: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
    overlay = frame.copy()
    tint = np.zeros_like(frame)
    tint[:, :, 2] = cv2.GaussianBlur(mask, (7, 7), 0)
    overlay = cv2.addWeighted(overlay, 1.0, tint, 0.35, 0.0)
    x, y, w, h = bbox
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (76, 201, 91), 2)
    return overlay


def _data_url(encoded: str, ext: str = ".jpg") -> str:
    mime = "image/jpeg"
    if ext == ".png":
        mime = "image/png"
    return f"data:{mime};base64,{encoded}"


def _video_metadata(video_path: Path) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("Unable to open video for metadata inspection.")
    metadata = {
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0,
        "fps": float(cap.get(cv2.CAP_PROP_FPS)) or 0.0,
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0,
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0,
    }
    cap.release()
    return metadata


def _first_frame(video_path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("无法读取视频首帧。")
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError("视频为空或损坏，无法获取首帧。")
    return frame


def _parse_selected(raw: str | None) -> List[str]:
    if not raw:
        return []
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return [str(item) for item in data if isinstance(item, str)]
    except json.JSONDecodeError:
        pass
    return [item for item in str(raw).split(",") if item]


def _lookup_candidates(metadata: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {c["id"]: c for c in metadata.get("candidates", [])}


def _combine_candidate_masks(session_dir: Path, candidates: Dict[str, Dict[str, Any]], candidate_ids: List[str]) -> np.ndarray | None:
    combined: np.ndarray | None = None
    for cid in candidate_ids:
        info = candidates.get(cid)
        if not info:
            continue
        mask_path = session_dir / info["mask"]
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        mask_bin = np.where(mask > 0, 255, 0).astype(np.uint8)
        if combined is None:
            combined = np.zeros_like(mask_bin)
        combined = cv2.bitwise_or(combined, mask_bin)
    return combined


def _store_combined_mask(session_dir: Path, combined: np.ndarray) -> Path:
    path = session_dir / "combined_mask.png"
    cv2.imwrite(str(path), combined)
    return path


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=500, detail="index.html template missing.")
    return INDEX_HTML.read_text(encoding="utf-8")


@app.post("/analyze")
async def analyze_video(video: UploadFile = File(...)) -> Dict[str, Any]:
    session = SESSION_MANAGER.create()
    filename = _safe_filename(video.filename, "input_video.mp4")
    session.video_path = session.directory / filename
    await _save_upload(video, session.video_path)

    try:
        detection = detect_static_watermark(session.video_path)
    except Exception as exc:  # pragma: no cover - runtime protection
        SESSION_MANAGER.cleanup(session.session_id)
        raise HTTPException(status_code=400, detail=f"自动检测水印失败：{exc}") from exc

    if not detection.candidates:
        SESSION_MANAGER.cleanup(session.session_id)
        raise HTTPException(status_code=400, detail="未能找到可疑的水印区域。")

    metadata = _video_metadata(session.video_path)
    metadata.update(
        {
            "created_at": datetime.utcnow().isoformat() + "Z",
            "video_filename": filename,
            "candidates": [],
            "default_selection": [],
        }
    )

    frame0 = _first_frame(session.video_path)

    candidates_payload: List[Dict[str, Any]] = []
    for index, cand in enumerate(sorted(detection.candidates, key=lambda c: c.score, reverse=True)):
        mask_filename = f"candidate_{cand.id}.png"
        mask_path = session.directory / mask_filename
        cv2.imwrite(str(mask_path), cand.mask)

        candidate_meta = {
            "id": cand.id,
            "bbox": {"x": cand.bbox[0], "y": cand.bbox[1], "w": cand.bbox[2], "h": cand.bbox[3]},
            "area": cand.area,
            "score": cand.score,
            "mask": mask_filename,
        }
        metadata["candidates"].append(candidate_meta)

        overlay = _overlay_mask(frame0.copy(), cand.mask, cand.bbox)
        preview_b64 = encode_preview_image(_resize_for_preview(overlay, 360))
        candidates_payload.append(
            {
                "id": cand.id,
                "bbox": candidate_meta["bbox"],
                "area": cand.area,
                "score": round(cand.score, 4),
                "preview": _data_url(preview_b64),
                "selected": index == 0,
            }
        )
        if index == 0:
            metadata["default_selection"] = [cand.id]

    heatmap_preview = _data_url(
        encode_preview_image(_resize_for_preview(detection.heatmap, 360))
    )

    frame_preview = _data_url(encode_preview_image(_resize_for_preview(frame0, 480)))

    session.save_metadata(metadata)

    return {
        "session_id": session.session_id,
        "metadata": metadata,
        "heatmap": heatmap_preview,
        "frame": frame_preview,
        "candidates": candidates_payload,
    }


@app.get("/session/{session_id}/frame/{frame_index}")
async def fetch_frame(
    session_id: str,
    frame_index: int,
    overlay: bool = Query(False, description="Overlay detected watermark mask."),
    max_width: int = Query(640, description="Resize width for preview; <=0 to keep original."),
    selected: str | None = Query(None, description="Comma separated candidate ids."),
) -> Response:
    session = SESSION_MANAGER.load(session_id)
    metadata = session.load_metadata()
    frame_count = int(metadata.get("frame_count", 0))
    if frame_count and not (0 <= frame_index < frame_count):
        raise HTTPException(status_code=404, detail="帧索引超出范围。")

    cap = cv2.VideoCapture(str(session.video_path))
    if not cap.isOpened():
        raise HTTPException(status_code=500, detail="无法打开视频。")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise HTTPException(status_code=404, detail="指定帧不存在。")

    if overlay:
        candidate_ids = _parse_selected(selected)
        candidate_lookup = _lookup_candidates(metadata)
        combined = _combine_candidate_masks(session.directory, candidate_lookup, candidate_ids)
        if combined is not None:
            union_bbox = (
                0,
                0,
                combined.shape[1],
                combined.shape[0],
            )
            frame = _overlay_mask(frame, combined, union_bbox)

    if max_width > 0:
        frame = _resize_for_preview(frame, max_width=max_width)

    success, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not success:
        raise HTTPException(status_code=500, detail="无法编码预览帧。")
    return Response(content=buffer.tobytes(), media_type="image/jpeg")


@app.post("/preview")
async def preview_processed_frame(
    session_id: str = Form(...),
    frame_index: int = Form(0),
    dilate: int = Form(2),
    feather: int = Form(3),
    radius: float = Form(3.0),
    inpaint_method: str = Form("telea"),
    max_width: int = Form(960),
    backend: str = Form("opencv"),
    selected: str = Form(...),
) -> Response:
    session = SESSION_MANAGER.load(session_id)
    metadata = session.load_metadata()
    frame_count = int(metadata.get("frame_count", 0))
    if frame_count and not (0 <= frame_index < frame_count):
        raise HTTPException(status_code=404, detail="帧索引超出范围。")

    candidate_ids = _parse_selected(selected)
    if not candidate_ids:
        raise HTTPException(status_code=400, detail="请至少选择一个候选区域。")

    candidate_lookup = _lookup_candidates(metadata)
    combined = _combine_candidate_masks(session.directory, candidate_lookup, candidate_ids)
    if combined is None:
        raise HTTPException(status_code=400, detail="所选候选区域的遮罩文件缺失。")

    try:
        backend_name = ensure_backend(backend)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    factory = BackendFactory(
        backend_name=backend_name,
        dilate=dilate,
        feather=feather,
    )
    mask_bundle = factory.build_mask(combined)
    try:
        backend_impl = factory.create_backend()
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    cap = cv2.VideoCapture(str(session.video_path))
    if not cap.isOpened():
        raise HTTPException(status_code=500, detail="无法打开视频。")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise HTTPException(status_code=404, detail="指定帧不可用。")

    try:
        cleaned = backend_impl.process_frame(frame, mask_bundle, radius, inpaint_method)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if max_width > 0:
        cleaned = _resize_for_preview(cleaned, max_width=max_width)

    success, buffer = cv2.imencode(".jpg", cleaned, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not success:
        raise HTTPException(status_code=500, detail="无法编码去水印预览。")
    return Response(content=buffer.tobytes(), media_type="image/jpeg")


@app.post("/process")
async def process_video(
    background: BackgroundTasks,
    session_id: str = Form(...),
    dilate: int = Form(2),
    feather: int = Form(3),
    radius: float = Form(3.0),
    detect_every: int = Form(5),
    threshold: float = Form(0.65),
    search_expansion: int = Form(16),
    mask_threshold: int = Form(235),
    invert_mask: bool = Form(False),
    inpaint_method: str = Form("telea"),
    backend: str = Form("opencv"),
    selected: str = Form(...),
) -> FileResponse:
    session = SESSION_MANAGER.load(session_id)
    metadata = session.load_metadata()

    candidate_ids = _parse_selected(selected)
    if not candidate_ids:
        raise HTTPException(status_code=400, detail="请至少选择一个候选区域。")

    candidate_lookup = _lookup_candidates(metadata)
    combined = _combine_candidate_masks(session.directory, candidate_lookup, candidate_ids)
    if combined is None:
        raise HTTPException(status_code=400, detail="所选候选区域的遮罩文件缺失。")

    combined_path = _store_combined_mask(session.directory, combined)
    session.mask_path = combined_path

    output_path = session.directory / f"{Path(metadata.get('video_filename', 'output')).stem}_cleaned.mp4"

    try:
        backend_name = ensure_backend(backend)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    pipeline = WatermarkRemovalPipeline(
        input_video=session.video_path,
        template_path=None,
        output_path=output_path,
        mask_path=None,
        invert_mask=invert_mask,
        mask_threshold=mask_threshold,
        dilate_iterations=dilate,
        feather=feather,
        frame_mask=combined,
        match_threshold=threshold,
        search_expansion=search_expansion,
        detection_interval=detect_every,
        inpaint_radius=radius,
        inpaint_method=inpaint_method,
        progress=False,
        backend=backend_name,
    )

    loop = asyncio.get_running_loop()
    try:
        await loop.run_in_executor(None, pipeline.run)
    except Exception as exc:  # pragma: no cover - pipeline protection
        raise HTTPException(status_code=500, detail=f"处理失败：{exc}") from exc

    background.add_task(SESSION_MANAGER.cleanup, session.session_id)

    media_type = "video/mp4" if output_path.suffix.lower() == ".mp4" else "application/octet-stream"
    return FileResponse(
        path=output_path,
        media_type=media_type,
        filename=output_path.name,
        background=background,
    )
