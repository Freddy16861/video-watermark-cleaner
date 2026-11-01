"""Crop-and-window watermark removal driver shared by the CLI and the web app.

1. Plan one crop around the union of all watermark masks, with surrounding context,
   sized for the engine (aligned, within its memory budget).
2. Walk the video in overlapping temporal windows; feed each window's crops to the engine.
3. Cross-fade the overlaps, paste results back through a feathered mask, and pipe the
   full frames to ffmpeg (H.264) with the original audio.

Pixels outside the (dilated, feathered) mask are never touched.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .engines import Engine, EngineSpec
from .i18n import tr
from .masking import BBox, MaskTrack, dilate, feather_alpha, union_bbox
from .video_io import H264Writer, iter_frames, probe

LOGGER = logging.getLogger(__name__)

ProgressFn = Callable[[int, int], None]


class Cancelled(RuntimeError):
    pass


@dataclass(frozen=True)
class Region:
    x: int
    y: int
    w: int
    h: int
    work_w: int
    work_h: int

    @property
    def scaled(self) -> bool:
        return (self.w, self.h) != (self.work_w, self.work_h)


def _grow(a0: int, a1: int, limit: int, length: int) -> Tuple[int, int]:
    """Resize [a0, a1) to `length` around its centre, shifted to stay inside [0, limit)."""
    length = min(length, limit)
    extra = length - (a1 - a0)
    a0 -= extra // 2
    a1 = a0 + length
    if a0 < 0:
        a0, a1 = 0, length
    if a1 > limit:
        a0, a1 = limit - length, limit
    return a0, a1


def plan_region(bbox: BBox, frame_w: int, frame_h: int, spec: EngineSpec, dilate_px: int = 0) -> Region:
    x, y, w, h = bbox
    pad = dilate_px + int(np.clip(0.6 * max(w, h), 24, 160))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(frame_w, x + w + pad), min(frame_h, y + h + pad)
    x0, x1 = _grow(x0, x1, frame_w, max(x1 - x0, spec.min_side))
    y0, y1 = _grow(y0, y1, frame_h, max(y1 - y0, spec.min_side))
    cw, ch = x1 - x0, y1 - y0

    scale = 1.0
    if cw * ch > spec.max_area:
        scale = math.sqrt(spec.max_area / (cw * ch))
    elif min(cw, ch) < spec.min_side:  # frame itself is smaller than the engine likes
        scale = spec.min_side / min(cw, ch)

    a = spec.align
    if scale == 1.0 and a > 1:
        # Prefer growing the crop to an aligned size over resampling it.
        tw, th = math.ceil(cw / a) * a, math.ceil(ch / a) * a
        if tw <= frame_w and th <= frame_h:
            x0, x1 = _grow(x0, x1, frame_w, tw)
            y0, y1 = _grow(y0, y1, frame_h, th)
            return Region(x0, y0, tw, th, tw, th)
    work_w = max(a, int(round(cw * scale / a)) * a)
    work_h = max(a, int(round(ch * scale / a)) * a)
    return Region(x0, y0, cw, ch, work_w, work_h)


def plan_regions(track: MaskTrack, frame_w: int, frame_h: int, spec: EngineSpec, dilate_px: int = 0) -> List[Region]:
    """One crop per separate watermark; crops that would overlap are merged into one."""
    boxes = track.regions()
    if not boxes:
        raise ValueError(tr("遮罩为空：没有需要去除的区域。"))
    while True:
        regions = [plan_region(b, frame_w, frame_h, spec, dilate_px) for b in boxes]
        merged = False
        for i in range(len(regions)):
            for j in range(i + 1, len(regions)):
                a, b = regions[i], regions[j]
                if a.x < b.x + b.w and b.x < a.x + a.w and a.y < b.y + b.h and b.y < a.y + a.h:
                    boxes[i] = union_bbox(boxes[i], boxes[j])
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
        if not merged:
            return regions


def _to_work(img: np.ndarray, region: Region, interpolation: int) -> np.ndarray:
    if not region.scaled:
        return img
    return cv2.resize(img, (region.work_w, region.work_h), interpolation=interpolation)


def _from_work(img: np.ndarray, region: Region) -> np.ndarray:
    if not region.scaled:
        return img
    return cv2.resize(img, (region.w, region.h), interpolation=cv2.INTER_CUBIC)


def _crop(img: np.ndarray, region: Region) -> np.ndarray:
    return img[region.y:region.y + region.h, region.x:region.x + region.w]


def _run_window(engine: Engine, region: Region, frames: List[np.ndarray], masks: List[np.ndarray]) -> List[np.ndarray]:
    """Inpaint one window. Returns BGR crops at crop size (not work size)."""
    down = cv2.INTER_AREA if region.work_w < region.w else cv2.INTER_CUBIC
    rgb = np.stack([_to_work(cv2.cvtColor(_crop(f, region), cv2.COLOR_BGR2RGB), region, down) for f in frames])
    work_masks = np.stack([_to_work(m, region, cv2.INTER_NEAREST) > 0 for m in masks])
    if not work_masks.any():
        return [_crop(f, region).copy() for f in frames]
    try:
        out = engine.inpaint(rgb, work_masks)
    except Exception as exc:
        if type(exc).__name__ == "OutOfMemoryError":
            raise RuntimeError(
                tr("显存不足（处理区域 {w}x{h}，{frames} 帧）。可换用 ProPainter 引擎，或减小遮罩范围后重试。",
                   w=region.work_w, h=region.work_h, frames=len(frames))
            ) from exc
        raise
    return [_from_work(cv2.cvtColor(o, cv2.COLOR_RGB2BGR), region) for o in out]


def _composite(frame: np.ndarray, crop_out: np.ndarray, mask_crop: np.ndarray, region: Region, feather_px: int) -> None:
    """Blend `crop_out` into `frame` (in place) through the feathered mask."""
    alpha = feather_alpha(mask_crop, feather_px)[..., None]
    target = _crop(frame, region)
    blended = target.astype(np.float32) * (1 - alpha) + crop_out.astype(np.float32) * alpha
    target[:] = np.clip(blended + 0.5, 0, 255).astype(np.uint8)


def _ramp(length: int, overlap: int, fade_in: bool, fade_out: bool) -> np.ndarray:
    w = np.ones(length, np.float32)
    for j in range(min(overlap, length)):
        v = (j + 1) / (overlap + 1)
        if fade_in:
            w[j] = min(w[j], v)
        if fade_out:
            w[length - 1 - j] = min(w[length - 1 - j], v)
    return w


def process_clip(
    frames_iter,
    track: MaskTrack,
    engine: Engine,
    frame_w: int,
    frame_h: int,
    emit: Callable[[int, np.ndarray], None],
    start_index: int = 0,
    total: int = 0,
    dilate_px: int = 3,
    feather_px: int = 3,
    progress: Optional[ProgressFn] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> int:
    """Stream frames through the engine; call `emit(index, cleaned_frame)` in order."""
    spec = engine.spec
    regions = plan_regions(track, frame_w, frame_h, spec, dilate_px)
    for r in regions:
        LOGGER.info("处理区域 x=%d y=%d %dx%d → 引擎输入 %dx%d", r.x, r.y, r.w, r.h, r.work_w, r.work_h)

    length, overlap = spec.chunk_frames, min(spec.overlap_frames, spec.chunk_frames - 1)
    source = iter(frames_iter)
    buffer: List[np.ndarray] = []                       # full frames of the current window
    mask_cache: Dict[Tuple[int, int], np.ndarray] = {}  # (region, frame) -> dilated mask crop
    acc: Dict[Tuple[int, int], Tuple[np.ndarray, float]] = {}
    first = start_index
    done = 0
    exhausted = False

    def mask_crop(r: int, idx: int) -> np.ndarray:
        key = (r, idx)
        if key not in mask_cache:
            mask_cache[key] = dilate(_crop(track.get(idx), regions[r]), dilate_px)
        return mask_cache[key]

    while True:
        while len(buffer) < length and not exhausted:
            frame = next(source, None)
            if frame is None:
                exhausted = True
            else:
                buffer.append(frame)
        if not buffer:
            break

        last = exhausted
        indices = list(range(first, first + len(buffer)))
        weights = _ramp(len(buffer), overlap, fade_in=first > start_index, fade_out=not last)
        for r, region in enumerate(regions):
            if cancelled and cancelled():
                raise Cancelled(tr("任务已取消。"))
            outs = _run_window(engine, region, buffer, [mask_crop(r, i) for i in indices])
            for idx, out, wgt in zip(indices, outs, weights):
                prev = acc.get((r, idx))
                val = out.astype(np.float32) * wgt
                acc[(r, idx)] = (val, wgt) if prev is None else (prev[0] + val, prev[1] + wgt)

        keep = 0 if last else overlap
        final_count = len(buffer) - keep
        for k in range(final_count):
            idx = indices[k]
            frame = buffer[k].copy()
            for r, region in enumerate(regions):
                total_val, total_w = acc.pop((r, idx))
                crop_out = np.clip(total_val / max(total_w, 1e-6) + 0.5, 0, 255).astype(np.uint8)
                _composite(frame, crop_out, mask_crop(r, idx), region, feather_px)
                mask_cache.pop((r, idx), None)
            emit(idx, frame)
            done += 1
            if progress:
                progress(done, total)
        buffer = buffer[final_count:]
        first += final_count
        if last:
            break
    return done


def remove_watermark(
    input_path: Path,
    output_path: Path,
    track: MaskTrack,
    engine: Engine,
    dilate_px: int = 3,
    feather_px: int = 3,
    crf: int = 16,
    progress: Optional[ProgressFn] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Path:
    info = probe(input_path)
    if (track.height, track.width) != (info.height, info.width):
        raise ValueError(tr("遮罩尺寸 {mw}x{mh} 与视频 {w}x{h} 不一致。", mw=track.width, mh=track.height, w=info.width, h=info.height))
    writer = H264Writer(output_path, info.width, info.height, info.fps, audio_source=input_path, crf=crf)
    try:
        count = process_clip(
            iter_frames(input_path), track, engine, info.width, info.height,
            emit=lambda _i, frame: writer.write(frame),
            total=info.frame_count, dilate_px=dilate_px, feather_px=feather_px,
            progress=progress, cancelled=cancelled,
        )
    except BaseException:
        writer.abort()
        raise
    LOGGER.info("已处理 %d 帧。", count)
    return writer.close()


def clean_still(
    image: np.ndarray,
    mask: np.ndarray,
    engine: Engine,
    dilate_px: int = 3,
    feather_px: int = 3,
    halo_px: int = 3,
) -> np.ndarray:
    """Clean one BGR still (an image or a rendered PDF page) through the same crop pipeline.

    Stills are mostly JPEGs, whose chroma subsampling smears a logo's colour a few pixels
    past its edge; `halo_px` extra dilation keeps that tint out of the inpainted fill.
    """
    if mask.shape[:2] != image.shape[:2]:
        raise ValueError(tr("遮罩尺寸 {mw}x{mh} 与图片 {w}x{h} 不一致。", mw=mask.shape[1], mh=mask.shape[0], w=image.shape[1], h=image.shape[0]))
    if not (mask > 0).any():
        return image.copy()
    results: Dict[int, np.ndarray] = {}
    h, w = image.shape[:2]
    process_clip([image], MaskTrack.from_static(mask), engine, w, h,
                 emit=lambda i, f: results.__setitem__(i, f), dilate_px=dilate_px + halo_px, feather_px=feather_px)
    return results[0]


def preview_frame(
    input_path: Path,
    track: MaskTrack,
    engine: Engine,
    index: int,
    dilate_px: int = 3,
    feather_px: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Clean a short window around `index`; return (original, cleaned) BGR frames."""
    info = probe(input_path)
    window = min(engine.spec.chunk_frames, 25)
    start = max(0, min(index - window // 2, max(0, info.frame_count - window)))
    frames = []
    for frame in iter_frames(input_path, start):
        frames.append(frame)
        if len(frames) >= window:
            break
    if not frames:
        raise RuntimeError(tr("读取预览帧失败。"))
    results: Dict[int, np.ndarray] = {}
    process_clip(frames, track, engine, info.width, info.height,
                 emit=lambda i, f: results.__setitem__(i, f), start_index=start,
                 dilate_px=dilate_px, feather_px=feather_px)
    pick = min(index, start + len(frames) - 1)
    return frames[pick - start], results[pick]
