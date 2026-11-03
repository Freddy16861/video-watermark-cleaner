"""Crop-and-window watermark removal driver shared by the CLI and the web app.

1. Walk the video in overlapping temporal windows.
2. For each window, plan one crop per watermark (with surrounding context) from the masks
   of that window's frames, sized for the engine (aligned, within its memory budget).
3. Feed each window's crops to the engine, cross-fade the overlaps, paste results back
   through a feathered mask, and encode the full frames with their original timestamps.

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
from .masking import BBox, MaskTrack, dilate, feather_alpha, mask_regions, union_bbox
from .video_io import SourceFrame, VideoWriter, iter_frames, iter_source_frames, probe

LOGGER = logging.getLogger(__name__)

ProgressFn = Callable[[int, int], None]

MIN_WINDOW = 16   # shortest window a moving watermark's crop is split into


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

    @property
    def downscaled(self) -> bool:
        return self.work_w < self.w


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


def plan_regions(boxes: List[BBox], frame_w: int, frame_h: int, spec: EngineSpec, dilate_px: int = 0) -> List[Region]:
    """One crop per separate watermark box; crops that would overlap are merged into one."""
    boxes = list(boxes)
    if not boxes:
        return []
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


def _to8(img: np.ndarray) -> np.ndarray:
    return (img >> 8).astype(np.uint8) if img.dtype == np.uint16 else img


def _from8(img: np.ndarray, dtype) -> np.ndarray:
    return img.astype(np.uint16) * 257 if dtype == np.uint16 else img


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
    """Inpaint one window. Returns BGR crops at crop size (not work size), in the frames' dtype.

    Engines work on 8-bit RGB; 16-bit (10-bit / HDR) frames are reduced for the model only,
    the composite keeps full depth outside the watermark.
    """
    dtype = frames[0].dtype
    down = cv2.INTER_AREA if region.downscaled else cv2.INTER_CUBIC
    rgb = np.stack([_to_work(cv2.cvtColor(_to8(_crop(f, region)), cv2.COLOR_BGR2RGB), region, down) for f in frames])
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
    return [_from8(_from_work(cv2.cvtColor(o, cv2.COLOR_RGB2BGR), region), dtype) for o in out]


def _ramp(length: int, fade_in: int, fade_out: int) -> np.ndarray:
    """Window weights: rise over the first `fade_in` frames, fall over the last `fade_out`."""
    w = np.ones(length, np.float32)
    for j in range(min(fade_in, length)):
        w[j] = min(w[j], (j + 1) / (fade_in + 1))
    for j in range(min(fade_out, length)):
        w[length - 1 - j] = min(w[length - 1 - j], (j + 1) / (fade_out + 1))
    return w


@dataclass
class _Piece:
    """One window's inpainted crop of one frame, with its cross-fade weight."""

    region: Region
    pixels: np.ndarray
    weight: float


def _composite(frame: np.ndarray, pieces: List[_Piece], mask: np.ndarray, dilate_px: int, feather_px: int) -> None:
    """Average the pieces covering each pixel and blend them into `frame` (in place)
    through the dilated, feathered mask. Pieces that do not overlap are blended one group
    at a time, so two watermarks far apart do not make the whole frame the working area."""
    groups: List[List[_Piece]] = []
    for p in pieces:
        touching = [g for g in groups if any(_overlaps(p.region, q.region) for q in g)]
        merged = [p] + [q for g in touching for q in g]
        groups = [g for g in groups if g not in touching] + [merged]
    for group in groups:
        _composite_group(frame, group, mask, dilate_px, feather_px)


def _overlaps(a: Region, b: Region) -> bool:
    return a.x < b.x + b.w and b.x < a.x + a.w and a.y < b.y + b.h and b.y < a.y + a.h


def _composite_group(frame: np.ndarray, pieces: List[_Piece], mask: np.ndarray, dilate_px: int, feather_px: int) -> None:
    x0, y0 = min(p.region.x for p in pieces), min(p.region.y for p in pieces)
    x1 = max(p.region.x + p.region.w for p in pieces)
    y1 = max(p.region.y + p.region.h for p in pieces)
    box = Region(x0, y0, x1 - x0, y1 - y0, x1 - x0, y1 - y0)
    total = np.zeros((box.h, box.w, 3), np.float32)
    weight = np.zeros((box.h, box.w, 1), np.float32)
    for p in pieces:
        ys = slice(p.region.y - y0, p.region.y - y0 + p.region.h)
        xs = slice(p.region.x - x0, p.region.x - x0 + p.region.w)
        total[ys, xs] += p.pixels.astype(np.float32) * p.weight
        weight[ys, xs] += p.weight
    filled = total / np.maximum(weight, 1e-6)
    alpha = feather_alpha(dilate(_crop(mask, box), dilate_px), feather_px)[..., None] * (weight > 0)
    target = _crop(frame, box)
    top = 65535 if frame.dtype == np.uint16 else 255
    blended = target.astype(np.float32) * (1 - alpha) + filled * alpha
    target[:] = np.clip(blended + 0.5, 0, top).astype(frame.dtype)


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
    """Stream frames through the engine; call `emit(index, cleaned_frame)` in order.

    A static watermark gets the same crop in every window. A moving one is cropped around
    the path it takes inside the window only; when that path is too large for the engine
    at full resolution, the window is shortened (down to MIN_WINDOW frames) rather than
    downscaling the crop.
    """
    spec = engine.spec
    if not track.regions():
        raise ValueError(tr("遮罩为空：没有需要去除的区域。"))
    static_regions = None
    if track.static is not None:
        static_regions = plan_regions(track.regions(), frame_w, frame_h, spec, dilate_px)
        for r in static_regions:
            LOGGER.info("处理区域 x=%d y=%d %dx%d → 引擎输入 %dx%d", r.x, r.y, r.w, r.h, r.work_w, r.work_h)

    def window_regions(begin: int, count: int) -> List[Region]:
        if static_regions is not None:
            return static_regions
        union = track.union_of(range(begin, begin + count))
        return plan_regions(mask_regions(union), frame_w, frame_h, spec, dilate_px)

    length, overlap = spec.chunk_frames, min(spec.overlap_frames, spec.chunk_frames - 1)
    source = iter(frames_iter)
    buffer: List[np.ndarray] = []                 # full frames not emitted yet
    pieces: Dict[int, List[_Piece]] = {}          # frame index -> inpainted crops
    first = start_index
    carried = 0                                   # leading frames shared with the previous window
    done = 0
    lookahead = next(source, None)                # one frame ahead, to know which window is the last

    while True:
        while len(buffer) < length and lookahead is not None:
            buffer.append(lookahead)
            lookahead = next(source, None)
        exhausted = lookahead is None
        if not buffer:
            break

        n = len(buffer)
        regions = window_regions(first, n)
        shortest = max(MIN_WINDOW, carried + 2)
        while static_regions is None and n > shortest and any(r.downscaled for r in regions):
            n = max(shortest, n // 2)
            regions = window_regions(first, n)
        last = exhausted and n == len(buffer)
        keep = 0 if last else max(0, min(overlap, n - 1 - carried))
        indices = list(range(first, first + n))
        weights = _ramp(n, carried, keep)
        for region in regions:
            if cancelled and cancelled():
                raise Cancelled(tr("任务已取消。"))
            masks = [dilate(_crop(track.get(i), region), dilate_px) for i in indices]
            outs = _run_window(engine, region, buffer[:n], masks)
            for idx, out, wgt in zip(indices, outs, weights):
                pieces.setdefault(idx, []).append(_Piece(region, out, float(wgt)))

        final_count = n - keep
        for k in range(final_count):
            idx = indices[k]
            frame = buffer[k].copy()
            frame_pieces = pieces.pop(idx, None)
            if frame_pieces:
                _composite(frame, frame_pieces, track.get(idx), dilate_px, feather_px)
            emit(idx, frame)
            done += 1
            if progress:
                progress(done, total)
        buffer = buffer[final_count:]
        first += final_count
        carried = keep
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
    if info.deep:
        LOGGER.info("源视频为 %d 位色深：输出 10 位 HEVC，保留色彩标记。", info.bit_depth)
    writer = VideoWriter(output_path, info, source=input_path, crf=crf)
    originals: Dict[int, SourceFrame] = {}   # decoded frames still in flight, by index

    def frames():
        for i, source in enumerate(iter_source_frames(input_path)):
            originals[i] = source
            yield source.image

    def emit(i: int, frame: np.ndarray) -> None:
        original = originals.pop(i)
        writer.write(frame, original.pts, original)

    try:
        count = process_clip(
            frames(), track, engine, info.width, info.height,
            emit=emit,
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
