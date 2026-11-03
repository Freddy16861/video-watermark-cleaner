"""Automatic detection of static (fixed-position) watermarks.

Over many frames a moving background averages out while an overlaid watermark does not.
We score every pixel by temporal stability, contrast and corner prior to find candidate
regions, then refine each region to the watermark's actual pixels using the temporal
median frame (watermark stays crisp, background blurs) and persistent edges.
"""

from __future__ import annotations

import base64
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import cv2
import numpy as np

from .masking import dilate

ANALYSIS_MAX_WIDTH = 1920


@dataclass
class RegionCandidate:
    id: str
    bbox: tuple[int, int, int, int]
    area: int
    score: float
    mask: np.ndarray
    refined: bool = False
    box: tuple[int, int, int, int] = (0, 0, 0, 0)  # proposal box before refinement


@dataclass
class DetectionResult:
    heatmap: np.ndarray
    score_map: np.ndarray
    candidates: List[RegionCandidate]
    median_frame: np.ndarray  # temporal median, BGR, full size: watermark crisp, motion blurred out


def _encode_image(image: np.ndarray, ext: str = ".jpg", quality: int = 85) -> str:
    if image.ndim == 2:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        bgr = image

    params: Sequence[int] = []
    if ext == ".jpg":
        params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    success, buffer = cv2.imencode(ext, bgr, params)
    if not success:
        raise RuntimeError("Failed to encode preview image.")
    return base64.b64encode(buffer.tobytes()).decode("ascii")


def _build_corner_weight(height: int, width: int) -> np.ndarray:
    y_indices = np.minimum(np.arange(height), np.arange(height)[::-1])
    x_indices = np.minimum(np.arange(width), np.arange(width)[::-1])
    yy, xx = np.meshgrid(y_indices, x_indices, indexing="ij")
    dist = np.minimum(yy, xx).astype(np.float32)
    max_dist = float(dist.max()) or 1.0
    weight = 1.0 - (dist / max_dist)
    return np.clip(weight, 0.25, 1.0)


def _threshold_candidates(
    score_map: np.ndarray,
    base_percentile: float = 92.0,
    min_area: int = 400,
) -> List[RegionCandidate]:
    height, width = score_map.shape
    candidates: List[RegionCandidate] = []

    for offset in (0.0, 2.0, -2.0, 5.0, -5.0):
        percentile = np.clip(base_percentile + offset, 80.0, 99.0)
        threshold = float(np.percentile(score_map, percentile))
        _, binary = cv2.threshold(score_map, threshold, 1.0, cv2.THRESH_BINARY)
        binary = (binary * 255).astype(np.uint8)

        if binary.max() == 0:
            continue

        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = int(cv2.contourArea(contour))
            if area < min_area:
                continue

            mask = np.zeros((height, width), dtype=np.uint8)
            cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)

            x, y, w, h = cv2.boundingRect(contour)
            region_scores = score_map[y : y + h, x : x + w]
            region_mask = mask[y : y + h, x : x + w] > 0
            # Rank by the region's strongest pixels: a crisp watermark merged into a
            # larger stable blob should not be diluted by its surroundings.
            mean_score = float(np.percentile(region_scores[region_mask], 90)) if region_mask.any() else 0.0

            candidates.append(
                RegionCandidate(
                    id=uuid.uuid4().hex,
                    bbox=(int(x), int(y), int(w), int(h)),
                    area=area,
                    score=mean_score,
                    mask=mask,
                )
            )

        if candidates:
            break

    if not candidates:
        # fall-back: pick the highest score pixel and expand a small window
        max_loc = np.unravel_index(np.argmax(score_map), score_map.shape)
        y, x = max_loc
        size = 40
        x0 = max(0, x - size)
        y0 = max(0, y - size)
        x1 = min(width, x + size)
        y1 = min(height, y + size)
        mask = np.zeros((height, width), dtype=np.uint8)
        mask[y0:y1, x0:x1] = 255

        candidates.append(
            RegionCandidate(
                id=uuid.uuid4().hex,
                bbox=(int(x0), int(y0), int(x1 - x0), int(y1 - y0)),
                area=int((x1 - x0) * (y1 - y0)),
                score=float(score_map[y, x]),
                mask=mask,
            )
        )

    return sorted(candidates, key=lambda c: (c.score, c.area), reverse=True)


def _fill_holes(binary: np.ndarray) -> np.ndarray:
    padded = cv2.copyMakeBorder(binary, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    h, w = padded.shape
    cv2.floodFill(padded, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 255)
    holes = cv2.bitwise_not(padded[1:-1, 1:-1])
    return cv2.bitwise_or(binary, holes)


def refine_candidate_mask(blob: np.ndarray, median_bgr: np.ndarray, edge_median: np.ndarray) -> np.ndarray | None:
    """Shrink a blob-shaped candidate to the watermark's own pixels; None if unreliable."""
    x, y, w, h = cv2.boundingRect((blob > 0).astype(np.uint8))
    pad = 12
    H, W = blob.shape
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)

    roi = median_bgr[y0:y1, x0:x1].astype(np.float32)
    k = max(15, (min(w, h) // 2) | 1)
    background = cv2.medianBlur(median_bgr[y0:y1, x0:x1], min(k, 31)).astype(np.float32)
    deviation = np.abs(roi - background).max(axis=2)
    edges = edge_median[y0:y1, x0:x1].astype(np.float32)

    def norm(a: np.ndarray) -> np.ndarray:
        hi = float(np.percentile(a, 99.5)) or 1.0
        return np.clip(a / hi, 0, 1)

    feature = (0.6 * norm(deviation) + 0.4 * norm(edges)) * 255
    feature = feature.astype(np.uint8)
    _, binary = cv2.threshold(feature, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    binary = _fill_holes(binary)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = np.zeros_like(binary)
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] >= 12:
            keep[labels == i] = 255

    refined = np.zeros_like(blob)
    refined[y0:y1, x0:x1] = keep
    refined = cv2.bitwise_and(refined, dilate(blob, pad))

    blob_area = int((blob > 0).sum())
    area = int((refined > 0).sum())
    if area < 0.03 * blob_area or area > 0.95 * blob_area:
        return None
    return refined


def _same_line(a: tuple, b: tuple) -> bool:
    """Boxes (x, y, w, h) that read as parts of one line of text: similar height, mostly
    level with each other, separated by about a letter's width at most."""
    ha, hb = a[3], b[3]
    if max(ha, hb) > 2 * min(ha, hb):
        return False
    overlap = min(a[1] + ha, b[1] + hb) - max(a[1], b[1])
    if overlap < 0.5 * min(ha, hb):
        return False
    gap = max(a[0], b[0]) - min(a[0] + a[2], b[0] + b[2])
    return gap <= max(16, min(ha, hb))


def merge_adjacent(candidates: List[RegionCandidate]) -> List[RegionCandidate]:
    """Join candidates that are words of one watermark ("SAMPLE" + "WM") into one, so
    picking the top candidates takes the whole watermark rather than half of it."""
    merged = list(candidates)
    changed = True
    while changed:
        changed = False
        for i in range(len(merged)):
            for j in range(i + 1, len(merged)):
                a, b = merged[i], merged[j]
                if not _same_line(a.bbox, b.bbox):
                    continue
                mask = np.maximum(a.mask, b.mask)
                x, y, w, h = cv2.boundingRect((mask > 0).astype(np.uint8))
                bx0, by0 = min(a.box[0], b.box[0]), min(a.box[1], b.box[1])
                bx1 = max(a.box[0] + a.box[2], b.box[0] + b.box[2])
                by1 = max(a.box[1] + a.box[3], b.box[1] + b.box[3])
                merged[i] = RegionCandidate(
                    id=a.id, bbox=(int(x), int(y), int(w), int(h)), area=int((mask > 0).sum()),
                    score=max(a.score, b.score), mask=mask, refined=a.refined or b.refined,
                    box=(bx0, by0, bx1 - bx0, by1 - by0),
                )
                del merged[j]
                changed = True
                break
            if changed:
                break
    return sorted(merged, key=lambda c: (c.score, c.area), reverse=True)


def _sample_frames(video_path: Path, max_frames: int):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video for detection: {video_path}")
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    step = max(1, frame_count // max_frames) if frame_count else 1
    samples: List[np.ndarray] = []
    index = 0
    try:
        while len(samples) < max_frames:
            ok = cap.grab()
            if not ok:
                break
            if index % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                samples.append(frame)
            index += 1
    finally:
        cap.release()
    if not samples:
        raise RuntimeError("Video contains no frames for analysis.")
    return samples


def detect_static_watermark(video_path: Path, max_frames: int = 60) -> DetectionResult:
    samples = _sample_frames(video_path, max_frames)
    full_h, full_w = samples[0].shape[:2]
    scale = min(1.0, ANALYSIS_MAX_WIDTH / full_w)
    if scale < 1.0:
        size = (int(full_w * scale), int(full_h * scale))
        samples = [cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in samples]
    frame_height, frame_width = samples[0].shape[:2]

    stack = np.stack(samples)  # N,H,W,3 uint8
    gray = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in samples])
    edges = np.stack([
        cv2.convertScaleAbs(cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)))
        for g in gray
    ])

    gray_f = gray.astype(np.float32) / 255.0
    mean_frame = gray_f.mean(axis=0)
    variance_frame = gray_f.var(axis=0)
    range_map = (gray.max(axis=0).astype(np.float32) - gray.min(axis=0)) / 255.0
    median_bgr = np.median(stack, axis=0).astype(np.uint8)
    edge_median = np.median(edges, axis=0).astype(np.uint8)
    del stack, edges, gray_f

    contrast = np.abs(mean_frame - 0.5) * 2.0
    std_map = np.sqrt(variance_frame + 1e-6)

    contrast_norm = cv2.normalize(contrast, None, 0.0, 1.0, cv2.NORM_MINMAX)
    range_norm = cv2.normalize(range_map, None, 0.0, 1.0, cv2.NORM_MINMAX)
    std_norm = cv2.normalize(std_map, None, 0.0, 1.0, cv2.NORM_MINMAX)
    edge_norm = cv2.normalize(cv2.GaussianBlur(edge_median.astype(np.float32), (0, 0), 2.0), None, 0.0, 1.0,
                              cv2.NORM_MINMAX)

    stability = 1.0 - std_norm
    dynamic_penalty = 1.0 - np.minimum(range_norm * 1.1, 1.0)
    corner_weight = _build_corner_weight(frame_height, frame_width)

    score_map = (contrast_norm + edge_norm) * stability * corner_weight * dynamic_penalty
    score_map = cv2.GaussianBlur(score_map, (0, 0), sigmaX=3.0, sigmaY=3.0)
    score_map = cv2.normalize(score_map, None, 0.0, 1.0, cv2.NORM_MINMAX)

    heatmap = cv2.applyColorMap((score_map * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    candidates = _threshold_candidates(score_map)

    for cand in candidates:
        cand.box = cand.bbox
        refined = refine_candidate_mask(cand.mask, median_bgr, edge_median)
        if refined is not None:
            cand.mask = refined
            cand.refined = True

    if scale < 1.0:
        for cand in candidates:
            cand.mask = cv2.resize(cand.mask, (full_w, full_h), interpolation=cv2.INTER_NEAREST)
            x, y, w, h = cand.box
            cand.box = (int(x / scale), int(y / scale), int(w / scale), int(h / scale))
        heatmap = cv2.resize(heatmap, (full_w, full_h))
        median_bgr = cv2.resize(median_bgr, (full_w, full_h), interpolation=cv2.INTER_CUBIC)
        score_map = cv2.resize(score_map, (full_w, full_h))

    for cand in candidates:
        x, y, w, h = cv2.boundingRect((cand.mask > 0).astype(np.uint8))
        cand.bbox = (int(x), int(y), int(w), int(h))
        cand.area = int((cand.mask > 0).sum())
    candidates = merge_adjacent(candidates)

    return DetectionResult(heatmap=heatmap, score_map=score_map, candidates=candidates, median_frame=median_bgr)


def encode_preview_image(image: np.ndarray, ext: str = ".jpg", quality: int = 85) -> str:
    return _encode_image(image, ext=ext, quality=quality)
