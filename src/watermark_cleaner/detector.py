from __future__ import annotations

import base64
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import cv2
import numpy as np


@dataclass
class RegionCandidate:
    id: str
    bbox: tuple[int, int, int, int]
    area: int
    score: float
    mask: np.ndarray


@dataclass
class DetectionResult:
    heatmap: np.ndarray
    score_map: np.ndarray
    candidates: List[RegionCandidate]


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
            mask = cv2.GaussianBlur(mask, (5, 5), 0)

            x, y, w, h = cv2.boundingRect(contour)
            region_scores = score_map[y : y + h, x : x + w]
            region_mask = mask[y : y + h, x : x + w] > 0
            mean_score = float(region_scores[region_mask].mean()) if region_mask.any() else 0.0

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
        mask = cv2.GaussianBlur(mask, (5, 5), 0)

        candidates.append(
            RegionCandidate(
                id=uuid.uuid4().hex,
                bbox=(int(x0), int(y0), int(x1 - x0), int(y1 - y0)),
                area=int((x1 - x0) * (y1 - y0)),
                score=float(score_map[y, x]),
                mask=mask,
            )
        )

    unique: dict[str, RegionCandidate] = {}
    for cand in sorted(candidates, key=lambda c: (c.score, c.area), reverse=True):
        unique[cand.id] = cand

    return list(unique.values())


def detect_static_watermark(video_path: Path, max_frames: int = 90) -> DetectionResult:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video for detection: {video_path}")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    step = max(1, frame_count // max_frames) if frame_count else 1
    gray_samples: List[np.ndarray] = []

    frame_index = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_index % step == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            gray_samples.append(gray)
        frame_index += 1
        if len(gray_samples) >= max_frames:
            break

    cap.release()

    if not gray_samples:
        raise RuntimeError("Video contains no frames for analysis.")

    stack = np.stack(gray_samples, axis=0)
    mean_frame = stack.mean(axis=0)
    min_frame = stack.min(axis=0)
    max_frame = stack.max(axis=0)
    variance_frame = stack.var(axis=0)

    contrast = np.abs(mean_frame - 0.5) * 2.0
    range_map = max_frame - min_frame
    std_map = np.sqrt(variance_frame + 1e-6)

    contrast_norm = cv2.normalize(contrast, None, 0.0, 1.0, cv2.NORM_MINMAX)
    range_norm = cv2.normalize(range_map, None, 0.0, 1.0, cv2.NORM_MINMAX)
    std_norm = cv2.normalize(std_map, None, 0.0, 1.0, cv2.NORM_MINMAX)

    stability = 1.0 - std_norm
    dynamic_penalty = 1.0 - np.minimum(range_norm * 1.1, 1.0)
    corner_weight = _build_corner_weight(frame_height, frame_width)

    score_map = contrast_norm * stability * corner_weight * dynamic_penalty
    score_map = cv2.GaussianBlur(score_map, (0, 0), sigmaX=3.0, sigmaY=3.0)
    score_map = cv2.normalize(score_map, None, 0.0, 1.0, cv2.NORM_MINMAX)

    heatmap = cv2.applyColorMap((score_map * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    candidates = _threshold_candidates(score_map)

    return DetectionResult(
        heatmap=heatmap,
        score_map=score_map,
        candidates=candidates,
    )


def encode_preview_image(image: np.ndarray, ext: str = ".jpg", quality: int = 85) -> str:
    return _encode_image(image, ext=ext, quality=quality)
