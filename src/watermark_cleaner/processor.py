"""Template-driven watermark localisation, plus the high-level removal entry point."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Tuple

import cv2
import numpy as np

from .engines import DEFAULT_ENGINE, create_engine
from .masking import MaskTrack
from .pipeline import ProgressFn, remove_watermark
from .video_io import iter_frames, probe

LOGGER = logging.getLogger(__name__)


class WatermarkNotFoundError(RuntimeError):
    """Raised when the watermark template cannot be located inside a frame."""


@dataclass
class TemplateBundle:
    gray: np.ndarray
    mask: np.ndarray  # binary 0/255, same size as the template


def _load_image(path: Path, flags: int) -> np.ndarray:
    image = cv2.imread(str(path), flags)
    if image is None:
        raise FileNotFoundError(f"Unable to read image from {path}")
    return image


def load_template(template_path: Path, mask_path: Optional[Path] = None, invert_mask: bool = False,
                  mask_threshold: int = 235) -> TemplateBundle:
    """Load the template and its mask: explicit mask > alpha channel > brightness threshold."""
    template = _load_image(template_path, cv2.IMREAD_UNCHANGED)
    has_alpha = template.ndim == 3 and template.shape[2] == 4
    if template.ndim == 2:
        bgr = cv2.cvtColor(template, cv2.COLOR_GRAY2BGR)
    else:
        bgr = template[:, :, :3]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    if mask_path:
        mask = _load_image(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask.shape != gray.shape:
            mask = cv2.resize(mask, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
    elif has_alpha:
        mask = template[:, :, 3]
    else:
        flag = cv2.THRESH_BINARY_INV if invert_mask else cv2.THRESH_BINARY
        _, mask = cv2.threshold(gray, mask_threshold, 255, flag)

    mask = np.where(mask > 0, 255, 0).astype(np.uint8)
    if not mask.any():
        raise ValueError("模板遮罩为空：请提供遮罩图，或调整 --mask-threshold / --invert-mask。")
    return TemplateBundle(gray=gray, mask=mask)


class TemplateMatcher:
    def __init__(self, template_gray: np.ndarray, threshold: float, search_expansion: int,
                 method: int = cv2.TM_CCOEFF_NORMED):
        self.template_gray = template_gray
        self.threshold = float(threshold)
        self.method = method
        self.h, self.w = template_gray.shape[:2]
        self.search_expansion = max(0, int(search_expansion))

    def locate(self, frame_gray: np.ndarray, last_location: Optional[Tuple[int, int]]) -> Tuple[Tuple[int, int], float]:
        roi, offset = self._build_roi(frame_gray, last_location)
        result = cv2.matchTemplate(roi, self.template_gray, self.method)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)

        if self.method in (cv2.TM_SQDIFF, cv2.TM_SQDIFF_NORMED):
            score = 1.0 - float(min_val)
            loc = min_loc
        else:
            score = float(max_val)
            loc = max_loc

        if score < self.threshold:
            raise WatermarkNotFoundError(f"Watermark not found (score={score:.3f} < threshold={self.threshold:.3f}).")

        location = (offset[0] + loc[0], offset[1] + loc[1])
        return location, score

    def _build_roi(self, frame_gray: np.ndarray, last_location: Optional[Tuple[int, int]]) -> Tuple[np.ndarray, Tuple[int, int]]:
        if last_location is None or self.search_expansion == 0:
            return frame_gray, (0, 0)

        x, y = last_location
        x0 = max(0, x - self.search_expansion)
        y0 = max(0, y - self.search_expansion)
        x1 = min(frame_gray.shape[1], x + self.w + self.search_expansion)
        y1 = min(frame_gray.shape[0], y + self.h + self.search_expansion)

        roi = frame_gray[y0:y1, x0:x1]
        if roi.shape[0] < self.h or roi.shape[1] < self.w:
            return frame_gray, (0, 0)

        return roi, (x0, y0)


def _paste_mask(template_mask: np.ndarray, location: Tuple[int, int], height: int, width: int) -> np.ndarray:
    frame_mask = np.zeros((height, width), np.uint8)
    th, tw = template_mask.shape
    x, y = location
    x0, y0, x1, y1 = max(0, x), max(0, y), min(width, x + tw), min(height, y + th)
    if x0 < x1 and y0 < y1:
        frame_mask[y0:y1, x0:x1] = template_mask[y0 - y:y1 - y, x0 - x:x1 - x]
    return frame_mask


def track_from_template(video: Path, bundle: TemplateBundle, threshold: float = 0.65,
                        search_expansion: int = 16, detection_interval: int = 5) -> MaskTrack:
    """Locate the template in every frame (re-detecting every `detection_interval` frames)."""
    info = probe(video)
    matcher = TemplateMatcher(bundle.gray, threshold, search_expansion)
    track = MaskTrack(height=info.height, width=info.width)
    interval = max(1, int(detection_interval))
    last: Optional[Tuple[int, int]] = None
    for index, frame in enumerate(iter_frames(video)):
        if index % interval == 0 or last is None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            try:
                last, score = matcher.locate(gray, last)
                LOGGER.debug("Frame %d: match score %.3f at %s", index, score, last)
            except WatermarkNotFoundError as exc:
                if last is None:
                    raise WatermarkNotFoundError(f"第 {index} 帧未找到水印：{exc}") from exc
                LOGGER.warning("Frame %d: %s; reusing last location.", index, exc)
        track.append(_paste_mask(bundle.mask, last, info.height, info.width))
    return track


class WatermarkRemovalPipeline:
    """Remove a watermark given either a template image or a full-frame static mask."""

    def __init__(
        self,
        input_video: Path,
        output_path: Path,
        template_path: Optional[Path] = None,
        mask_path: Optional[Path] = None,
        frame_mask: Optional[np.ndarray] = None,
        invert_mask: bool = False,
        mask_threshold: int = 235,
        match_threshold: float = 0.65,
        search_expansion: int = 16,
        detection_interval: int = 5,
        engine: str = DEFAULT_ENGINE,
        engine_options: Optional[dict] = None,
        dilate_px: int = 3,
        feather_px: int = 3,
        crf: int = 16,
    ) -> None:
        self.input_video = Path(input_video)
        self.output_path = Path(output_path)
        self.template_path = Path(template_path) if template_path else None
        self.mask_path = Path(mask_path) if mask_path else None
        self.frame_mask = frame_mask
        self.invert_mask = invert_mask
        self.mask_threshold = mask_threshold
        self.match_threshold = match_threshold
        self.search_expansion = search_expansion
        self.detection_interval = detection_interval
        self.engine_name = engine
        self.engine_options = engine_options or {}
        self.dilate_px = dilate_px
        self.feather_px = feather_px
        self.crf = crf

    def build_track(self) -> MaskTrack:
        if self.template_path:
            bundle = load_template(self.template_path, self.mask_path, self.invert_mask, self.mask_threshold)
            return track_from_template(self.input_video, bundle, self.match_threshold,
                                       self.search_expansion, self.detection_interval)
        if self.frame_mask is not None:
            return MaskTrack.from_static(self.frame_mask)
        if self.mask_path:
            return MaskTrack.from_static(_load_image(self.mask_path, cv2.IMREAD_GRAYSCALE))
        raise ValueError("需要提供水印模板、整帧遮罩或遮罩图片之一。")

    def run(self, progress: Optional[ProgressFn] = None, cancelled: Optional[Callable[[], bool]] = None) -> Path:
        LOGGER.info("Watermark removal started.")
        track = self.build_track()
        engine = create_engine(self.engine_name, **self.engine_options)
        try:
            return remove_watermark(self.input_video, self.output_path, track, engine,
                                    dilate_px=self.dilate_px, feather_px=self.feather_px, crf=self.crf,
                                    progress=progress, cancelled=cancelled)
        finally:
            engine.unload()
