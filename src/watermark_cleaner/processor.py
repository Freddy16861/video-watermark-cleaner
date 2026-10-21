from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from .backends import BackendFactory, InpaintBackend, ensure_backend
from .masking import StaticMaskBundle, resolve_inpaint_flag


LOGGER = logging.getLogger(__name__)


class WatermarkNotFoundError(RuntimeError):
    """Raised when the watermark template cannot be located inside a frame."""


@dataclass
class TemplateBundle:
    bgr: np.ndarray
    gray: np.ndarray
    mask: np.ndarray
    hard_mask: np.ndarray


def _load_image(path: Path, flags: int) -> np.ndarray:
    image = cv2.imread(str(path), flags)
    if image is None:
        raise FileNotFoundError(f"Unable to read image from {path}")
    return image


def load_template(template_path: Path, mask_path: Optional[Path], invert_mask: bool, mask_threshold: int,
                  dilate_iterations: int, feather: int) -> TemplateBundle:
    """Load the template image and construct the binary mask used for inpainting."""
    template = _load_image(template_path, cv2.IMREAD_UNCHANGED)

    if template.ndim == 2:
        template_bgr = cv2.cvtColor(template, cv2.COLOR_GRAY2BGR)
    elif template.shape[2] == 4:
        template_bgr = template[:, :, :3]
    else:
        template_bgr = template[:, :, :3]

    gray = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)

    if mask_path:
        mask_img = _load_image(mask_path, cv2.IMREAD_UNCHANGED)
        if mask_img.ndim == 3:
            mask_img = cv2.cvtColor(mask_img, cv2.COLOR_BGR2GRAY)
        mask = mask_img
    elif template.shape[-1] if template.ndim == 3 else 1 == 4:
        mask = template[:, :, 3]
    else:
        mask_flag = cv2.THRESH_BINARY_INV if invert_mask else cv2.THRESH_BINARY
        _, mask = cv2.threshold(gray, mask_threshold, 255, mask_flag)

    mask = np.clip(mask, 0, 255).astype(np.uint8)

    if dilate_iterations > 0:
        kernel_size = 2 * dilate_iterations + 1
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=1)

    hard_mask = np.where(mask > 0, 255, 0).astype(np.uint8)

    if feather > 0:
        kernel_size = max(1, 2 * feather + 1)
        mask = cv2.GaussianBlur(mask.astype(np.float32), (kernel_size, kernel_size), 0)
        mask = np.clip(mask, 0, 255).astype(np.uint8)

    return TemplateBundle(bgr=template_bgr, gray=gray, mask=mask, hard_mask=hard_mask)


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


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def merge_audio(original_video: Path, processed_video: Path, output_video: Path) -> None:
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(processed_video),
        "-i",
        str(original_video),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        "copy",
        "-c:a",
        "copy",
        "-shortest",
        str(output_video),
    ]
    LOGGER.debug("Merging audio with command: %s", " ".join(command))
    try:
        subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError as exc:
        raise RuntimeError("ffmpeg is required but was not found in PATH.") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"ffmpeg failed to merge audio: {exc.stderr.decode(errors='ignore')}") from exc


class WatermarkRemovalPipeline:
    def __init__(
        self,
        input_video: Path,
        template_path: Path,
        output_path: Path,
        mask_path: Optional[Path] = None,
        invert_mask: bool = False,
        mask_threshold: int = 235,
        dilate_iterations: int = 2,
        feather: int = 3,
        frame_mask: Optional[np.ndarray] = None,
        match_threshold: float = 0.65,
        search_expansion: int = 16,
        detection_interval: int = 5,
        inpaint_radius: float = 3.0,
        inpaint_method: str = "telea",
        progress: bool = True,
        backend: str = "opencv",
    ) -> None:
        self.input_video = Path(input_video)
        self.template_path = Path(template_path) if template_path else None
        self.output_path = Path(output_path)
        self.mask_path = Path(mask_path) if mask_path else None
        self.invert_mask = invert_mask
        self.mask_threshold = mask_threshold
        self.dilate_iterations = dilate_iterations
        self.feather = feather
        self.frame_mask = frame_mask
        self.match_threshold = match_threshold
        self.search_expansion = search_expansion
        self.detection_interval = max(1, int(detection_interval))
        self.inpaint_radius = float(inpaint_radius)
        self.inpaint_method = inpaint_method.lower()
        self.progress = progress
        self.backend_name = ensure_backend(backend)

        self._template: Optional[TemplateBundle] = None
        self._matcher: Optional[TemplateMatcher] = None
        self._static_mask: Optional[StaticMaskBundle] = None
        self._backend: Optional[InpaintBackend] = None

    def run(self) -> Path:
        LOGGER.info("Watermark removal started.")
        if self.template_path:
            if self.backend_name != "opencv":
                LOGGER.warning(
                    "Template-based workflow currently supports only the OpenCV backend; "
                    "falling back to OpenCV."
                )
                self.backend_name = "opencv"
            self._template = load_template(
                self.template_path,
                self.mask_path,
                self.invert_mask,
                self.mask_threshold,
                self.dilate_iterations,
                self.feather,
            )

            self._matcher = TemplateMatcher(
                self._template.gray,
                self.match_threshold,
                self.search_expansion,
            )
        elif self.frame_mask is not None:
            factory = BackendFactory(
                backend_name=self.backend_name,
                dilate=self.dilate_iterations,
                feather=self.feather,
            )
            self._backend = factory.create_backend()
            self._static_mask = factory.build_mask(self.frame_mask)
        else:
            raise ValueError(
                "Either template_path or frame_mask must be provided to WatermarkRemovalPipeline."
            )

        suffix = self.output_path.suffix or ".mp4"
        temp_video = self.output_path.with_name(f"{self.output_path.stem}_video{suffix}")
        _ensure_dir(temp_video.parent)

        total_frames = self._process_video(temp_video)
        LOGGER.info("Processed %s frames.", total_frames)

        final_path = self.output_path
        merge_audio(self.input_video, temp_video, final_path)
        temp_video.unlink(missing_ok=True)
        LOGGER.info("Watermark removal completed. Output saved to %s", final_path)
        return final_path

    def _process_video(self, temp_video: Path) -> int:
        cap = cv2.VideoCapture(str(self.input_video))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open input video: {self.input_video}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None

        if self._static_mask is not None:
            mask_shape = self._static_mask.soft_mask.shape
            if mask_shape != (height, width):
                raise ValueError(
                    f"Static mask shape {mask_shape} does not match video frame size {(height, width)}."
                )

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(temp_video), fourcc, fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Unable to open video writer for processed output.")

        pbar = tqdm(total=total_frames, disable=not self.progress, desc="Removing watermark")
        try:
            frame_index = 0
            last_location: Optional[Tuple[int, int]] = None
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                processed_frame, last_location = self._process_frame(frame, frame_index, last_location)
                writer.write(processed_frame)

                frame_index += 1
                if pbar:
                    pbar.update(1)

            return frame_index
        finally:
            if pbar:
                pbar.close()
            writer.release()
            cap.release()

    def _process_frame(
        self,
        frame: np.ndarray,
        frame_index: int,
        last_location: Optional[Tuple[int, int]],
    ) -> Tuple[np.ndarray, Optional[Tuple[int, int]]]:
        if self._static_mask is not None:
            assert self._backend is not None
            processed = self._backend.process_frame(
                frame,
                self._static_mask,
                self.inpaint_radius,
                self.inpaint_method,
            )
            return processed, None

        assert self._template is not None
        assert self._matcher is not None

        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        should_detect = frame_index % self.detection_interval == 0 or last_location is None

        if should_detect:
            try:
                location, score = self._matcher.locate(frame_gray, last_location)
                LOGGER.debug("Frame %d: match score %.3f at %s", frame_index, score, location)
            except WatermarkNotFoundError as exc:
                LOGGER.warning("Frame %d: %s; reusing last location.", frame_index, exc)
                if last_location is None:
                    raise
                location = last_location
        else:
            location = last_location

        processed = self._inpaint(frame, location)
        return processed, location

    def _inpaint(self, frame: np.ndarray, location: Tuple[int, int]) -> np.ndarray:
        assert self._template is not None

        tpl_h, tpl_w = self._template.hard_mask.shape
        x, y = location

        frame_h, frame_w = frame.shape[:2]
        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(frame_w, x + tpl_w)
        y1 = min(frame_h, y + tpl_h)

        if x0 >= x1 or y0 >= y1:
            LOGGER.warning("Computed mask is outside frame bounds; skipping inpainting for this frame.")
            return frame

        mask_frame = np.zeros((frame_h, frame_w), dtype=np.uint8)
        mask_template = self._template.hard_mask[
            (y0 - y):(y0 - y) + (y1 - y0),
            (x0 - x):(x0 - x) + (x1 - x0),
        ]
        mask_frame[y0:y1, x0:x1] = mask_template

        inpaint_flag = resolve_inpaint_flag(self.inpaint_method)
        cleaned = cv2.inpaint(frame, mask_frame, self.inpaint_radius, inpaint_flag)

        preserved = np.where(mask_frame[..., None] == 0, frame, cleaned)
        return preserved.astype(frame.dtype)
