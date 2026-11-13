"""SAM 2.1 segmentation and tracking of a watermark from clicks or a box.

Uses the Hugging Face transformers port of SAM 2.1 (Apache-2.0) in streaming mode, so
frames are fed one at a time and old per-frame state is pruned: memory stays flat on
long videos. Tracking runs forward from the prompted frame to the end, and backward
from it to the first frame.
"""

from __future__ import annotations

import logging
import threading
from itertools import islice
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import modal_client, paths
from .i18n import tr
from .masking import MaskTrack
from .video_io import iter_frames, probe, read_frames

LOGGER = logging.getLogger(__name__)

# SAM 2 attends to the last 7 memory frames and up to 16 object pointers; keep a margin.
_KEEP_HISTORY = 24
_SAM_INPUT_MAX_SIDE = 1280


@dataclass
class Prompt:
    """Clicks (x, y, positive?) and/or a box (x0, y0, x1, y1) on one frame, in video pixels."""

    frame_index: int = 0
    points: List[Tuple[float, float, bool]] = field(default_factory=list)
    box: Optional[Tuple[float, float, float, float]] = None

    def is_empty(self) -> bool:
        return not self.points and self.box is None


def unavailable_reason() -> Optional[str]:
    if modal_client.configured():
        return modal_client.unavailable_reason()
    try:
        import torch
    except ImportError:
        return tr("未安装 PyTorch")
    if not torch.cuda.is_available():
        return tr("未检测到可用的 NVIDIA 显卡（CUDA）")
    if not (paths.SAM2_WEIGHTS / "model.safetensors").exists():
        return tr("缺少 SAM 2.1 权重，请运行 scripts/setup_models.py sam2")
    return None


def box_mask(shape: Tuple[int, int], box: Sequence[float]) -> np.ndarray:
    """A filled rectangle: the mask of a dragged box when SAM cannot run (no CUDA)."""
    height, width = shape
    x0, x1 = sorted(int(round(v)) for v in (box[0], box[2]))
    y0, y1 = sorted(int(round(v)) for v in (box[1], box[3]))
    mask = np.zeros((height, width), np.uint8)
    mask[max(0, y0):max(0, y1 + 1), max(0, x0):max(0, x1 + 1)] = 255
    return mask


class SamTracker:
    _lock = threading.Lock()
    _shared: Optional["SamTracker"] = None

    def __init__(self) -> None:
        if modal_client.configured():
            self.worker = modal_client.worker()
            return
        import torch
        from transformers import Sam2VideoModel, Sam2VideoProcessor

        self.torch = torch
        self.device = torch.device("cuda")
        self.dtype = torch.bfloat16
        self.model = Sam2VideoModel.from_pretrained(paths.SAM2_WEIGHTS, dtype=self.dtype).to(self.device).eval()
        self.processor = Sam2VideoProcessor.from_pretrained(paths.SAM2_WEIGHTS)

    @classmethod
    def shared(cls) -> "SamTracker":
        with cls._lock:
            if cls._shared is None:
                reason = unavailable_reason()
                if reason:
                    raise RuntimeError(tr("SAM 2.1 不可用：{reason}", reason=reason))
                cls._shared = SamTracker()
            return cls._shared

    @classmethod
    def release(cls) -> None:
        with cls._lock:
            tracker, cls._shared = cls._shared, None
            if tracker is not None and hasattr(tracker, "torch"):
                tracker.torch.cuda.empty_cache()

    # -- helpers -----------------------------------------------------------------------

    @staticmethod
    def _prepare(frame_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, _SAM_INPUT_MAX_SIDE / max(h, w))
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if scale < 1.0:
            rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        return rgb, scale

    def _add_prompt(self, session, prompt: Prompt, scale: float, original_size) -> None:
        kwargs = {}
        if prompt.points:
            kwargs["input_points"] = [[[[x * scale, y * scale] for x, y, _ in prompt.points]]]
            kwargs["input_labels"] = [[[1 if positive else 0 for *_, positive in prompt.points]]]
        if prompt.box is not None:
            kwargs["input_boxes"] = [[[v * scale for v in prompt.box]]]
        self.processor.add_inputs_to_inference_session(
            inference_session=session, frame_idx=0, obj_ids=1, original_size=original_size, **kwargs
        )

    @staticmethod
    def _prune(session, frame_idx: int) -> None:
        cutoff = frame_idx - _KEEP_HISTORY
        if cutoff <= 0:
            return
        if session.processed_frames:
            for key in [k for k in session.processed_frames if 0 < k < frame_idx]:
                del session.processed_frames[key]
        for per_obj in session.output_dict_per_obj.values():
            store = per_obj["non_cond_frame_outputs"]
            for key in [k for k in store if k < cutoff]:
                del store[key]
        for tracked in session.frames_tracked_per_obj.values():
            for key in [k for k in tracked if 0 < k < cutoff]:
                del tracked[key]

    def _stream(self, frames: Iterable[np.ndarray], prompt: Prompt,
                on_mask: Callable[[np.ndarray], None], cancelled: Optional[Callable[[], bool]] = None) -> None:
        """Track through `frames` (the first one carries the prompt); call `on_mask` per frame."""
        if modal_client.configured():
            self._remote_stream(frames, prompt, on_mask, cancelled)
            return
        torch = self.torch
        session = self.processor.init_video_session(
            inference_device=self.device, inference_state_device=self.device, dtype=self.dtype
        )
        with torch.inference_mode():
            for i, frame in enumerate(frames):
                if cancelled and cancelled():
                    raise RuntimeError(tr("任务已取消。"))
                h, w = frame.shape[:2]
                rgb, scale = self._prepare(frame)
                inputs = self.processor(images=rgb, device=self.device, return_tensors="pt")
                if i == 0:
                    self._add_prompt(session, prompt, scale, inputs.original_sizes[0])
                # Explicit index: _prune drops old frames, so the session's default (len of processed
                # frames) would repeat once pruning starts and the mask would freeze from then on.
                output = self.model(inference_session=session, frame=inputs.pixel_values[0].to(self.dtype), frame_idx=i)
                masks = self.processor.post_process_masks(
                    [output.pred_masks], original_sizes=inputs.original_sizes, binarize=False
                )[0]
                mask = (masks[0, 0] > 0).cpu().numpy().astype(np.uint8) * 255
                if scale < 1.0:
                    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
                    mask = np.where(mask > 127, 255, 0).astype(np.uint8)
                on_mask(mask)
                self._prune(session, i)

    def _remote_stream(self, frames, prompt, on_mask, cancelled):
        source = iter(frames)
        anchor = None
        while batch := list(islice(source, 16)):
            window = batch if anchor is None else [anchor, *batch]
            width = window[0].shape[1]
            packed = modal_client.run(self.worker.track_window, np.stack(window), asdict(prompt),
                                      cancelled=cancelled)
            masks = np.unpackbits(packed, axis=-1, count=width) * 255
            for mask in masks[int(anchor is not None):]:
                on_mask(mask)
            anchor = window[-1]
            x, y, w, h = cv2.boundingRect(masks[-1])
            if not (w and h):
                # Reacquire around the last known position if the object briefly disappears.
                continue
            prompt = Prompt(box=(x, y, x + w - 1, y + h - 1))

    # -- public API ----------------------------------------------------------------------

    def segment(self, frame_bgr: np.ndarray, prompt: Prompt) -> np.ndarray:
        """Mask for one frame only (used for the live preview while clicking)."""
        if modal_client.configured():
            return modal_client.run(self.worker.segment, frame_bgr, asdict(prompt))
        result: List[np.ndarray] = []
        self._stream([frame_bgr], prompt, result.append)
        return result[0]

    def track(self, video: Path, prompt: Prompt,
              progress: Optional[Callable[[int, int], None]] = None,
              cancelled: Optional[Callable[[], bool]] = None) -> MaskTrack:
        info = probe(video)
        total = max(info.frame_count, 1)
        start = min(max(0, prompt.frame_index), max(0, info.frame_count - 1))
        done = 0

        def tick() -> None:
            nonlocal done
            done += 1
            if progress:
                progress(min(done, total), total)

        track = MaskTrack(height=info.height, width=info.width)
        if start > 0:
            # Frames before the prompt, newest first; masks are kept PNG-compressed.
            backward = MaskTrack(height=info.height, width=info.width)

            def collect(mask: np.ndarray) -> None:
                backward.append(mask)
                tick()

            self._stream(reversed_frames(video, start), prompt, collect, cancelled)
            for i in range(len(backward) - 1, 0, -1):  # drop the prompt frame, restore time order
                track.append(backward.get(i))
            del backward
            done -= 1

        def forward(mask: np.ndarray) -> None:
            track.append(mask)
            tick()

        self._stream(iter_frames(video, start), prompt, forward, cancelled)
        return smooth_track(track)


def reversed_frames(video: Path, start: int, chunk: int = 48) -> Iterator[np.ndarray]:
    """Frames `start`, `start - 1`, ..., 0, read in chunks so only `chunk` frames are in memory."""
    end = start + 1
    while end > 0:
        begin = max(0, end - chunk)
        frames = read_frames(video, begin, end - begin)
        if len(frames) != end - begin:
            raise RuntimeError(tr("读取第 {index} 帧失败。", index=begin))
        yield from reversed(frames)
        end = begin


def smooth_track(track: MaskTrack, radius: int = 2) -> MaskTrack:
    """Each frame's mask OR its neighbours' (±radius frames).

    SAM occasionally loses part of a thin, semi-transparent watermark for a few frames when
    something passes behind it; leftover pixels are far more visible than a slightly larger
    mask, so short dropouts are filled from adjacent frames.
    """
    if track.static is not None or len(track) < 2:
        return track
    smoothed = MaskTrack(height=track.height, width=track.width)
    cache: dict = {}
    for i in range(len(track)):
        lo, hi = max(0, i - radius), min(len(track) - 1, i + radius)
        for j in range(lo, hi + 1):
            if j not in cache:
                cache[j] = track.get(j)
        for j in [k for k in cache if k < lo]:
            del cache[j]
        smoothed.append(np.max(np.stack([cache[j] for j in range(lo, hi + 1)]), axis=0))
    return smoothed


def masks_from_boxes(frame_bgr: np.ndarray, boxes: Sequence[Tuple[int, int, int, int]]) -> List[np.ndarray]:
    """Segment each (x, y, w, h) box on one frame with SAM 2.1."""
    tracker = SamTracker.shared()
    out = []
    for x, y, w, h in boxes:
        out.append(tracker.segment(frame_bgr, Prompt(box=(x, y, x + w, y + h))))
    return out


def sharpen_candidates(result, limit: int = 10, pad: int = 8) -> None:
    """Replace auto-detected candidate masks by SAM 2.1 box segmentations (in place).

    Runs on the temporal median frame, where a static watermark is crisp and moving
    content is blurred away. Each proposal box is segmented as-is and once more with
    generous padding: heuristic boxes often frame only the bright part of a logo (the
    letters, not the badge behind them), and the padded result wins when it contains
    the tight one without spilling to the box edges. The heuristic mask is kept as a
    union to favour recall; a SAM mask that grabbed the background is ignored.
    """
    tracker = SamTracker.shared()
    frame = result.median_frame
    height, width = frame.shape[:2]

    def segment(x, y, w, h, margin):
        x0, y0 = max(0, x - margin), max(0, y - margin)
        x1, y1 = min(width, x + w + margin), min(height, y + h + margin)
        mask = tracker.segment(frame, Prompt(box=(x0, y0, x1, y1))) > 0
        area = int(mask.sum())
        inside = mask[y0:y1, x0:x1]
        if area == 0 or inside.sum() < 0.8 * area or area > 0.9 * (x1 - x0) * (y1 - y0):
            return None
        border = np.concatenate([inside[0], inside[-1], inside[:, 0], inside[:, -1]])
        return mask, float(border.mean())

    for cand in result.candidates[:limit]:
        x, y, w, h = cand.box
        tight = segment(x, y, w, h, pad)
        chosen = tight[0] if tight else None
        for factor in (0.8, 0.6, 0.4):
            wide = segment(x, y, w, h, pad + int(factor * max(w, h)))
            if wide is None or wide[1] >= 0.05:
                continue
            if chosen is None or ((wide[0] & chosen).sum() >= 0.9 * chosen.sum()
                                  and wide[0].sum() <= 25 * chosen.sum()):
                chosen = wide[0]
            break
        if chosen is None:
            continue
        mask = chosen.astype(np.uint8) * 255
        merged = np.maximum(mask, cand.mask) if cand.refined else mask
        cand.mask = merged
        cand.refined = True
        bx, by, bw, bh = cv2.boundingRect((merged > 0).astype(np.uint8))
        cand.bbox = (int(bx), int(by), int(bw), int(bh))
        cand.area = int((merged > 0).sum())
