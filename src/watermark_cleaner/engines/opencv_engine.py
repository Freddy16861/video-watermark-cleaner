from __future__ import annotations

import cv2
import numpy as np

from ..masking import resolve_inpaint_flag
from .base import Engine, EngineSpec


class OpenCVEngine(Engine):
    """Classic per-frame inpainting (Telea / Navier-Stokes). CPU only, fast, smears on texture."""

    name = "opencv"
    label = "OpenCV 快速"
    description = "传统算法，不用显卡，几秒出结果。适合小水印、背景是纯色或平滑渐变的情况（黑边上的字、天空、墙面）；背景复杂会留下一块模糊的涂抹痕迹。"
    media = ("video", "image")
    spec = EngineSpec(chunk_frames=64, overlap_frames=0, align=1, max_area=10**9, min_side=0)

    def __init__(self, method: str = "telea", radius: float = 3.0) -> None:
        self.flag = resolve_inpaint_flag(method)
        self.radius = radius

    def inpaint(self, frames: np.ndarray, masks: np.ndarray) -> np.ndarray:
        out = np.empty_like(frames)
        for i, (frame, mask) in enumerate(zip(frames, masks)):
            out[i] = cv2.inpaint(frame, mask.astype(np.uint8) * 255, self.radius, self.flag)
        return out
