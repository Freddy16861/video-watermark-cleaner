from __future__ import annotations

import cv2
import numpy as np

from ..masking import resolve_inpaint_flag
from .base import Engine, EngineSpec


class OpenCVEngine(Engine):
    """Classic per-frame inpainting (Telea / Navier-Stokes). CPU only, fast, smears on texture."""

    name = "opencv"
    label = "OpenCV 快速"
    description = "传统算法逐帧修补，无需显卡；纹理复杂时会糊。"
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
