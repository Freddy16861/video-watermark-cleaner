from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..i18n import tr


@dataclass(frozen=True)
class EngineSpec:
    """How the pipeline should feed an engine."""

    chunk_frames: int      # frames per temporal window
    overlap_frames: int    # frames shared (and cross-faded) between windows
    align: int             # work width/height must be a multiple of this
    max_area: int          # crop is downscaled above this many pixels
    min_side: int          # crop is grown (with more context) or upscaled below this


class Engine:
    """A watermark remover operating on a short clip of cropped frames.

    `inpaint` receives RGB uint8 frames [T, H, W, 3] and boolean masks [T, H, W]
    (True = remove) at the work size and returns RGB uint8 frames of the same shape.
    """

    name: str = ""
    label: str = ""
    description: str = ""
    media: tuple = ("video",)  # what it can clean: "video" and/or "image" (single stills)
    spec: EngineSpec

    @classmethod
    def availability(cls) -> str | None:
        """None if usable, otherwise a short reason shown to the user."""
        return None

    def load(self) -> None:
        pass

    def unload(self) -> None:
        pass

    def inpaint(self, frames: np.ndarray, masks: np.ndarray) -> np.ndarray:
        raise NotImplementedError


def cuda_unavailable_reason() -> str | None:
    try:
        import torch
    except ImportError:
        return tr("未安装 PyTorch")
    if not torch.cuda.is_available():
        return tr("未检测到可用的 NVIDIA 显卡（CUDA）")
    return None
