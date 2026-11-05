"""LaMa (WACV 2022): single-image inpainting with fast Fourier convolutions.

Uses the TorchScript export of Big-LaMa distributed by IOPaint (Apache-2.0). Each still
is inpainted on its own, so this engine is for images and PDF pages, not for video
(frame-by-frame results would flicker). Runs on the GPU when available, else on the CPU.
"""

from __future__ import annotations

import numpy as np

from .. import paths
from ..i18n import tr
from .base import Engine, EngineSpec

WEIGHT_FILE = "big-lama.pt"


class LamaEngine(Engine):
    name = "lama"
    label = "LaMa 图片修复"
    description = "专为单张图片训练的 AI 修复模型。适合照片、截图、插图上的水印，大块也能补出自然纹理；压在文字上的水印会把文字一起改掉，扫描件请用文档净化。有显卡更快，没有也能用。"
    media = ("image",)
    spec = EngineSpec(chunk_frames=1, overlap_frames=0, align=8, max_area=1600 * 1600, min_side=256)

    def __init__(self) -> None:
        self._model = None
        self._device = None

    @classmethod
    def availability(cls) -> str | None:
        try:
            import torch  # noqa: F401
        except ImportError:
            return tr("未安装 PyTorch")
        if not (paths.LAMA_WEIGHTS / WEIGHT_FILE).exists():
            return tr("缺少 LaMa 权重，请运行 scripts/setup_models.py lama")
        return None

    def load(self) -> None:
        if self._model is not None:
            return
        import torch

        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # From an open file: TorchScript's own loader can't open non-ASCII paths on Windows
        # (an install folder like D:\发布\Fremover-个人版).
        with open(paths.LAMA_WEIGHTS / WEIGHT_FILE, "rb") as fh:
            self._model = torch.jit.load(fh, map_location=self._device).eval()

    def unload(self) -> None:
        import torch

        self._model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def inpaint(self, frames: np.ndarray, masks: np.ndarray) -> np.ndarray:
        import torch

        self.load()
        out = frames.copy()
        for i, (frame, mask) in enumerate(zip(frames, masks)):
            if not mask.any():
                continue
            image = torch.from_numpy(frame).to(self._device).permute(2, 0, 1)[None].float() / 255.0
            mask_t = torch.from_numpy(mask.astype(np.float32)).to(self._device)[None, None]
            with torch.no_grad():
                result = self._model(image, mask_t)
            result = (result[0].permute(1, 2, 0).clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()
            out[i][mask] = result[mask]
        return out
