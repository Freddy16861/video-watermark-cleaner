"""MiniMax-Remover (NeurIPS 2025): distilled video DiT (Wan2.1 VAE) for object removal.

Uses the pipeline/transformer code from https://github.com/zibojia/MiniMax-Remover and the
weights from https://huggingface.co/zibojia/minimax-remover (CC BY-NC 4.0, non-commercial).
"""

from __future__ import annotations

import numpy as np

from .. import paths
from ..i18n import tr
from .base import Engine, EngineSpec, cuda_unavailable_reason


class MiniMaxEngine(Engine):
    name = "minimax"
    label = "MiniMax-Remover 扩散"
    description = "视频生成模型把水印下面的内容重新画出来。适合大水印、复杂纹理（树叶、水面、衣服）和固定机位；最慢，需要约 10 GB 显存，画出的是合理的内容，细小文字和精确图案可能不准。"
    # 4k+1 frames per window (Wan VAE compresses time by 4).
    spec = EngineSpec(chunk_frames=49, overlap_frames=8, align=16, max_area=480 * 832, min_side=320)

    def __init__(self, steps: int = 6, mask_dilation: int = 4, seed: int = 42) -> None:
        self.steps = steps
        self.mask_dilation = mask_dilation
        self.seed = seed
        self._pipe = None

    @classmethod
    def availability(cls) -> str | None:
        reason = cuda_unavailable_reason()
        if reason:
            return reason
        if not (paths.MINIMAX_CODE / "pipeline_minimax_remover.py").exists():
            return tr("缺少 MiniMax-Remover 代码，请联网后在偏好设置里导入组件包-M.zip")
        for sub in ("vae", "transformer", "scheduler"):
            if not (paths.MINIMAX_WEIGHTS / sub).is_dir():
                return tr("缺少 MiniMax-Remover 权重，请在偏好设置里导入组件包-M.zip")
        return None

    def load(self) -> None:
        if self._pipe is not None:
            return
        import torch
        from diffusers.models import AutoencoderKLWan
        from diffusers.schedulers import UniPCMultistepScheduler

        paths.add_to_sys_path(paths.MINIMAX_CODE)
        from pipeline_minimax_remover import Minimax_Remover_Pipeline
        from transformer_minimax_remover import Transformer3DModel

        vae = AutoencoderKLWan.from_pretrained(paths.MINIMAX_WEIGHTS / "vae", torch_dtype=torch.float16)
        transformer = Transformer3DModel.from_pretrained(paths.MINIMAX_WEIGHTS / "transformer", torch_dtype=torch.float16)
        scheduler = UniPCMultistepScheduler.from_pretrained(paths.MINIMAX_WEIGHTS / "scheduler")
        pipe = Minimax_Remover_Pipeline(vae=vae, transformer=transformer, scheduler=scheduler).to("cuda:0")
        pipe.vae.enable_tiling()
        pipe.set_progress_bar_config(disable=True)
        self._pipe = pipe

    def unload(self) -> None:
        import torch

        self._pipe = None
        torch.cuda.empty_cache()

    def inpaint(self, frames: np.ndarray, masks: np.ndarray) -> np.ndarray:
        import torch

        self.load()
        t, h, w = masks.shape
        padded = ((t - 1 + 3) // 4) * 4 + 1  # next 4k+1
        if padded != t:
            pad = padded - t
            frames = np.concatenate([frames, np.repeat(frames[-1:], pad, axis=0)])
            masks = np.concatenate([masks, np.repeat(masks[-1:], pad, axis=0)])

        images = torch.from_numpy(frames).float() / 127.5 - 1.0
        mask_t = torch.from_numpy(masks.astype(np.float32))[..., None]
        with torch.no_grad():
            out = self._pipe(
                images=images,
                masks=mask_t,
                num_frames=padded,
                height=h,
                width=w,
                num_inference_steps=self.steps,
                generator=torch.Generator(device="cuda:0").manual_seed(self.seed),
                iterations=self.mask_dilation,
            ).frames[0]
        out = np.clip(out[:t] * 255 + 0.5, 0, 255).astype(np.uint8)
        return out
