"""ProPainter (ICCV 2023): optical-flow propagation + sparse transformer video inpainting.

Adapted from `inference_propainter.py` of https://github.com/sczhou/ProPainter
(NTU S-Lab License 1.0, non-commercial use only). The pipeline hands us one temporal
window at a time, so the sub-video splitting of the original script is not needed.
"""

from __future__ import annotations

import numpy as np

from .. import paths
from ..i18n import tr
from ..masking import dilate
from .base import Engine, EngineSpec, cuda_unavailable_reason

WEIGHT_FILES = ("ProPainter.pth", "recurrent_flow_completion.pth", "raft-things.pth")


def _get_ref_index(neighbor_ids, length, ref_stride):
    return [i for i in range(0, length, ref_stride) if i not in neighbor_ids]


class ProPainterEngine(Engine):
    name = "propainter"
    label = "ProPainter 光流传播"
    description = "从前后帧借真实画面补上水印处，不闪烁。适合大多数视频，尤其镜头或画面在动、水印后面的东西在别的帧里露出来过的情况；固定机位又遇上大水印时可能发糊。"
    spec = EngineSpec(chunk_frames=80, overlap_frames=10, align=8, max_area=640 * 480, min_side=192)

    def __init__(self, raft_iter: int = 20, neighbor_length: int = 10, ref_stride: int = 10,
                 mask_dilation: int = 2, fp16: bool = True) -> None:
        self.raft_iter = raft_iter
        self.neighbor_length = neighbor_length
        self.ref_stride = ref_stride
        self.mask_dilation = mask_dilation
        self.fp16 = fp16
        self._models = None

    @classmethod
    def availability(cls) -> str | None:
        reason = cuda_unavailable_reason()
        if reason:
            return reason
        if not (paths.PROPAINTER_CODE / "model" / "propainter.py").exists():
            return tr("缺少 ProPainter 代码，请在偏好设置里导入组件包-P.zip")
        missing = [f for f in WEIGHT_FILES if not (paths.PROPAINTER_WEIGHTS / f).exists()]
        if missing:
            return tr("缺少 ProPainter 权重 {files}，请在偏好设置里导入组件包-P.zip", files=", ".join(missing))
        return None

    def load(self) -> None:
        if self._models is not None:
            return
        import warnings

        import torch

        # ProPainter's RAFT code uses deprecated torch.cuda.amp / meshgrid APIs; keep logs readable.
        warnings.filterwarnings("ignore", category=FutureWarning, module=r"RAFT\..*")
        warnings.filterwarnings("ignore", message=r"torch\.meshgrid")
        paths.add_to_sys_path(paths.PROPAINTER_CODE)
        from model.modules.flow_comp_raft import RAFT_bi
        from model.propainter import InpaintGenerator
        from model.recurrent_flow_completion import RecurrentFlowCompleteNet

        device = torch.device("cuda")
        raft = RAFT_bi(str(paths.PROPAINTER_WEIGHTS / "raft-things.pth"), device)
        flow_complete = RecurrentFlowCompleteNet(str(paths.PROPAINTER_WEIGHTS / "recurrent_flow_completion.pth"))
        for p in flow_complete.parameters():
            p.requires_grad = False
        flow_complete.to(device).eval()
        model = InpaintGenerator(model_path=str(paths.PROPAINTER_WEIGHTS / "ProPainter.pth")).to(device).eval()
        if self.fp16:
            flow_complete = flow_complete.half()
            model = model.half()
        self._models = (device, raft, flow_complete, model)

    def unload(self) -> None:
        import torch

        self._models = None
        torch.cuda.empty_cache()

    def inpaint(self, frames: np.ndarray, masks: np.ndarray) -> np.ndarray:
        import torch

        self.load()
        device, raft, flow_complete, model = self._models
        t, h, w = masks.shape
        if t < 2:  # flow needs at least two frames
            return self.inpaint(np.concatenate([frames, frames]), np.concatenate([masks, masks]))[:1]

        dilated = np.stack([dilate(m, self.mask_dilation) > 0 for m in masks]).astype(np.float32)
        with torch.no_grad():
            frames_t = torch.from_numpy(frames).permute(0, 3, 1, 2).float().div(255).unsqueeze(0).to(device) * 2 - 1
            masks_t = torch.from_numpy(dilated)[None, :, None].to(device)
            flow_masks_t = masks_t

            # RAFT runs in fp32 on short clips to bound memory.
            clip = 12 if w <= 640 else 8 if w <= 720 else 4
            flows_f, flows_b = [], []
            for f in range(0, t, clip):
                end = min(t, f + clip)
                start = f if f == 0 else f - 1
                ff, fb = raft(frames_t[:, start:end], iters=self.raft_iter)
                flows_f.append(ff)
                flows_b.append(fb)
            gt_flows = (torch.cat(flows_f, dim=1), torch.cat(flows_b, dim=1))

            if self.fp16:
                frames_t, flow_masks_t, masks_t = frames_t.half(), flow_masks_t.half(), masks_t.half()
                gt_flows = (gt_flows[0].half(), gt_flows[1].half())

            pred_flows, _ = flow_complete.forward_bidirect_flow(gt_flows, flow_masks_t)
            pred_flows = flow_complete.combine_flow(gt_flows, pred_flows, flow_masks_t)

            masked_frames = frames_t * (1 - masks_t)
            prop_imgs, updated_local_masks = model.img_propagation(masked_frames, pred_flows, masks_t, "nearest")
            updated_frames = frames_t * (1 - masks_t) + prop_imgs.view(1, t, 3, h, w) * masks_t
            updated_masks = updated_local_masks.view(1, t, 1, h, w)

            comp = np.zeros((t, h, w, 3), np.float32)
            weight = np.zeros((t, 1, 1, 1), np.float32)
            stride = max(1, self.neighbor_length // 2)
            for f in range(0, t, stride):
                neighbor_ids = list(range(max(0, f - stride), min(t, f + stride + 1)))
                ref_ids = _get_ref_index(neighbor_ids, t, self.ref_stride)
                ids = neighbor_ids + ref_ids
                pred = model(
                    updated_frames[:, ids],
                    (pred_flows[0][:, neighbor_ids[:-1]], pred_flows[1][:, neighbor_ids[:-1]]),
                    masks_t[:, ids],
                    updated_masks[:, ids],
                    len(neighbor_ids),
                )
                pred = ((pred.view(-1, 3, h, w).float() + 1) / 2).clamp(0, 1)
                pred = pred.permute(0, 2, 3, 1).cpu().numpy() * 255
                for i, idx in enumerate(neighbor_ids):
                    comp[idx] += pred[i]
                    weight[idx] += 1
            comp /= np.maximum(weight, 1)

        keep = dilated[..., None]
        out = comp * keep + frames.astype(np.float32) * (1 - keep)
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)
