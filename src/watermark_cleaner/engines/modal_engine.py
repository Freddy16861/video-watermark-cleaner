"""Run inference on prepared windows, using the existing local video pipeline."""

from __future__ import annotations

from .. import modal_client
from .base import Engine
from .lama_engine import LamaEngine
from .minimax_engine import MiniMaxEngine
from .propainter_engine import ProPainterEngine


class _ModalEngine(Engine):
    def __init__(self, cancelled=None, **options):
        self._worker = modal_client.worker()
        self._options = options
        self._cancelled = cancelled

    @classmethod
    def availability(cls):
        return modal_client.unavailable_reason()

    def inpaint(self, frames, masks):
        result = modal_client.run(self._worker.inpaint, self.model, self._options,
                                  frames, masks, cancelled=self._cancelled)
        if result.shape != frames.shape or result.dtype != frames.dtype:
            raise ValueError("Invalid inference result from Modal")
        return result


class ModalProPainter(_ModalEngine):
    name = "modal_propainter"
    model = ProPainterEngine.name
    label = "ProPainter (Modal GPU)"
    description = "用 Modal GPU 修复连续画面，本机负责合成。视频预览使用本机 OpenCV。"
    spec = ProPainterEngine.spec


class ModalMiniMax(_ModalEngine):
    name = "modal_minimax"
    model = MiniMaxEngine.name
    label = "MiniMax (Modal GPU)"
    description = "用 Modal GPU 生成修复区域，本机负责合成。视频预览使用本机 OpenCV。"
    spec = MiniMaxEngine.spec


class ModalLaMa(_ModalEngine):
    name = "modal_lama"
    model = LamaEngine.name
    label = "LaMa (Modal GPU)"
    description = "用 Modal GPU 修复图片或文档中的像素区域。"
    media = LamaEngine.media
    spec = LamaEngine.spec
