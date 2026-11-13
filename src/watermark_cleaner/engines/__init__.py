"""Registry of watermark removal engines."""

from __future__ import annotations

from typing import Dict, List, Type

from ..i18n import tr
from .base import Engine, EngineSpec
from .document_engine import DocumentEngine
from .lama_engine import LamaEngine
from .minimax_engine import MiniMaxEngine
from .modal_engine import ModalLaMa, ModalMiniMax, ModalProPainter
from .opencv_engine import OpenCVEngine
from .propainter_engine import ProPainterEngine

ENGINES: Dict[str, Type[Engine]] = {
    cls.name: cls for cls in (
        OpenCVEngine, ProPainterEngine, ModalProPainter, MiniMaxEngine, ModalMiniMax,
        LamaEngine, ModalLaMa, DocumentEngine,
    )
}
DEFAULT_ENGINE = "propainter"
DEFAULT_IMAGE_ENGINE = "lama"
DEFAULT_DOCUMENT_ENGINE = "document"   # scanned pages


def create_engine(name: str, **options) -> Engine:
    try:
        cls = ENGINES[name.lower()]
    except KeyError:
        raise ValueError(tr("未知引擎 '{name}'，可选：{options}", name=name, options=", ".join(ENGINES))) from None
    reason = cls.availability()
    if reason:
        raise RuntimeError(tr("{engine} 不可用：{reason}", engine=tr(cls.label), reason=reason))
    return cls(**options)


def describe_engines() -> List[dict]:
    return [
        {"name": cls.name, "label": tr(cls.label), "description": tr(cls.description),
         "media": list(cls.media), "unavailable": cls.availability()}
        for cls in ENGINES.values()
    ]


__all__ = ["ENGINES", "DEFAULT_ENGINE", "DEFAULT_IMAGE_ENGINE", "DEFAULT_DOCUMENT_ENGINE", "Engine", "EngineSpec", "create_engine", "describe_engines"]
