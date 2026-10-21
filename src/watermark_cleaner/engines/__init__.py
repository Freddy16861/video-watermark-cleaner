"""Registry of watermark removal engines."""

from __future__ import annotations

from typing import Dict, List, Type

from .base import Engine, EngineSpec
from .document_engine import DocumentEngine
from .lama_engine import LamaEngine
from .minimax_engine import MiniMaxEngine
from .opencv_engine import OpenCVEngine
from .propainter_engine import ProPainterEngine

ENGINES: Dict[str, Type[Engine]] = {
    cls.name: cls for cls in (ProPainterEngine, MiniMaxEngine, LamaEngine, DocumentEngine, OpenCVEngine)
}
DEFAULT_ENGINE = "propainter"
DEFAULT_IMAGE_ENGINE = "lama"
DEFAULT_DOCUMENT_ENGINE = "document"   # scanned pages


def create_engine(name: str, **options) -> Engine:
    try:
        cls = ENGINES[name.lower()]
    except KeyError:
        raise ValueError(f"未知引擎 '{name}'，可选：{', '.join(ENGINES)}") from None
    reason = cls.availability()
    if reason:
        raise RuntimeError(f"{cls.label} 不可用：{reason}")
    return cls(**options)


def describe_engines() -> List[dict]:
    return [
        {"name": cls.name, "label": cls.label, "description": cls.description,
         "media": list(cls.media), "unavailable": cls.availability()}
        for cls in ENGINES.values()
    ]


__all__ = ["ENGINES", "DEFAULT_ENGINE", "DEFAULT_IMAGE_ENGINE", "DEFAULT_DOCUMENT_ENGINE", "Engine", "EngineSpec", "create_engine", "describe_engines"]
