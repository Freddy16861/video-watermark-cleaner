"""Toolkit for high-quality watermark removal from videos, images, PDF and Word documents."""

__version__ = "1.2.0"

from .processor import WatermarkRemovalPipeline  # noqa: E402

__all__ = ["WatermarkRemovalPipeline", "__version__"]
