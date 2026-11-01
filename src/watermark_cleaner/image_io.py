"""Still-image reading/writing that works with non-ASCII Windows paths and keeps alpha."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from .i18n import tr

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def read_image(path: Path) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Return (BGR image, alpha channel or None). EXIF rotation is applied."""
    data = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(tr("无法读取图片：{name}", name=Path(path).name))
    alpha = None
    raw = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if raw is not None and raw.ndim == 3 and raw.shape[2] == 4 and raw.shape[:2] == bgr.shape[:2]:
        alpha = raw[..., 3]
        if alpha.dtype != np.uint8:
            alpha = (alpha / 257).astype(np.uint8)
    return bgr, alpha


def encode_image(image: np.ndarray, suffix: str, alpha: Optional[np.ndarray] = None, quality: int = 95) -> bytes:
    suffix = suffix.lower()
    if alpha is not None and suffix in {".png", ".webp", ".tif", ".tiff"}:
        image = np.dstack([image, alpha])
    params = []
    if suffix in {".jpg", ".jpeg"}:
        params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    elif suffix == ".webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, 101 if quality >= 100 else quality]
    ok, buf = cv2.imencode(suffix, image, params)
    if not ok:
        raise RuntimeError(tr("无法编码 {suffix} 图片。", suffix=suffix))
    return buf.tobytes()


def write_image(path: Path, image: np.ndarray, alpha: Optional[np.ndarray] = None, quality: int = 95) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode_image(image, path.suffix, alpha, quality))
    return path
