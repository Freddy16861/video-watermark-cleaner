"""Mask helpers: dilation/feathering and a compact per-frame mask track."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

BBox = Tuple[int, int, int, int]  # x, y, w, h


def resolve_inpaint_flag(method: str) -> int:
    method = method.lower()
    if method == "telea":
        return cv2.INPAINT_TELEA
    if method in {"ns", "navier-stokes", "navier"}:
        return cv2.INPAINT_NS
    raise ValueError(f"Unsupported inpaint method: {method}")


def dilate(mask: np.ndarray, pixels: int) -> np.ndarray:
    """Binary dilation with an elliptical kernel of radius `pixels`."""
    binary = (mask > 0).astype(np.uint8) * 255
    if pixels <= 0:
        return binary
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pixels + 1, 2 * pixels + 1))
    return cv2.dilate(binary, kernel)


def feather_alpha(mask: np.ndarray, feather: int) -> np.ndarray:
    """Float alpha in [0, 1] that is 1 inside `mask` and fades out over `feather` pixels."""
    alpha = (mask > 0).astype(np.float32)
    if feather <= 0:
        return alpha
    grown = dilate(mask, feather).astype(np.float32) / 255.0
    size = 2 * feather + 1
    soft = cv2.GaussianBlur(grown, (size, size), 0)
    return np.maximum(alpha, soft)


def solidify(mask: np.ndarray, close_px: int = 4) -> np.ndarray:
    """Close small gaps and fill holes, so a segmentation covers a logo as one solid shape."""
    binary = (mask > 0).astype(np.uint8) * 255
    if close_px > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_px + 1, 2 * close_px + 1))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    padded = cv2.copyMakeBorder(binary, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    h, w = padded.shape
    cv2.floodFill(padded, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 255)
    return cv2.bitwise_or(binary, cv2.bitwise_not(padded[1:-1, 1:-1]))


def mask_bbox(mask: np.ndarray) -> Optional[BBox]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    return x0, y0, x1 - x0, y1 - y0


def union_bbox(a: Optional[BBox], b: Optional[BBox]) -> Optional[BBox]:
    if a is None:
        return b
    if b is None:
        return a
    x0, y0 = min(a[0], b[0]), min(a[1], b[1])
    x1, y1 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
    return x0, y0, x1 - x0, y1 - y0


def mask_regions(mask: np.ndarray, gap: int = 48) -> List[BBox]:
    """Boxes around the separate parts of `mask`; parts closer than `gap` pixels are grouped."""
    if not mask.any():
        return []
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (gap, gap))
    count, _, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(mask, kernel), connectivity=8)
    boxes: List[BBox] = []
    for i in range(1, count):
        x, y, w, h = (int(v) for v in stats[i, :4])
        inner = mask_bbox(mask[y:y + h, x:x + w])
        if inner is not None:
            boxes.append((x + inner[0], y + inner[1], inner[2], inner[3]))
    return boxes


@dataclass
class MaskTrack:
    """Watermark masks for a whole video.

    Either one static mask for every frame, or one mask per frame. Per-frame masks are
    stored PNG-compressed (a binary mask is a few KB) so long videos fit in memory.
    Frames past the end of a per-frame track reuse the last mask.
    """

    height: int
    width: int
    static: Optional[np.ndarray] = None
    _encoded: List[bytes] = field(default_factory=list)
    _bbox: Optional[BBox] = None
    _union: Optional[np.ndarray] = None

    @classmethod
    def from_static(cls, mask: np.ndarray) -> "MaskTrack":
        binary = (mask > 0).astype(np.uint8) * 255
        track = cls(height=binary.shape[0], width=binary.shape[1], static=binary)
        track._bbox = mask_bbox(binary)
        track._union = binary
        return track

    def append(self, mask: np.ndarray) -> None:
        binary = (mask > 0).astype(np.uint8) * 255
        ok, buf = cv2.imencode(".png", binary)
        if not ok:
            raise RuntimeError("Failed to encode mask frame.")
        self._encoded.append(buf.tobytes())
        self._bbox = union_bbox(self._bbox, mask_bbox(binary))
        self._union = binary.copy() if self._union is None else np.maximum(self._union, binary)

    def __len__(self) -> int:
        return len(self._encoded)

    @property
    def bbox(self) -> Optional[BBox]:
        return self._bbox

    @property
    def union(self) -> np.ndarray:
        """Every pixel that is masked in at least one frame."""
        if self._union is None:
            return np.zeros((self.height, self.width), np.uint8)
        return self._union

    def regions(self, gap: int = 48) -> List[BBox]:
        """Boxes around separate watermarks; parts closer than `gap` pixels are grouped."""
        return mask_regions(self.union, gap)

    def union_of(self, indices) -> np.ndarray:
        """Every pixel masked in at least one of the frames `indices`."""
        if self.static is not None:
            return self.static
        union = np.zeros((self.height, self.width), np.uint8)
        for i in indices:
            union = np.maximum(union, self.get(i))
        return union

    def get(self, index: int) -> np.ndarray:
        if self.static is not None:
            return self.static
        if not self._encoded:
            return np.zeros((self.height, self.width), np.uint8)
        data = self._encoded[min(index, len(self._encoded) - 1)]
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)

    def save(self, path) -> None:
        if self.static is not None:
            np.savez_compressed(path, height=self.height, width=self.width, static=self.static)
        else:
            lengths = np.array([len(b) for b in self._encoded], dtype=np.int64)
            blob = np.frombuffer(b"".join(self._encoded), dtype=np.uint8)
            np.savez_compressed(path, height=self.height, width=self.width, lengths=lengths, blob=blob)

    @classmethod
    def load(cls, path) -> "MaskTrack":
        data = np.load(path)
        if "static" in data:
            return cls.from_static(data["static"])
        track = cls(height=int(data["height"]), width=int(data["width"]))
        blob = data["blob"].tobytes()
        offset = 0
        for length in data["lengths"]:
            buf = blob[offset:offset + int(length)]
            offset += int(length)
            track.append(cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_GRAYSCALE))
        return track


def combine_tracks(static: np.ndarray, timed: Sequence[Tuple[np.ndarray, Sequence[Sequence[int]]]],
                   tracks: Sequence[MaskTrack], length: int) -> MaskTrack:
    """One mask per frame: `static` everywhere, each timed mask on its [start, end) frame
    ranges, and each track's own mask."""
    height, width = static.shape
    combined = MaskTrack(height=height, width=width)
    for i in range(max([len(t) for t in tracks] + [length])):
        mask = static.copy()
        for m, ranges in timed:
            if any(a <= i < b for a, b in ranges):
                mask = np.maximum(mask, m)
        for t in tracks:
            mask = np.maximum(mask, t.get(i))
        combined.append(mask)
    return combined
