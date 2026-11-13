"""Automatic watermark finding on stills: photos, scanned pages and pictures inside documents.

Florence-2 open-vocabulary detection ("watermark") proposes a box, but it always proposes
*something*: on a clean photo it boxes a flower. Every proposal is therefore confirmed
before it is offered as a watermark:

* photos: OCR on the zoomed box must read real letters (most watermarks are, or carry,
  text). Text-free proposals are kept only as unconfirmed hints when they sit in a corner;
* multi-page scans: the box must look the same on most pages (a digitally added
  watermark repeats exactly, scanned content does not);
* tiled watermarks (the same slanted text repeated across the picture) are found from
  OCR text regions that share one slant.

Confirmed boxes are segmented with SAM 2.1 so only the watermark's own pixels are inpainted.
"""

from __future__ import annotations

import logging
import math
import re
import threading
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import modal_client, paths
from .i18n import tr

LOGGER = logging.getLogger(__name__)

Box = Tuple[float, float, float, float]  # x0, y0, x1, y1
_LETTERS = re.compile(r"[A-Za-z一-鿿぀-ヿ가-힯]")


@dataclass
class Finding:
    box: Box
    kind: str                  # text | logo | tiled | repeated
    confirmed: bool
    mask: Optional[np.ndarray] = None
    regions: List[np.ndarray] = field(default_factory=list)  # tiled: one polygon per tile

    @property
    def label(self) -> str:
        if self.kind == "repeated" and not self.confirmed:
            return tr("每页相同位置的黑色文字（可能是页眉，未确认）")
        if self.kind == "text" and not self.confirmed:
            return tr("疑似文字水印（未确认）")
        return tr({"text": "文字水印", "logo": "疑似台标（无文字，未确认）", "tiled": "平铺水印",
                   "repeated": "每页重复的水印"}[self.kind])


def unavailable_reason() -> Optional[str]:
    if modal_client.configured():
        return modal_client.unavailable_reason()
    try:
        import torch
    except ImportError:
        return tr("未安装 PyTorch")
    if not torch.cuda.is_available():
        return tr("未检测到可用的 NVIDIA 显卡（CUDA）")
    if not (paths.FLORENCE_WEIGHTS / "model.safetensors").exists():
        return tr("缺少 Florence-2 权重，请运行 scripts/setup_models.py florence")
    return None


class FlorenceDetector:
    _lock = threading.Lock()
    _shared: Optional["FlorenceDetector"] = None

    def __init__(self) -> None:
        if modal_client.configured():
            self.worker = modal_client.worker()
            return
        import torch
        from transformers import AutoProcessor, Florence2ForConditionalGeneration

        self.torch = torch
        self.model = Florence2ForConditionalGeneration.from_pretrained(
            paths.FLORENCE_WEIGHTS, dtype=torch.float16).to("cuda").eval()
        self.processor = AutoProcessor.from_pretrained(paths.FLORENCE_WEIGHTS)
        self.busy = threading.Lock()

    @classmethod
    def shared(cls) -> "FlorenceDetector":
        with cls._lock:
            if cls._shared is None:
                reason = unavailable_reason()
                if reason:
                    raise RuntimeError(tr("自动识别不可用：{reason}", reason=reason))
                cls._shared = FlorenceDetector()
            return cls._shared

    @classmethod
    def release(cls) -> None:
        with cls._lock:
            detector, cls._shared = cls._shared, None
            if detector is not None and hasattr(detector, "torch"):
                detector.torch.cuda.empty_cache()

    def _run(self, image_bgr: np.ndarray, task: str, text: str = ""):
        if modal_client.configured():
            return modal_client.run(self.worker.florence, image_bgr, task, text)
        from PIL import Image

        pil = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        inputs = self.processor(text=task + text, images=pil, return_tensors="pt").to("cuda", self.torch.float16)
        with self.busy, self.torch.no_grad():
            ids = self.model.generate(input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"],
                                      max_new_tokens=512, num_beams=3, do_sample=False)
        raw = self.processor.batch_decode(ids, skip_special_tokens=False)[0]
        return self.processor.post_process_generation(raw, task=task, image_size=pil.size)[task]

    def propose(self, image_bgr: np.ndarray) -> List[Box]:
        result = self._run(image_bgr, "<OPEN_VOCABULARY_DETECTION>", "watermark")
        return [tuple(float(v) for v in b) for b in result.get("bboxes", [])]

    def read(self, image_bgr: np.ndarray, box: Box, pad: float = 0.15) -> str:
        """OCR of the (padded, enlarged) box."""
        crop = _crop(image_bgr, box, pad)
        if min(crop.shape[:2]) < 8:
            return ""
        scale = 768 / max(crop.shape[:2])
        if scale > 1:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        result = self._run(crop, "<OCR>")
        return result if isinstance(result, str) else ""

    def text_regions(self, image_bgr: np.ndarray) -> List[Tuple[str, np.ndarray]]:
        result = self._run(image_bgr, "<OCR_WITH_REGION>")
        return [(t, np.array(q, np.float32).reshape(-1, 2))
                for t, q in zip(result.get("labels", []), result.get("quad_boxes", []))]


def _crop(image: np.ndarray, box: Box, pad: float = 0.0) -> np.ndarray:
    h, w = image.shape[:2]
    x0, y0, x1, y1 = box
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    return image[int(max(0, y0 - py)):int(min(h, y1 + py)), int(max(0, x0 - px)):int(min(w, x1 + px))]


def letters(text: str) -> int:
    return len(_LETTERS.findall(text or ""))


def _in_corner(box: Box, shape: Tuple[int, int], margin: float = 0.15) -> bool:
    h, w = shape[:2]
    x0, y0, x1, y1 = box
    near_x = x0 < margin * w or x1 > (1 - margin) * w
    near_y = y0 < margin * h or y1 > (1 - margin) * h
    return near_x and near_y


def _area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _overlap(a: Box, b: Box) -> float:
    """Intersection over the smaller box."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1e-6, min(_area(a), _area(b)))


def _tiled(regions: List[Tuple[str, np.ndarray]]) -> List[np.ndarray]:
    """Text regions forming a tiled watermark: at least four, sharing one slant (10-80 degrees)."""
    slanted = []
    for text, quad in regions:
        if letters(text) < 2 or len(quad) < 4:
            continue
        dx, dy = quad[1] - quad[0]
        angle = math.degrees(math.atan2(dy, dx))
        if 10 <= abs(angle) <= 80:
            slanted.append((angle, quad))
    if len(slanted) < 4:
        return []
    angles = np.array([a for a, _ in slanted])
    median = float(np.median(angles))
    group = [q for a, q in slanted if abs(a - median) <= 6]
    if len(group) < 4:
        return []
    heights = np.array([np.linalg.norm(q[3] - q[0]) for q in group])
    keep = [q for q, hgt in zip(group, heights) if 0.6 * np.median(heights) <= hgt <= 1.6 * np.median(heights)]
    return keep if len(keep) >= 4 else []


def _complete_tiles(image: np.ndarray, tiles: List[np.ndarray]) -> List[np.ndarray]:
    """Add the tiles OCR missed (often the ones cut by the picture edge).

    Tiled watermarks repeat on a regular grid. The two shortest independent steps between
    found tile centres give that grid; when the found tiles sit on it, every grid position
    over the picture gets a copy of the best tile.
    """
    widths = np.array([np.linalg.norm(q[1] - q[0]) for q in tiles])
    full = [q for q, wd in zip(tiles, widths) if wd >= 0.85 * np.median(widths)]  # OCR sometimes reads part of a tile
    if len(full) < 4:
        return tiles
    centres = np.array([q.mean(axis=0) for q in full], np.float64)
    size = float(np.median([np.linalg.norm(q[1] - q[0]) for q in full]))
    steps = []
    for i, c in enumerate(centres):
        d = centres - c
        dist = np.linalg.norm(d, axis=1)
        dist[i] = np.inf
        for j in np.argsort(dist)[:4]:
            if np.isfinite(dist[j]) and dist[j] > 0.3 * size:
                v = d[j] if (d[j][0], d[j][1]) > (0, 0) else -d[j]   # one sign per direction
                steps.append(v)
    if len(steps) < 4:
        return tiles
    steps = np.array(steps)
    order = np.argsort(np.linalg.norm(steps, axis=1))

    def cluster(v):
        near = steps[np.linalg.norm(steps - v, axis=1) < 0.15 * np.linalg.norm(v)]
        return near.mean(axis=0), len(near)

    v1, n1 = cluster(steps[order[0]])
    v2 = None
    for k in order[1:]:
        cand = steps[k]
        cos = abs(np.dot(cand, v1)) / (np.linalg.norm(cand) * np.linalg.norm(v1) + 1e-9)
        if cos < 0.9:
            v2, n2 = cluster(cand)
            break
    if v2 is None or n1 < 2 or n2 < 2:
        return tiles
    basis = np.stack([v1, v2], axis=1)
    inv = np.linalg.inv(basis)
    origin = centres[0]
    coords = (inv @ (centres - origin).T).T
    residual = np.linalg.norm((basis @ (coords - np.round(coords)).T).T, axis=1)
    if np.mean(residual < 0.25 * size) < 0.8:
        return tiles   # not a regular grid
    origin = (centres - (basis @ np.round(coords).T).T).mean(axis=0)
    h, w = image.shape[:2]
    reference = full[int(np.argmin(residual))]
    ref_centre = reference.mean(axis=0)
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h]], np.float64)
    span = (inv @ (corners - origin).T).T
    lo, hi = np.floor(span.min(axis=0)) - 1, np.ceil(span.max(axis=0)) + 1
    out = []
    for i in range(int(lo[0]), int(hi[0]) + 1):
        for j in range(int(lo[1]), int(hi[1]) + 1):
            c = origin + basis @ np.array([i, j], np.float64)
            quad = (reference - ref_centre + c).astype(np.float32)
            if quad[:, 0].max() < 0 or quad[:, 1].max() < 0 or quad[:, 0].min() > w or quad[:, 1].min() > h:
                continue
            out.append(quad)
    return out if len(out) >= len(tiles) else tiles


def _mask_for(image: np.ndarray, box: Box) -> np.ndarray:
    """SAM 2.1 segmentation of the box (solid), or the box itself when SAM is unavailable or spills out."""
    from .masking import solidify
    from .tracking import Prompt, SamTracker
    from .tracking import unavailable_reason as sam_unavailable

    h, w = image.shape[:2]
    rect = np.zeros((h, w), np.uint8)
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    rect[max(0, y0):min(h, y1 + 1), max(0, x0):min(w, x1 + 1)] = 255
    if sam_unavailable() is not None:
        return rect
    try:
        mask = SamTracker.shared().segment(image, Prompt(box=tuple(box)))
    except Exception as exc:  # fall back to the box
        LOGGER.warning("SAM 分割失败：%s", exc)
        return rect
    mask = solidify(mask, max(2, min(h, w) // 300))
    inside = (mask > 0) & (rect > 0)
    if inside.sum() < 0.02 * (rect > 0).sum() or (mask > 0).sum() > 1.3 * inside.sum():
        return rect
    return np.where(inside, 255, 0).astype(np.uint8)


def _polygons_mask(shape, polygons: Sequence[np.ndarray], grow: int) -> np.ndarray:
    mask = np.zeros(shape[:2], np.uint8)
    for quad in polygons:
        cv2.fillPoly(mask, [np.round(quad).astype(np.int32)], 255)
    if grow > 0:
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    return mask


def find_in_image(image: np.ndarray, with_masks: bool = True) -> List[Finding]:
    """Watermarks on one photo or picture."""
    detector = FlorenceDetector.shared()
    h, w = image.shape[:2]
    findings: List[Finding] = []
    for box in detector.propose(image):
        if _area(box) > 0.4 * w * h or _area(box) < 16:
            continue
        if letters(detector.read(image, box)) >= 2:
            findings.append(Finding(box, "text", True))
        elif _in_corner(box, image.shape) and _area(box) < 0.03 * w * h:
            findings.append(Finding(box, "logo", False))
    tiles = _tiled(detector.text_regions(image))
    if tiles:
        tiles = _complete_tiles(image, tiles)
        pts = np.concatenate(tiles)
        union = (float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max()))
        findings = [f for f in findings if not any(_overlap(f.box, _quad_box(q)) > 0.5 for q in tiles)]
        findings.append(Finding(union, "tiled", True, regions=tiles))
    if with_masks:
        for f in findings:
            f.mask = (_polygons_mask(image.shape, f.regions, max(2, min(h, w) // 200)) if f.kind == "tiled"
                      else _mask_for(image, f.box))
    return findings


def _quad_box(quad: np.ndarray) -> Box:
    return float(quad[:, 0].min()), float(quad[:, 1].min()), float(quad[:, 0].max()), float(quad[:, 1].max())


def _norm_box(box: Box, shape) -> Box:
    h, w = shape[:2]
    return box[0] / w, box[1] / h, box[2] / w, box[3] / h


def _scale_box(box: Box, shape) -> Box:
    h, w = shape[:2]
    return box[0] * w, box[1] * h, box[2] * w, box[3] * h


def page_consistency(pages: Sequence[np.ndarray], nbox: Box) -> Tuple[float, bool]:
    """(share of the box's ink that sits on identical pixels on most pages, that ink is black).

    A digitally added watermark is the same pixels on every page; scanned content (even a
    header repeated on each page) moves by a few pixels from sheet to sheet.
    """
    crops = []
    for page in pages:
        crop = _crop(page, _scale_box(nbox, page.shape))
        if crop.size:
            crops.append(cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32))
    if len(crops) < 3:
        return 0.0, False
    h, w = crops[0].shape[:2]
    stack = np.stack([cv2.resize(c, (w, h)) for c in crops])
    median = np.median(stack, axis=0)
    paper = np.median(median.reshape(-1, 3), axis=0)
    ink = np.abs(median - paper).max(axis=-1) > 12
    stable = (np.abs(stack - median).max(axis=-1) < 10).mean(axis=0) >= 0.7
    kept = ink & stable
    share = float(kept.sum() / max(ink.sum(), 1))
    if not kept.any():
        return share, False
    lab = median[kept]
    dark = float(np.median(lab[:, 0])) < 90 and float(np.median(np.abs(lab[:, 1:] - 128).sum(axis=1))) < 20
    return share, dark


REPEAT_WIDTH = 1024   # pages are compared at this width when looking for repeated pixels


def repeated_boxes(pages: Sequence[np.ndarray], min_share: float = 0.8) -> List[Box]:
    """Boxes (normalised 0-1) around marks drawn with identical pixels on almost every page.

    Florence-2 sees a page shrunk to 768 pixels, where a small, light watermark on a big
    page is a faint smudge it does not propose. Comparing the pages themselves needs no
    model: what is printed the same on every page and isn't paper is a candidate. Pages of
    another shape than the first (landscape, a fold-out) are left out of the comparison.
    """
    if len(pages) < 3:
        return []
    h0, w0 = pages[0].shape[:2]
    width = min(REPEAT_WIDTH, w0)
    size = (width, max(1, round(h0 * width / w0)))
    same = [p for p in pages if abs(p.shape[1] / p.shape[0] - w0 / h0) <= 0.03 * (w0 / h0)]
    if len(same) < 3:
        return []
    lab = np.stack([cv2.cvtColor(cv2.resize(p, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB)
                    for p in same]).astype(np.float32)
    median = np.median(lab, axis=0)
    stable = (np.abs(lab - median).max(axis=-1) < 10).mean(axis=0) >= min_share
    reach = max(3, width // 45) | 1
    paper = cv2.dilate(median[..., 0], np.ones((reach, reach), np.uint8))   # local paper brightness
    marks = ((paper - median[..., 0]) > 6) & stable
    mask = cv2.morphologyEx(marks.astype(np.uint8) * 255, cv2.MORPH_CLOSE,
                            np.ones((max(3, width // 40),) * 2, np.uint8))
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    area = size[0] * size[1]
    boxes = []
    for x, y, w, h, n in stats[1:]:
        if n < 3e-4 * area or w * h > 0.3 * area:
            continue
        boxes.append((x / size[0], y / size[1], (x + w) / size[0], (y + h) / size[1]))
    return boxes


def grow_box(pages: Sequence[np.ndarray], nbox: Box) -> Tuple[int, Box]:
    """(page, normalised box) for the whole watermark that `nbox` is a confirmed part of.

    Where a watermark crosses text or a shaded panel on some pages, those pixels don't
    repeat and only part of it (e.g. the first two characters) is found. The rest has the
    same colour: on the page where the surroundings are plainest paper, marks of that
    colour joined to the part found, within three times its size, are added.
    """
    h0, w0 = pages[0].shape[:2]
    width = min(REPEAT_WIDTH, w0)
    size = (width, max(1, round(h0 * width / w0)))
    same = [i for i, p in enumerate(pages) if abs(p.shape[1] / p.shape[0] - w0 / h0) <= 0.03 * (w0 / h0)]
    lab = {i: cv2.cvtColor(cv2.resize(pages[i], size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32)
           for i in same}
    x0, y0, x1, y1 = (int(round(v * s)) for v, s in zip(nbox, (size[0], size[1], size[0], size[1])))
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    wx0, wy0, wx1, wy1 = max(0, x0 - 3 * bw), max(0, y0 - 3 * bh), min(size[0], x1 + 3 * bw), min(size[1], y1 + 3 * bh)
    paper = float(np.percentile(np.median(np.stack(list(lab.values())), axis=0)[..., 0], 90))
    best = min(same, key=lambda i: float(np.mean(np.abs(lab[i][wy0:wy1, wx0:wx1, 0] - paper) > 25)))
    page = lab[best]
    seed = page[y0:y1, x0:x1]
    ink = (paper - seed[..., 0]) > 6
    if ink.sum() < 10:
        return best, nbox
    colour = np.median(seed[ink], axis=0)
    like = (np.abs(page - colour).max(axis=-1) < 12) & ((paper - page[..., 0]) > 6)
    window = np.zeros(like.shape, bool)
    window[wy0:wy1, wx0:wx1] = True
    k = max(3, width // 60)
    joined = cv2.morphologyEx((like & window).astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    _count, labels = cv2.connectedComponents(joined)
    grown = np.zeros(joined.shape, bool)
    grown[y0:y1, x0:x1] = True
    while True:
        reach = cv2.dilate(grown.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
        new = [c for c in np.unique(labels[reach & (joined > 0)]) if c and not grown[labels == c].all()]
        if not new:
            break
        for c in new:
            grown |= labels == c
    ys, xs = np.nonzero(grown)
    return best, (xs.min() / size[0], ys.min() / size[1], (xs.max() + 1) / size[0], (ys.max() + 1) / size[1])


def find_in_pages(pages: Sequence[np.ndarray], probe: int = 3) -> List[Tuple[int, Finding]]:
    """Watermarks on scanned pages: (page index the finding was made on, finding).

    Proposals from the first `probe` pages, and marks found repeated pixel-for-pixel on the
    pages themselves, are kept when they repeat on most pages; black repeated text is only
    offered unconfirmed (it may be a header of a page that was rasterised without scanning
    jitter). With fewer than three pages there is nothing to compare: corner findings are
    offered, all unconfirmed (OCR alone would confirm any body text).
    """
    detector = FlorenceDetector.shared()
    out: List[Tuple[int, Finding]] = []
    seen: List[Box] = []
    if len(pages) < 3:
        for index, page in enumerate(pages[:probe]):
            for f in find_in_image(page, with_masks=False):
                if f.kind != "tiled" and not _in_corner(f.box, page.shape):
                    continue
                f.confirmed = False
                out.append((index, f))
    else:
        for index, page in enumerate(pages[:probe]):
            for box in detector.propose(page):
                h, w = page.shape[:2]
                if _area(box) > 0.3 * w * h or _area(box) < 16:
                    continue
                nbox = _norm_box(box, page.shape)
                if any(_overlap(nbox, s) > 0.5 for s in seen):
                    continue
                share, dark = page_consistency(pages, nbox)
                if share >= 0.25:
                    seen.append(nbox)
                    out.append((index, Finding(box, "repeated", not dark)))
        for nbox in repeated_boxes(pages):
            if any(_overlap(nbox, s) > 0.5 for s in seen):
                continue
            share, dark = page_consistency(pages, nbox)
            if share < 0.25:
                continue
            index = 0
            if not dark:   # a watermark: add the parts that cross other content on some pages
                index, nbox = grow_box(pages, nbox)
                if any(_overlap(nbox, s) > 0.5 for s in seen):
                    continue
            seen.append(nbox)
            out.append((index, Finding(_scale_box(nbox, pages[index].shape), "repeated", not dark)))
    for index, f in out:
        page = pages[index]
        f.mask = (_polygons_mask(page.shape, f.regions, max(2, min(page.shape[:2]) // 200)) if f.kind == "tiled"
                  else _mask_for(page, f.box))
    return out
