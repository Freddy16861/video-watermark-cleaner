"""Watermark removal for scanned paper pages that keeps the text underneath.

Inpainting a watermark that lies over text repaints the text too (the model invents
plausible-looking but wrong characters). On paper the background is known instead: it is
the page colour, tinted by the watermark. A median filter wider than the text strokes
removes the thin text and keeps that tinted background, edges and all; dividing it out
(flat-field correction) turns the watermark back into paper while dark ink survives, and
remaining ink is made neutral grey so no watermark colour is left on it. Anything lighter
than ink left inside the selection (a watermark of thin light text) becomes paper. An opaque logo
(mostly far from the paper colour) hides everything under it and is simply filled with
paper of the same grain.
"""

from __future__ import annotations

import cv2
import numpy as np

from .base import Engine, EngineSpec


def _stroke_width(gray: np.ndarray, outside: np.ndarray, paper: float) -> float:
    """Typical width of dark text strokes outside the watermark, in pixels."""
    ink = ((gray < 0.6 * paper) & outside).astype(np.uint8)
    if ink.sum() < 50:
        return 3.0
    dist = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    ridge = dist[(dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8))) & (dist > 0)]
    return float(np.clip(2 * np.median(ridge), 1.5, 12)) if ridge.size else 3.0


class DocumentEngine(Engine):
    name = "document"
    label = "文档净化"
    description = "把水印变回纸色，压在水印下的文字原样保留。适合扫描件、合同、书页这类白底黑字的文档；不适合照片和彩色画面。"
    media = ("image",)
    spec = EngineSpec(chunk_frames=1, overlap_frames=0, align=1, max_area=10**9, min_side=0)

    def inpaint(self, frames: np.ndarray, masks: np.ndarray) -> np.ndarray:
        out = frames.copy()
        for i, (frame, mask) in enumerate(zip(frames, masks)):
            if mask.any():
                out[i] = self._clean(frame, mask)
        return out

    @staticmethod
    def _clean(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        img = rgb.astype(np.float32)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        outside = ~mask
        sample = img[outside] if outside.sum() > 100 else img.reshape(-1, 3)
        light = sample[sample.mean(axis=1) >= np.percentile(sample.mean(axis=1), 50)]
        paper = np.median(light, axis=0)
        width = _stroke_width(gray, outside, float(paper.mean()))
        k = int(max(5, round(4 * width))) | 1
        smooth = cv2.medianBlur(rgb, k)
        background = smooth.astype(np.float32)
        # What the page looks like there without the watermark: the background just outside
        # the selection carried inwards, so a grey table row or a tinted panel the watermark
        # crosses keeps its colour instead of turning white.
        # A closing (lightest nearby, then back) drops everything thinner than the kernel, text
        # and watermark strokes alike, and keeps wide areas such as panels.
        paper_only = cv2.morphologyEx(rgb, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        surround = cv2.inpaint(paper_only, mask.astype(np.uint8) * 255, max(3, k // 2), cv2.INPAINT_TELEA).astype(np.float32)
        ratio = img / np.maximum(background, 1.0)
        level = ratio.mean(axis=2, keepdims=True)
        # Ink keeps its darkness relative to the background but loses the watermark's tint.
        flat = np.where(level < 0.75, level * surround, ratio * surround)
        # A watermark of thin light text is as thin as the real text, so the median keeps it
        # and it survives the division. Only dark ink is content: lighter marks become the
        # surroundings, with a soft step so the anti-aliased edges of the text stay.
        fade = np.clip((level - 0.55) / 0.25, 0, 1)
        flat = flat * (1 - fade) + surround * fade
        # Opaque marks (a solid logo) hide whatever is under them: the surroundings with paper grain.
        light_px = sample[sample.mean(axis=1) >= np.percentile(sample.mean(axis=1), 50)]
        grain = float(np.clip(light_px.std(axis=0).mean(), 0, 12))
        count, labels = cv2.connectedComponents(mask.astype(np.uint8))
        far = np.abs(img - paper).max(axis=2) > 100
        noise = np.random.default_rng(0).normal(0, grain, img.shape[:2])[..., None]
        for c in range(1, count):
            part = labels == c
            if far[part].mean() >= 0.6:
                flat[part] = (surround[part] + noise[part])
        result = np.clip(flat + 0.5, 0, 255).astype(np.uint8)
        return np.where(mask[..., None], result, rgb)
