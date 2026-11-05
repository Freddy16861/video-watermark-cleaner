"""Document cleanup: the watermark becomes paper, the dark text under it stays."""

from __future__ import annotations

import cv2
import numpy as np

from watermark_cleaner.engines.document_engine import DocumentEngine

PAPER = 250


def _page():
    """Dark text lines on paper, crossed by a thin light-grey text watermark."""
    page = np.full((300, 400, 3), PAPER, np.uint8)
    for y in range(40, 300, 40):
        cv2.putText(page, "Exam answers 40-50%", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2)
    clean = page.copy()
    mark = np.zeros(page.shape[:2], np.uint8)
    cv2.putText(mark, "WATERMARK", (60, 170), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 255, 3)
    mark = cv2.warpAffine(mark, cv2.getRotationMatrix2D((200, 150), 25, 1.0), (400, 300))
    under = (mark > 0) & (page.mean(axis=2) > 128)   # the watermark is drawn below the ink
    page[under] = (205, 205, 205)
    region = cv2.dilate(mark, np.ones((9, 9), np.uint8)) > 0
    return page, clean, mark > 0, region


def test_thin_light_text_watermark_is_removed():
    page, _clean, mark, region = _page()
    out = DocumentEngine._clean(page, region)
    left = out[mark & (page.mean(axis=2) > 128)].mean(axis=1)
    assert left.min() > PAPER - 15, "watermark strokes should be back to paper"


def test_dark_text_under_the_watermark_stays():
    page, clean, _mark, region = _page()
    out = DocumentEngine._clean(page, region)
    ink = region & (clean.mean(axis=2) < 80)
    assert ink.sum() > 50
    assert out[ink].mean() < 90, "text under the watermark should stay dark"


def test_outside_the_selection_is_untouched():
    page, _clean, _mark, region = _page()
    out = DocumentEngine._clean(page, region)
    assert np.array_equal(out[~region], page[~region])
