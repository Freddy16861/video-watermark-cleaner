"""Scanned pages: a watermark printed with the same pixels on every page is found without a model."""

from __future__ import annotations

import cv2
import numpy as np

from watermark_cleaner.still_detect import grow_box, page_consistency, repeated_boxes

W, H = 1200, 1700
MARK = (480, 760, 760, 900)   # x0, y0, x1, y1 of the watermark on every page


def _page(seed: int) -> np.ndarray:
    """Different body text on each page (shifted like a scan), the same light watermark."""
    rng = np.random.default_rng(seed)
    page = np.full((H, W, 3), 248, np.uint8)
    dx, dy = rng.integers(-6, 7, size=2)
    for n, y in enumerate(range(120, H - 100, 60)):
        words = " ".join(f"w{seed}{n}{k}" for k in range(rng.integers(3, 7)))
        cv2.putText(page, words, (80 + int(dx), y + int(dy)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (25, 25, 25), 2)
    cv2.putText(page, "SAMPLE", (MARK[0], MARK[3] - 20), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (205, 205, 205), 5)
    return page


def _norm(box):
    return box[0] / W, box[1] / H, box[2] / W, box[3] / H


def _overlap(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / area


def test_finds_the_watermark_repeated_on_every_page():
    pages = [_page(s) for s in range(4)]
    boxes = repeated_boxes(pages)
    assert any(_overlap(b, _norm(MARK)) > 0.6 for b in boxes)
    share, dark = page_consistency(pages, max(boxes, key=lambda b: _overlap(b, _norm(MARK))))
    assert share >= 0.25 and not dark   # confirmed as a watermark, not a black header


def test_body_text_that_differs_per_page_is_not_a_candidate():
    pages = [_page(s) for s in range(4)]
    for box in repeated_boxes(pages):
        assert _overlap(box, _norm(MARK)) > 0.3, f"unexpected candidate {box}"


def test_needs_three_pages():
    assert repeated_boxes([_page(0), _page(1)]) == []


def test_pages_of_another_shape_are_left_out():
    pages = [_page(s) for s in range(3)] + [np.full((W, H, 3), 248, np.uint8)]   # one landscape page
    assert any(_overlap(b, _norm(MARK)) > 0.6 for b in repeated_boxes(pages))


def test_grows_to_the_part_that_crosses_other_content():
    """The watermark's right half lies on a shaded panel on most pages, so only its left
    half repeats; growing by colour on the plainest page recovers the whole of it."""
    pages = []
    for s in range(5):
        page = np.full((H, W, 3), 248, np.uint8)
        if s > 0:   # a different shaded panel under the right half on every page but the first
            cv2.rectangle(page, (640, 700 + 8 * s), (W - 60, 980), (130 + 25 * s, 150 + 20 * s, 170 + 15 * s), -1)
        mark = np.zeros((H, W), np.uint8)
        cv2.putText(mark, "SAMPLE", (MARK[0], MARK[3] - 20), cv2.FONT_HERSHEY_SIMPLEX, 2.5, 255, 5)
        on = mark > 0   # translucent grey, like a real watermark: its colour follows what is under it
        page[on] = (0.75 * page[on] + 0.25 * 110).astype(np.uint8)
        pages.append(page)
    found = [b for b in repeated_boxes(pages) if page_consistency(pages, b)[0] >= 0.25]
    assert found and all(b[2] < 650 / W for b in found)   # only the left part repeats
    index, box = grow_box(pages, found[0])
    assert index == 0
    assert box[0] <= MARK[0] / W + 0.01 and box[2] >= 0.95 * MARK[2] / W
