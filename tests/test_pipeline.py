"""Window planning, moving-watermark crops, backward tracking order, candidate merging."""

from __future__ import annotations

import numpy as np
import pytest

from watermark_cleaner.detector import RegionCandidate, merge_adjacent
from watermark_cleaner.engines import ENGINES, Engine, EngineSpec, create_engine
from watermark_cleaner.masking import MaskTrack
from watermark_cleaner import pipeline
from watermark_cleaner.pipeline import MIN_WINDOW, process_clip, remove_watermark
from watermark_cleaner.tracking import reversed_frames
from watermark_cleaner.video_io import iter_frames, probe


class PaintEngine(Engine):
    """Fills masked pixels with pure green and records what it was given."""

    name = "paint"
    spec = EngineSpec(chunk_frames=80, overlap_frames=10, align=8, max_area=160 * 160, min_side=64)

    def __init__(self) -> None:
        self.calls = []

    def inpaint(self, frames, masks):
        self.calls.append(frames.shape)
        out = frames.copy()
        out[masks] = (0, 255, 0)
        return out


def _run(frames, track, engine):
    out = {}
    order = []

    def emit(i, f):
        order.append(i)
        out[i] = f

    process_clip(frames, track, engine, frames[0].shape[1], frames[0].shape[0], emit=emit, dilate_px=0, feather_px=0)
    return out, order


def test_moving_watermark_is_cropped_per_window_at_full_resolution(monkeypatch):
    # A 120x60 logo crossing a 1080p frame at 16 px per frame: the crop around its whole
    # path would be downscaled ~2x for ProPainter; per-window crops keep full resolution.
    width, height, count = 1920, 1080, 100
    track = MaskTrack(height=height, width=width)
    for i in range(count):
        mask = np.zeros((height, width), np.uint8)
        mask[500:560, 20 + 16 * i:140 + 16 * i] = 255
        track.append(mask)

    class Engine1080(PaintEngine):
        spec = EngineSpec(chunk_frames=80, overlap_frames=10, align=8, max_area=640 * 480, min_side=192)

    windows = []
    real_run_window = pipeline._run_window

    def spy(engine, region, frames, masks):
        windows.append((len(frames), region.downscaled))
        return real_run_window(engine, region, frames, masks)

    monkeypatch.setattr(pipeline, "_run_window", spy)
    emitted = []

    def emit(i, frame):
        ys, xs = np.nonzero(track.get(i))
        assert (frame[ys, xs] == (0, 255, 0)).all(), i
        emitted.append(i)

    frames = (np.full((height, width, 3), 80, np.uint8) for _ in range(count))
    process_clip(frames, track, Engine1080(), width, height, emit=emit, dilate_px=0, feather_px=0)

    assert emitted == list(range(count))
    assert windows and not any(down for _, down in windows)
    assert all(n >= MIN_WINDOW for n, _ in windows[:-1])


def test_static_watermark_uses_full_windows():
    width, height, count = 320, 240, 150
    frames = [np.full((height, width, 3), 80, np.uint8) for _ in range(count)]
    mask = np.zeros((height, width), np.uint8)
    mask[20:50, 200:260] = 255
    engine = PaintEngine()
    out, order = _run(frames, MaskTrack.from_static(mask), engine)
    assert order == list(range(count))
    assert [c[0] for c in engine.calls] == [80, 80]
    assert all((out[i][20:50, 200:260] == (0, 255, 0)).all() for i in range(count))
    assert all((out[i][100:, :] == 80).all() for i in range(count))


def test_windows_without_watermark_pass_frames_through():
    width, height, count = 320, 240, 100
    frames = [np.full((height, width, 3), i, np.uint8) for i in range(count)]
    track = MaskTrack(height=height, width=width)
    for i in range(count):
        mask = np.zeros((height, width), np.uint8)
        if i < 10:
            mask[20:40, 20:40] = 255
        track.append(mask)
    out, order = _run(frames, track, PaintEngine())
    assert order == list(range(count))
    assert all((out[i] == i).all() for i in range(40, count))


def test_reversed_frames_walks_back_to_the_first_frame(videos):
    frames = list(iter_frames(videos["cfr"]))
    start = 61
    back = list(reversed_frames(videos["cfr"], start, chunk=16))
    assert len(back) == start + 1
    for k, frame in enumerate(back):
        assert np.array_equal(frame, frames[start - k]), k


def _cand(x, y, w, h, score):
    mask = np.zeros((200, 400), np.uint8)
    mask[y:y + h, x:x + w] = 255
    return RegionCandidate(id=f"{x}", bbox=(x, y, w, h), area=w * h, score=score, mask=mask, box=(x, y, w, h))


def test_words_of_one_watermark_are_merged():
    words = [_cand(100, 20, 140, 38, 0.69), _cand(262, 22, 48, 36, 0.78)]
    logo = _cand(20, 150, 40, 40, 0.80)
    other_line = _cand(100, 120, 140, 38, 0.5)
    merged = merge_adjacent(words + [logo, other_line])
    assert len(merged) == 3
    text = next(c for c in merged if c.bbox[0] == 100 and c.bbox[1] == 20)
    assert text.bbox == (100, 20, 210, 38)
    assert text.score == pytest.approx(0.78)


@pytest.mark.skipif(ENGINES["propainter"].availability() is not None, reason="ProPainter not installed")
def test_propainter_removes_the_watermark(videos, tmp_path):
    x, y, w, h = 200, 20, 60, 30
    info = probe(videos["cfr"])
    mask = np.zeros((info.height, info.width), np.uint8)
    mask[y:y + h, x:x + w] = 255
    out = remove_watermark(videos["cfr"], tmp_path / "out.mp4", MaskTrack.from_static(mask), create_engine("propainter"))
    clean, cleaned = list(iter_frames(videos["clean"])), list(iter_frames(out))
    assert len(cleaned) == len(clean)
    err = np.mean([np.abs(a[y:y + h, x:x + w].astype(int) - b[y:y + h, x:x + w]).mean() for a, b in zip(clean, cleaned)])
    assert err < 40   # the white box itself is ~150 off
