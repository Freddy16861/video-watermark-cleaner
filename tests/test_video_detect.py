"""Watermarks shown on part of a video, or moving across it: grouping of AI sightings,
frame ranges, timed masks, and compositing of watermarks far apart."""

from __future__ import annotations

import subprocess

import numpy as np

from watermark_cleaner.masking import MaskTrack, combine_tracks
from watermark_cleaner.still_detect import Finding
from watermark_cleaner.video_detect import chain_moving, group_sightings, presence, runs, sample_indices
from watermark_cleaner.workflow import shown_at

from test_pipeline import PaintEngine, _run


def _text(x0, y0, x1, y1, confirmed=True):
    return Finding((x0, y0, x1, y1), "text", confirmed)


def test_samples_spread_over_the_video():
    assert sample_indices(488) == [30, 91, 152, 213, 274, 335, 396, 457]
    assert sample_indices(3) == [0, 1, 2]


def test_a_mark_that_jumps_corners_makes_two_groups():
    top, bottom = _text(15, 17, 404, 136), _text(325, 1226, 710, 1344)
    groups = group_sightings([[top], [top], [top], [top], [bottom], [bottom], [bottom], [bottom]])
    assert [g.seen for g in groups] == [[0, 1, 2, 3], [4, 5, 6, 7]]
    moving, rest = chain_moving(groups)
    assert moving == [] and len(rest) == 2


def test_a_partial_box_joins_its_group_as_a_union():
    groups = group_sightings([[_text(2970, 1875, 3653, 2061)], [_text(3158, 1912, 3649, 2031)]])
    assert len(groups) == 1
    assert groups[0].box == (2970, 1875, 3653, 2061)


def test_a_mark_crossing_the_picture_is_one_moving_chain_despite_missed_samples():
    step = [[_text(416 + 320 * k, 297 + 190 * k, 1180 + 320 * k, 439 + 190 * k)] for k in range(8)]
    step[4] = step[5] = []          # Florence missed it twice
    moving, rest = chain_moving(group_sightings(step))
    assert len(moving) == 1 and rest == []
    assert [g.seen[0] for g in moving[0]] == [0, 1, 2, 3, 6, 7]


def test_runs_close_short_gaps_drop_blips_and_pad():
    present = np.zeros(200, bool)
    present[10:90] = True
    present[50:55] = False          # flicker inside: closed
    present[150:152] = True         # 2-frame blip: dropped
    assert runs(present, fps=25) == [(5, 95)]


def test_presence_finds_where_a_mark_is_shown(tmp_path):
    path = tmp_path / "half.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=320x240:r=25:d=4",
                    "-vf", "drawtext=text='WM 123':x=10:y=10:fontsize=28:fontcolor=white:box=1:boxcolor=black"
                           ":enable='lt(t,2)'", "-c:v", "libx264", "-crf", "12", str(path)], check=True)
    [ranges] = presence(path, [(8, 8, 130, 44)], [[10, 30]], fps=25)
    assert ranges is not None and len(ranges) == 1
    start, end = ranges[0]
    assert start == 0 and 50 <= end <= 50 + 6


def test_timed_masks_only_apply_on_their_frames():
    static = np.zeros((40, 60), np.uint8)
    top = static.copy(); top[0:10, 0:10] = 255
    bottom = static.copy(); bottom[30:40, 50:60] = 255
    track = combine_tracks(static, [(top, [[0, 5]]), (bottom, [[4, 10]])], [], 10)
    assert len(track) == 10
    assert track.get(0)[5, 5] and not track.get(0)[35, 55]
    assert track.get(4)[5, 5] and track.get(4)[35, 55]
    assert not track.get(9)[5, 5] and track.get(9)[35, 55]
    assert shown_at({"frames": [[0, 5]]}, 4) and not shown_at({"frames": [[0, 5]]}, 5)
    assert shown_at({"frames": None}, 999)


def test_marks_far_apart_are_composited_separately(monkeypatch):
    width, height, count = 320, 480, 20
    frames = [np.full((height, width, 3), 7, np.uint8) for _ in range(count)]
    mask = np.zeros((height, width), np.uint8)
    mask[10:30, 10:60] = 255
    mask[440:470, 250:310] = 255
    boxes = []
    real = __import__("watermark_cleaner.pipeline", fromlist=["_composite_group"])._composite_group

    def spy(frame, pieces, *args):
        boxes.append(len(pieces))
        return real(frame, pieces, *args)

    monkeypatch.setattr("watermark_cleaner.pipeline._composite_group", spy)
    out, _ = _run(frames, MaskTrack.from_static(mask), PaintEngine())
    assert len(boxes) == 2 * count            # one blend per watermark per frame
    assert (out[0][20, 30] == (0, 255, 0)).all() and (out[0][455, 280] == (0, 255, 0)).all()
    assert (out[0][240, 160] == 7).all()
