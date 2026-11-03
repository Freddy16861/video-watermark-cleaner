"""End-to-end checks of the video output: every frame, its timestamp, every stream survives."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import av
import numpy as np
import pytest
from conftest import SIZE, WATERMARK

from watermark_cleaner.engines import create_engine
from watermark_cleaner.masking import MaskTrack
from watermark_cleaner.pipeline import remove_watermark
from watermark_cleaner.video_io import VideoWriter, iter_frames, iter_source_frames, probe, read_frame


def _ffprobe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
                         capture_output=True, check=True)
    return json.loads(out.stdout)


def _frame_times(path: Path) -> list:
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        return [float(f.pts * f.time_base) for f in c.decode(s)]


def _mask(width: int, height: int) -> MaskTrack:
    x, y, w, h = WATERMARK
    mask = np.zeros((height, width), np.uint8)
    mask[y:y + h, x:x + w] = 255
    return MaskTrack.from_static(mask)


def _clean(source: Path, out: Path, track: MaskTrack = None) -> Path:
    info = probe(source)
    track = track or _mask(info.width, info.height)
    return remove_watermark(source, out, track, create_engine("opencv"), crf=12)


@pytest.mark.parametrize("name", ["cfr", "vfr"])
def test_seek_lands_on_the_same_frame_as_decoding_from_the_start(videos, name):
    frames = list(iter_frames(videos[name]))
    assert probe(videos[name]).frame_count == len(frames)
    for index in (0, 1, 26, 37, len(frames) - 1):
        assert np.array_equal(read_frame(videos[name], index), frames[index]), index


@pytest.mark.parametrize("name", ["cfr", "vfr", "short_audio"])
def test_every_frame_keeps_its_timestamp(videos, tmp_path, name):
    out = _clean(videos[name], tmp_path / "out.mp4")
    before, after = _frame_times(videos[name]), _frame_times(out)
    assert len(after) == len(before)
    assert np.allclose(after, before, atol=0.002)


def test_short_audio_does_not_cut_the_picture(videos, tmp_path):
    out = _clean(videos["short_audio"], tmp_path / "out.mp4")
    streams = {s["codec_type"]: s for s in _ffprobe(out)["streams"]}
    assert float(streams["video"]["duration"]) == pytest.approx(3.0, abs=0.05)
    assert float(streams["audio"]["duration"]) == pytest.approx(1.5, abs=0.05)


def test_watermark_is_removed_and_the_rest_is_untouched(videos, tmp_path):
    out = _clean(videos["cfr"], tmp_path / "out.mp4")
    clean, marked, cleaned = (list(iter_frames(p)) for p in (videos["clean"], videos["cfr"], out))
    x, y, w, h = WATERMARK
    inside = (slice(y, y + h), slice(x, x + w))
    outside = np.ones(clean[0].shape[:2], bool)
    outside[max(0, y - 12):y + h + 12, max(0, x - 12):x + w + 12] = False
    err_marked = np.mean([np.abs(c[inside].astype(int) - m[inside]).mean() for c, m in zip(clean, marked)])
    err_cleaned = np.mean([np.abs(c[inside].astype(int) - o[inside]).mean() for c, o in zip(clean, cleaned)])
    assert err_cleaned < 0.5 * err_marked
    drift = np.mean([np.abs(m[outside].astype(int) - o[outside]).mean() for m, o in zip(marked, cleaned)])
    assert drift < 2.0  # re-encoding only


@pytest.mark.parametrize("name", ["cfr", "rotated", "hdr10"])
def test_untouched_pixels_reach_the_encoder_as_decoded(videos, tmp_path, name):
    source = next(iter_source_frames(videos[name]))
    assert source.planes is not None
    writer = VideoWriter(tmp_path / "out.mp4", probe(videos[name]))
    try:
        same = writer._merge(source.image.copy(), source).to_ndarray()
        assert np.array_equal(same, source.planes)
        edited = source.image.copy()
        edited[:8, :8] = 0
        merged = writer._merge(edited, source).to_ndarray()
        h = edited.shape[0]
        assert not np.array_equal(merged[:8, :8], source.planes[:8, :8])
        assert np.array_equal(merged[8:h], source.planes[8:h])
    finally:
        writer.abort()


def test_rotated_video_comes_out_upright(videos, tmp_path):
    info = probe(videos["rotated"])
    assert (info.width, info.height) == (SIZE[1], SIZE[0])
    mask = np.zeros((info.height, info.width), np.uint8)
    mask[10:40, 10:40] = 255
    out = _clean(videos["rotated"], tmp_path / "out.mp4", MaskTrack.from_static(mask))
    video = next(s for s in _ffprobe(out)["streams"] if s["codec_type"] == "video")
    assert (video["width"], video["height"]) == (SIZE[1], SIZE[0])
    assert not any("rotation" in d for d in video.get("side_data_list", []))
    assert len(_frame_times(out)) == len(_frame_times(videos["rotated"]))


def test_hdr10_stays_10_bit_with_its_colour_tags(videos, tmp_path):
    info = probe(videos["hdr10"])
    assert info.bit_depth == 10
    out = _clean(videos["hdr10"], tmp_path / "out.mp4")
    video = next(s for s in _ffprobe(out)["streams"] if s["codec_type"] == "video")
    assert video["codec_name"] == "hevc"
    assert video["pix_fmt"] == "yuv420p10le"
    assert video["color_primaries"] == "bt2020"
    assert video["color_transfer"] == "smpte2084"
    assert video["color_space"] == "bt2020nc"
    # Outside the watermark the 10-bit picture survives (no 8-bit banding).
    a = next(iter_frames(videos["hdr10"], deep=True))
    b = next(iter_frames(out, deep=True))
    assert a.dtype == b.dtype == np.uint16
    assert np.abs(a[150:, :150].astype(int) - b[150:, :150]).mean() < 2 * 257


def test_all_audio_tracks_subtitles_and_metadata_survive(videos, tmp_path):
    out = _clean(videos["streams"], tmp_path / "out.mp4")
    probed = _ffprobe(out)
    kinds = [s["codec_type"] for s in probed["streams"]]
    assert kinds.count("video") == 1
    assert kinds.count("audio") == 2
    assert kinds.count("subtitle") == 1
    assert probed["format"]["tags"].get("title") == "Fremover test"
    audio = [s for s in probed["streams"] if s["codec_type"] == "audio"]
    assert audio[1].get("tags", {}).get("language") == "jpn"
