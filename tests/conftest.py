"""Small synthetic videos made with ffmpeg, covering the files that used to break the output:
variable frame rate, audio shorter than the picture, rotation, 10-bit HDR, extra streams."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# Watermark drawn into every test video: an opaque box at a fixed place (x, y, w, h).
WATERMARK = (200, 20, 60, 30)
SIZE = (320, 240)
FPS = 25
SECONDS = 3


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


@pytest.fixture(scope="session")
def videos(tmp_path_factory) -> dict:
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not on PATH")
    d = tmp_path_factory.mktemp("videos")
    w, h = SIZE
    x, y, bw, bh = WATERMARK
    src = f"testsrc2=s={w}x{h}:r={FPS}:d={SECONDS}"
    box = f"drawbox=x={x}:y={y}:w={bw}:h={bh}:color=white@1:t=fill"
    tone = f"sine=f=440:r=48000:d={SECONDS}"
    out = {}

    out["clean"] = d / "clean.mp4"
    _ffmpeg("-f", "lavfi", "-i", src, "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(out["clean"]))

    out["cfr"] = d / "cfr.mp4"
    _ffmpeg("-f", "lavfi", "-i", src, "-f", "lavfi", "-i", tone, "-vf", box,
            "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", "-c:a", "aac", str(out["cfr"]))

    out["short_audio"] = d / "short_audio.mp4"
    _ffmpeg("-f", "lavfi", "-i", src, "-f", "lavfi", "-i", "sine=f=300:r=48000:d=1.5", "-vf", box,
            "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", "-c:a", "aac", str(out["short_audio"]))

    # First second at 25 fps, then frames 1/10 s apart: 75 frames over 5.0 s.
    out["vfr"] = d / "vfr.mp4"
    _ffmpeg("-i", str(out["cfr"]), "-vf", "setpts='if(lt(N,25),N/25,1+(N-25)/12.5)/TB'",
            "-fps_mode", "passthrough", "-c:v", "libx264", "-crf", "12", "-c:a", "copy", str(out["vfr"]))

    out["rotated"] = d / "rotated.mp4"
    _ffmpeg("-display_rotation", "90", "-i", str(out["cfr"]), "-c", "copy", str(out["rotated"]))

    out["hdr10"] = d / "hdr10.mp4"
    _ffmpeg("-i", str(out["cfr"]), "-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-crf", "14",
            "-x265-params", "log-level=error:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc",
            "-c:a", "copy", str(out["hdr10"]))

    srt = d / "subs.srt"
    srt.write_text("1\n00:00:00,500 --> 00:00:02,000\nhello\n", encoding="utf-8")
    out["streams"] = d / "streams.mp4"
    _ffmpeg("-i", str(out["cfr"]), "-f", "lavfi", "-i", "sine=f=880:r=44100:d=3", "-i", str(srt),
            "-map", "0:v", "-map", "0:a", "-map", "1:a", "-map", "2:s", "-c:v", "copy", "-c:a", "aac",
            "-c:s", "mov_text", "-metadata", "title=Fremover test", "-metadata:s:a:1", "language=jpn",
            str(out["streams"]))
    return out
