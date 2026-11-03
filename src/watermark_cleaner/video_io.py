"""Video reading/writing: PyAV decodes and encodes frame by frame with the source timestamps,
ffmpeg then copies the source's audio tracks, subtitles, chapters and metadata in.

- Every frame keeps its own timestamp, so variable-frame-rate video (phones, screen
  recordings) stays in sync and no frame is dropped or duplicated.
- Frame `i` means the i-th frame in presentation order; an index of packet timestamps
  makes seeking to it exact.
- Rotated video (phone portrait) is turned upright, like a player shows it.
- Sources above 8 bits per channel (10-bit, HDR) are read as 16-bit frames and written as
  10-bit HEVC with the source's colour tags; only watermark pixels pass through 8 bits.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import threading
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
from av.video.reformatter import Interpolation

from .i18n import tr

LOGGER = logging.getLogger(__name__)

# AVColorSpace values (libavutil/pixfmt.h) → swscale coefficient names.
_MATRIX = {1: "ITU709", 4: "FCC", 5: "ITU601", 6: "ITU601", 7: "SMPTE240M", 9: "BT2020", 10: "BT2020"}
_RANGE_MPEG, _RANGE_JPEG = 1, 2


# swscale settings with the smallest YUV 4:2:0 -> RGB -> YUV 4:2:0 round-trip error
# (measured on detailed footage). Only watermark pixels take that trip: VideoWriter
# hands every other pixel to the encoder exactly as it was decoded.
_DECODE_SCALER = Interpolation.BILINEAR
_ENCODE_SCALER = Interpolation.AREA | Interpolation.ACCURATE_RND


def _output_format(info: "VideoInfo") -> str:
    return "yuv420p10le" if info.deep else "yuv420p"


@dataclass
class VideoInfo:
    width: int                 # upright (after rotation)
    height: int
    fps: float                 # average; timestamps are kept per frame
    frame_count: int
    bit_depth: int = 8
    rotation: int = 0          # degrees the decoded picture is turned to stand upright
    time_base: Fraction = Fraction(1, 90000)
    matrix: str = "ITU709"     # YUV<->RGB coefficients used both ways
    source_range: int = _RANGE_MPEG
    colors: Dict[str, int] = field(default_factory=dict)   # colour tags copied to the output

    @property
    def deep(self) -> bool:
        return self.bit_depth > 8

    @property
    def rgb_format(self) -> str:
        return "bgr48le" if self.deep else "bgr24"


def ensure_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError(tr("找不到 ffmpeg，请先安装并加入 PATH（例如 winget install Gyan.FFmpeg）。"))
    return exe


def _open(path: Path):
    import av

    try:
        container = av.open(str(path))
    except Exception as exc:
        raise RuntimeError(tr("无法打开视频：{path}", path=path)) from exc
    if not container.streams.video:
        container.close()
        raise RuntimeError(tr("无法打开视频：{path}", path=path))
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    return container, stream


_CACHE: Dict[Tuple[str, int, int], Tuple[VideoInfo, Optional[List[int]]]] = {}
_CACHE_LOCK = threading.Lock()


def _index(path: Path) -> Tuple[VideoInfo, Optional[List[int]]]:
    """VideoInfo plus the sorted presentation timestamps of all frames (None if the
    container does not store them; seeking then decodes from the start)."""
    path = Path(path)
    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    with _CACHE_LOCK:
        if key in _CACHE:
            return _CACHE[key]

    container, stream = _open(path)
    try:
        stamps: List[int] = []
        missing = False
        for packet in container.demux(stream):
            if packet.size == 0 or packet.is_discard:
                continue
            if packet.pts is None:
                missing = True
            else:
                stamps.append(packet.pts)
        container.seek(0, stream=stream)
        first = next(container.decode(stream), None)
        if first is None:
            raise RuntimeError(tr("视频没有可读取的画面。"))
        rotation = int(first.rotation or 0) % 360
        width, height = first.width, first.height
        if rotation in (90, 270):
            width, height = height, width
        cc = stream.codec_context

        def tag(name: str) -> int:  # container/stream value, else the decoded frame's; 2 = unspecified
            for value in (getattr(cc, name, None), getattr(first, name, None)):
                if value and int(value) != 2:
                    return int(value)
            return 2

        colorspace = tag("colorspace")
        matrix = _MATRIX.get(colorspace, "ITU709" if min(first.width, first.height) >= 720 else "ITU601")
        source_range = _RANGE_JPEG if (int(first.color_range or 0) == _RANGE_JPEG
                                       or first.format.name.startswith("yuvj")) else _RANGE_MPEG
        rate = stream.average_rate or stream.guessed_rate or 25
        info = VideoInfo(
            width=width, height=height, fps=float(rate),
            frame_count=len(stamps) if not missing else (stream.frames or len(stamps)),
            bit_depth=max(c.bits for c in first.format.components) if first.format.components else 8,
            rotation=rotation,
            time_base=stream.time_base or Fraction(1, 90000),
            matrix=matrix,
            source_range=source_range,
            colors={"colorspace": colorspace, "color_primaries": tag("color_primaries"), "color_trc": tag("color_trc")},
        )
    finally:
        container.close()
    table = None if missing else sorted(stamps)
    with _CACHE_LOCK:
        _CACHE[key] = (info, table)
    return info, table


def probe(path: Path) -> VideoInfo:
    return _index(path)[0]


def _to_array(frame, info: VideoInfo, deep: bool) -> np.ndarray:
    from av.video.reformatter import ColorRange, Colorspace

    rgb = frame.reformat(
        format="bgr48le" if deep else "bgr24",
        src_colorspace=Colorspace[info.matrix], dst_colorspace=Colorspace[info.matrix],
        src_color_range=ColorRange(info.source_range), dst_color_range=ColorRange.JPEG,
        interpolation=_DECODE_SCALER,
    ).to_ndarray()
    return _upright(rgb, info)


def _upright(image: np.ndarray, info: VideoInfo) -> np.ndarray:
    if not info.rotation:
        return image
    return np.ascontiguousarray(np.rot90(image, k=info.rotation // 90))


def _planes(frame, info: VideoInfo, out_format: str) -> Optional[np.ndarray]:
    """The decoded 4:2:0 picture as one upright (h * 3/2, w) plane array, if it can be
    handed to the encoder unchanged; None otherwise (other layouts, odd sizes)."""
    name = frame.format.name.replace("yuvj", "yuv")
    if name != out_format or frame.width % 2 or frame.height % 2:
        return None
    planes = frame.to_ndarray()
    if not info.rotation:
        return planes
    h, w = frame.height, frame.width
    k = info.rotation // 90
    y = np.rot90(planes[:h], k)
    u = np.rot90(planes[h:h + h // 4].reshape(h // 2, w // 2), k)
    v = np.rot90(planes[h + h // 4:].reshape(h // 2, w // 2), k)
    hh, ww = y.shape
    return np.concatenate([y, u.reshape(hh // 4, ww), v.reshape(hh // 4, ww)])


@dataclass
class SourceFrame:
    pts: Optional[int]
    image: np.ndarray                 # upright BGR, uint8 or uint16
    planes: Optional[np.ndarray]      # upright 4:2:0 planes as decoded (see _planes)


def _decode(path: Path, start: int):
    """Decoded PyAV frames from frame `start` (presentation order) to the end."""
    info, table = _index(path)
    target = table[start] if (start > 0 and table and start < len(table)) else None
    skip = start if (start > 0 and target is None) else 0

    container, stream = _open(path)
    try:
        if target is not None:
            container.seek(target, stream=stream, backward=True)
        checked = target is None
        for frame in container.decode(stream):
            if target is not None and frame.pts is not None and frame.pts < target:
                continue
            if not checked:
                checked = True
                if frame.pts != target:  # seek landed past the frame: fall back to decoding from the start
                    LOGGER.warning("定位到第 %d 帧失败，改为从头解码。", start)
                    container.seek(0, stream=stream)
                    skip = start
                    for frame in container.decode(stream):
                        if skip:
                            skip -= 1
                            continue
                        yield frame
                    return
            if skip:
                skip -= 1
                continue
            yield frame
    finally:
        container.close()


def iter_source_frames(path: Path) -> Iterator[SourceFrame]:
    """Every frame at full depth, with its timestamp and its decoded planes (for VideoWriter)."""
    info = probe(path)
    out_format = _output_format(info)
    for frame in _decode(path, 0):
        yield SourceFrame(frame.pts, _to_array(frame, info, info.deep), _planes(frame, info, out_format))


def iter_frames(path: Path, start: int = 0, deep: bool = False) -> Iterator[np.ndarray]:
    """Yield BGR frames from `start` to the end of the video (uint16 when `deep` and the
    source has more than 8 bits)."""
    info = probe(path)
    for frame in _decode(path, start):
        yield _to_array(frame, info, deep and info.deep)


def read_frames(path: Path, start: int, count: int) -> List[np.ndarray]:
    frames: List[np.ndarray] = []
    if count <= 0:
        return frames
    for frame in iter_frames(path, start):
        frames.append(frame)
        if len(frames) >= count:
            break
    return frames


def read_frame(path: Path, index: int) -> np.ndarray:
    frames = read_frames(path, index, 1)
    if not frames:
        raise RuntimeError(tr("读取第 {index} 帧失败。", index=index))
    return frames[0]


class VideoWriter:
    """Encode frames with their source timestamps, then copy the source's other streams in.

    The video is first written to `<output>.video.mp4`; `close()` muxes the source's audio
    tracks, subtitles, chapters and metadata (stream copy where the container allows it,
    AAC / mov_text otherwise) into the final file. Nothing is cut to the shortest stream.
    """

    def __init__(self, output: Path, info: VideoInfo, source: Optional[Path] = None,
                 crf: int = 16, preset: str = "medium") -> None:
        import av

        self.output = Path(output)
        self.source = source
        self.info = info
        self.deep = info.deep
        self.temp_video = self.output.with_name(self.output.stem + ".video.mp4")
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.frames_written = 0
        self._last_pts: Optional[int] = None
        self._step = max(1, int(round(1 / (info.fps or 25) / info.time_base)))
        self._pix_fmt = _output_format(info)

        self._container = av.open(str(self.temp_video), "w")
        rate = Fraction(info.fps or 25).limit_denominator(1001000)
        stream = self._container.add_stream("libx265" if self.deep else "libx264", rate=rate)
        stream.width, stream.height = info.width, info.height
        stream.pix_fmt = self._pix_fmt
        stream.time_base = info.time_base
        stream.codec_context.time_base = info.time_base
        options = {"crf": str(crf), "preset": preset}
        if self.deep:
            options["x265-params"] = "log-level=error"
        stream.options = options
        cc = stream.codec_context
        cc.color_range = info.source_range   # same range as the source, so its planes can pass through
        cc.colorspace = info.colors.get("colorspace", 2)
        cc.color_primaries = info.colors.get("color_primaries", 2)
        cc.color_trc = info.colors.get("color_trc", 2)
        self._stream = stream

    def _convert(self, image: np.ndarray):
        import av
        from av.video.reformatter import ColorRange, Colorspace

        image = np.ascontiguousarray(image)
        source = av.VideoFrame.from_ndarray(image, format="bgr48le" if image.dtype == np.uint16 else "bgr24")
        return source.reformat(
            format=self._pix_fmt,
            src_colorspace=Colorspace[self.info.matrix], dst_colorspace=Colorspace[self.info.matrix],
            src_color_range=ColorRange.JPEG, dst_color_range=ColorRange(self.info.source_range),
            interpolation=_ENCODE_SCALER,
        )

    def _merge(self, frame: np.ndarray, original: SourceFrame):
        """The decoded planes with only the pixels that differ from `original.image`
        replaced: untouched pixels reach the encoder bit for bit as decoded."""
        import av

        changed = np.any(frame != original.image, axis=2)
        planes = original.planes
        if changed.any():
            converted = self._convert(frame).to_ndarray()
            planes = planes.copy()
            h, w = changed.shape
            planes[:h][changed] = converted[:h][changed]
            block = changed.reshape(h // 2, 2, w // 2, 2).any(axis=(1, 3))
            for top in (h, h + h // 4):   # U, then V
                dst = planes[top:top + h // 4].reshape(h // 2, w // 2)
                dst[block] = converted[top:top + h // 4].reshape(h // 2, w // 2)[block]
        return av.VideoFrame.from_ndarray(planes, format=self._pix_fmt)

    def write(self, frame: np.ndarray, pts: Optional[int] = None, original: Optional[SourceFrame] = None) -> None:
        """Encode `frame`. With `original` (the decoded frame it was made from), pixels
        the frame did not change are copied from the decoded planes instead of converted."""
        if pts is None or (self._last_pts is not None and pts <= self._last_pts):
            pts = 0 if self._last_pts is None else self._last_pts + self._step
        self._last_pts = pts
        if original is not None and original.planes is not None and original.image.shape == frame.shape:
            out = self._merge(frame, original)
        else:
            out = self._convert(frame)
        out.pts = pts
        out.time_base = self.info.time_base
        try:
            for packet in self._stream.encode(out):
                self._container.mux(packet)
        except Exception as exc:
            raise RuntimeError(tr("视频编码失败：{error}", error=exc)) from exc
        self.frames_written += 1

    def close(self) -> Path:
        try:
            for packet in self._stream.encode(None):
                self._container.mux(packet)
        finally:
            self._container.close()
        self._mux_streams()
        return self.output

    def abort(self) -> None:
        try:
            self._container.close()
        except Exception:  # already broken; only the temp file matters now
            pass
        self.temp_video.unlink(missing_ok=True)

    def _mux_streams(self) -> None:
        if self.source is None:
            self.temp_video.replace(self.output)
            return
        base = [ensure_ffmpeg(), "-y", "-loglevel", "error", "-i", str(self.temp_video), "-i", str(self.source),
                "-map", "0:v:0", "-map", "1:a?", "-map", "1:s?", "-map_metadata", "1", "-map_chapters", "1",
                "-c:v", "copy"]
        if self.deep:
            base += ["-tag:v", "hvc1"]
        attempts = (
            ["-c:a", "copy", "-c:s", "mov_text"],
            ["-c:a", "aac", "-b:a", "192k", "-c:s", "mov_text"],
            ["-c:a", "aac", "-b:a", "192k", "-sn"],   # picture-based subtitles cannot go into MP4
        )
        for extra in attempts:
            result = subprocess.run(base + extra + ["-movflags", "+faststart", str(self.output)], capture_output=True)
            if result.returncode == 0:
                self.temp_video.unlink(missing_ok=True)
                return
            LOGGER.warning("合并音轨/字幕（%s）失败：%s", " ".join(extra), result.stderr.decode(errors="ignore").strip())
        raise RuntimeError(tr("无法把原音轨合并回成品视频。"))
