"""Video reading/writing: PyAV decodes and encodes frame by frame with the source timestamps,
ffmpeg then copies the source's audio tracks, subtitles, chapters and metadata in.

- Every frame keeps its own timestamp, so variable-frame-rate video (phones, screen
  recordings) stays in sync and no frame is dropped or duplicated.
- Frame `i` means the i-th frame in presentation order; an index of packet timestamps
  makes seeking to it exact.
- Rotated video (phone portrait) is turned upright, like a player shows it.
- Sources above 8 bits per channel (10-bit, HDR) are read as 16-bit frames and written as
  10-bit HEVC with the source's colour tags; only watermark pixels pass through 8 bits.
- The encoder is the first one that works on this machine: x264 / x265 where the FFmpeg
  build has them (GPL), else the graphics card's (NVIDIA, Intel, AMD) or Windows' own.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import threading
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
from av.video.reformatter import Interpolation

from . import paths
from .i18n import tr

LOGGER = logging.getLogger(__name__)

# AVColorSpace values (libavutil/pixfmt.h) → swscale coefficient names.
_MATRIX = {1: "ITU709", 4: "FCC", 5: "ITU601", 6: "ITU601", 7: "SMPTE240M", 9: "BT2020", 10: "BT2020"}
_MATRIX_TAG = {"ITU709": 1, "FCC": 4, "ITU601": 6, "SMPTE240M": 7, "BT2020": 9}
_RANGE_MPEG, _RANGE_JPEG = 1, 2


# swscale settings with the smallest YUV 4:2:0 -> RGB -> YUV 4:2:0 round-trip error
# (measured on detailed footage). Only watermark pixels take that trip: VideoWriter
# hands every other pixel to the encoder exactly as it was decoded.
_DECODE_SCALER = Interpolation.BILINEAR
_ENCODE_SCALER = Interpolation.AREA | Interpolation.ACCURATE_RND


def _output_format(info: "VideoInfo") -> str:
    return "yuv420p10le" if info.deep else "yuv420p"


@dataclass(frozen=True)
class _Encoder:
    name: str
    pix_fmt: str                                     # frames are repacked to this layout (lossless)
    options: Callable[[int, str], Dict[str, str]]    # (x264-style CRF, x264 preset) -> encoder options

    @property
    def deep(self) -> bool:
        return self.pix_fmt in ("yuv420p10le", "p010le")

    @property
    def hevc(self) -> bool:
        return self.name in ("libx265", "hevc_nvenc", "hevc_qsv", "hevc_amf")


_NVENC = {"rc": "vbr", "b": "0", "maxrate": "400M", "preset": "p6", "tune": "hq", "spatial_aq": "1"}


def _amf(crf: int, **extra: str) -> Dict[str, str]:
    return {"rc": "cqp", "qp_i": str(max(0, crf - 1)), "qp_p": str(crf + 1), "quality": "quality", **extra}


# Best first, by output depth. Each encoder's quality setting is matched to x264 / x265 at
# the same CRF (equal or higher PSNR on 1080p footage). libx264 / libx265 are GPL and only
# exist in GPL builds of FFmpeg; without them the graphics card's encoder or Windows' own
# H.264 encoder (Media Foundation) takes over. Intel QSV settings are untested estimates.
_ENCODERS: Dict[bool, Tuple[_Encoder, ...]] = {
    False: (
        _Encoder("libx264", "yuv420p", lambda crf, preset: {"crf": str(crf), "preset": preset}),
        _Encoder("h264_nvenc", "yuv420p", lambda crf, _: {**_NVENC, "cq": str(max(1, round(crf * 1.25 - 1)))}),
        _Encoder("h264_qsv", "nv12", lambda crf, _: {"global_quality": str(max(1, crf)), "preset": "slower"}),
        _Encoder("h264_amf", "nv12", lambda crf, _: _amf(crf, qp_b=str(crf + 3))),
        _Encoder("h264_mf", "nv12", lambda crf, _: {"rate_control": "quality",
                                                     "quality": str(min(100, max(1, round(154 - 3.6 * crf))))}),
    ),
    True: (
        _Encoder("libx265", "yuv420p10le",
                 lambda crf, preset: {"crf": str(crf), "preset": preset, "x265-params": "log-level=error"}),
        _Encoder("hevc_nvenc", "p010le", lambda crf, _: {**_NVENC, "cq": str(crf + 2), "profile": "main10"}),
        _Encoder("hevc_qsv", "p010le",
                 lambda crf, _: {"global_quality": str(max(1, crf)), "preset": "slower", "profile": "main10"}),
        _Encoder("hevc_amf", "p010le", lambda crf, _: _amf(crf, profile="main10")),
    ),
}
_OPENS: Dict[Tuple[str, int, int], bool] = {}   # encoders that opened at a size (failures are retried)


def _opens(encoder: _Encoder, options: Dict[str, str], width: int, height: int, rate: Fraction) -> bool:
    import av

    key = (encoder.name, width, height)
    if key in _OPENS:
        return True
    try:
        cc = av.CodecContext.create(encoder.name, "w")
        cc.width, cc.height, cc.pix_fmt = width, height, encoder.pix_fmt
        cc.time_base, cc.framerate = 1 / rate, rate
        cc.options = options
        cc.open()
    except Exception as exc:  # not in this FFmpeg build, no such graphics card, size not supported...
        LOGGER.info("视频编码器 %s 不可用：%s", encoder.name, exc)
        return False
    _OPENS[key] = True
    return True


def _choose_encoder(info: "VideoInfo", rate: Fraction, crf: int, preset: str) -> Tuple[_Encoder, Dict[str, str]]:
    """The first encoder that opens for this video. A 10-bit source falls back to 8-bit H.264
    when no 10-bit encoder works. WMC_ENCODERS (comma-separated names) narrows and orders
    the choice, e.g. to test a build without x264."""
    wanted = [n.strip() for n in os.environ.get("WMC_ENCODERS", "").split(",") if n.strip()]
    for deep in ((True, False) if info.deep else (False,)):
        candidates = _ENCODERS[deep]
        if wanted:
            candidates = sorted((e for e in candidates if e.name in wanted), key=lambda e: wanted.index(e.name))
        for encoder in candidates:
            options = encoder.options(crf, preset)
            if _opens(encoder, options, info.width, info.height, rate):
                if info.deep and not deep:
                    LOGGER.warning("没有可用的 10-bit 编码器，改为输出 8-bit H.264。")
                return encoder, options
    raise RuntimeError(tr("找不到可用的视频编码器。"))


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
    bundled = paths.PROJECT_ROOT / "tools" / "ffmpeg.exe"   # shipped with the Windows release
    exe = str(bundled) if bundled.is_file() else shutil.which("ffmpeg")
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

        rate = Fraction(info.fps or 25).limit_denominator(1001000)
        encoder, options = _choose_encoder(info, rate, crf, preset)
        self.encoder = encoder.name
        self._hevc = encoder.hevc
        self._enc_fmt = encoder.pix_fmt
        # frames are built in planar 4:2:0 at the encoder's depth, then repacked for it
        self._pix_fmt = "yuv420p10le" if encoder.deep else "yuv420p"
        self._pass_through = self._pix_fmt == _output_format(info)
        LOGGER.info("视频编码器：%s %s", encoder.name, options)

        self._container = av.open(str(self.temp_video), "w")
        stream = self._container.add_stream(encoder.name, rate=rate)
        stream.width, stream.height = info.width, info.height
        stream.pix_fmt = encoder.pix_fmt
        stream.time_base = info.time_base
        stream.codec_context.time_base = info.time_base
        stream.codec_context.framerate = rate
        stream.options = options
        cc = stream.codec_context
        # An untagged source is tagged with the matrix it was decoded with. Encoders differ in
        # what they write (AMD tags BT.709 on its own, Windows' encoder writes nothing), so
        # the tags are also set on the bitstream when the streams are merged.
        self._tags = {"video_full_range_flag": int(info.source_range == _RANGE_JPEG),
                      "matrix_coefficients": info.colors.get("colorspace", 2) if info.colors.get("colorspace", 2) != 2
                      else _MATRIX_TAG.get(info.matrix, 2),
                      "colour_primaries": info.colors.get("color_primaries", 2),
                      "transfer_characteristics": info.colors.get("color_trc", 2)}
        cc.color_range = info.source_range   # same range as the source, so its planes can pass through
        cc.colorspace = self._tags["matrix_coefficients"]
        cc.color_primaries = self._tags["colour_primaries"]
        cc.color_trc = self._tags["transfer_characteristics"]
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
        if (self._pass_through and original is not None and original.planes is not None
                and original.image.shape == frame.shape):
            out = self._merge(frame, original)
        else:
            out = self._convert(frame)
        if out.format.name != self._enc_fmt:
            out = out.reformat(format=self._enc_fmt)   # same samples, different layout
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
        tags = ":".join(f"{k}={v}" for k, v in self._tags.items() if v != 2 or k == "video_full_range_flag")
        base += ["-bsf:v", f"{'hevc' if self._hevc else 'h264'}_metadata={tags}"]
        if self._hevc:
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
