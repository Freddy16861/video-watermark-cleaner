"""Video reading/writing helpers built on OpenCV (decode) and ffmpeg (encode + audio)."""

from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional

import cv2
import numpy as np

from .i18n import tr

LOGGER = logging.getLogger(__name__)


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    frame_count: int


def ensure_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError(tr("找不到 ffmpeg，请先安装并加入 PATH（例如 winget install Gyan.FFmpeg）。"))
    return exe


def probe(path: Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(tr("无法打开视频：{path}", path=path))
    info = VideoInfo(
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        fps=float(cap.get(cv2.CAP_PROP_FPS)) or 25.0,
        frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0,
    )
    cap.release()
    return info


def iter_frames(path: Path, start: int = 0) -> Iterator[np.ndarray]:
    """Yield BGR frames from `start` to the end of the video."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(tr("无法打开视频：{path}", path=path))
    try:
        if start:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def read_frames(path: Path, start: int, count: int) -> List[np.ndarray]:
    frames: List[np.ndarray] = []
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


class H264Writer:
    """Pipe raw BGR frames into ffmpeg (libx264), then copy the source audio track in.

    The video is first written to `<output>.video.mp4`; `close()` muxes the original
    audio (stream copy, falling back to AAC) into the final file.
    """

    def __init__(self, output: Path, width: int, height: int, fps: float,
                 audio_source: Optional[Path] = None, crf: int = 16, preset: str = "medium") -> None:
        self.output = Path(output)
        self.audio_source = audio_source
        self.temp_video = self.output.with_name(self.output.stem + ".video.mp4")
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.frames_written = 0
        command = [
            ensure_ffmpeg(), "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps:.6f}",
            "-i", "-",
            "-an", "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(self.temp_video),
        ]
        self._stderr = open(self.output.with_name(self.output.stem + ".ffmpeg.log"), "wb")
        self._proc = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=self._stderr)

    def write(self, frame: np.ndarray) -> None:
        assert self._proc.stdin is not None
        try:
            self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        except BrokenPipeError as exc:
            raise RuntimeError(tr("ffmpeg 编码中断，详见 {log}", log=self._stderr.name)) from exc
        self.frames_written += 1

    def close(self) -> Path:
        assert self._proc.stdin is not None
        self._proc.stdin.close()
        code = self._proc.wait()
        self._stderr.close()
        log_path = Path(self._stderr.name)
        if code != 0:
            raise RuntimeError(tr("ffmpeg 编码失败（退出码 {code}），详见 {log}", code=code, log=log_path))
        log_path.unlink(missing_ok=True)
        self._mux_audio()
        return self.output

    def abort(self) -> None:
        if self._proc.poll() is None:
            self._proc.kill()
            self._proc.wait()
        self._stderr.close()
        self.temp_video.unlink(missing_ok=True)

    def _mux_audio(self) -> None:
        if self.audio_source is None:
            self.temp_video.replace(self.output)
            return
        base = [ensure_ffmpeg(), "-y", "-loglevel", "error", "-i", str(self.temp_video), "-i", str(self.audio_source),
                "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy"]
        for audio_args in (["-c:a", "copy"], ["-c:a", "aac", "-b:a", "192k"]):
            result = subprocess.run(base + audio_args + ["-shortest", "-movflags", "+faststart", str(self.output)],
                                    capture_output=True)
            if result.returncode == 0:
                self.temp_video.unlink(missing_ok=True)
                return
            LOGGER.warning("音频合并（%s）失败：%s", audio_args[1], result.stderr.decode(errors="ignore").strip())
        raise RuntimeError(tr("无法把原音轨合并回成品视频。"))
