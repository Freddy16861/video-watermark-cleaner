"""Glue between sessions, SAM tracking and engines, shared by the web app."""

from __future__ import annotations

import threading
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .engines import Engine, create_engine
from .masking import MaskTrack
from .session import SessionData
from .tracking import Prompt, SamTracker
from .video_io import probe

ProgressFn = Callable[[float], None]


class EnginePool:
    """Keeps one loaded engine per name; each engine is used by one thread at a time.

    Switching to a different engine unloads the others to free VRAM.
    """

    def __init__(self) -> None:
        self._engines: Dict[Tuple[str, tuple], Engine] = {}
        self._locks: Dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def lock(self, name: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(name, threading.Lock())

    def get(self, name: str, **options) -> Engine:
        """Call while holding `lock(name)`."""
        key = (name, tuple(sorted(options.items())))
        with self._guard:
            engine = self._engines.get(key)
            stale = [k for k in self._engines if k != key]
        for k in stale:
            other_lock = self.lock(k[0]) if k[0] != name else None
            if other_lock is None or other_lock.acquire(blocking=False):
                try:
                    with self._guard:
                        old = self._engines.pop(k, None)
                    if old is not None:
                        old.unload()
                finally:
                    if other_lock is not None:
                        other_lock.release()
        if engine is None:
            engine = create_engine(name, **options)
            with self._guard:
                self._engines[key] = engine
        return engine


def object_prompt(obj: dict) -> Prompt:
    prompt = obj.get("prompt") or {}
    return Prompt(
        frame_index=int(prompt.get("frame_index", 0)),
        points=[(float(x), float(y), bool(p)) for x, y, p in prompt.get("points", [])],
        box=tuple(prompt["box"]) if prompt.get("box") else None,
    )


def build_track(session: SessionData, object_ids: List[str],
                progress: Optional[Callable[[str, float], None]] = None,
                cancelled: Optional[Callable[[], bool]] = None) -> MaskTrack:
    """Combine the selected objects into one MaskTrack (tracking moving ones with SAM)."""
    objects = {o["id"]: o for o in session.objects()}
    chosen = [objects[i] for i in object_ids if i in objects]
    if not chosen:
        raise ValueError("请至少选择一个水印区域。")
    info = probe(session.video_path)

    static = np.zeros((info.height, info.width), np.uint8)
    moving: List[dict] = []
    for obj in chosen:
        if obj.get("track") and obj.get("prompt"):
            moving.append(obj)
        else:
            static = np.maximum(static, session.load_mask(obj["id"]))
    if not moving:
        return MaskTrack.from_static(static)

    tracks: List[MaskTrack] = []
    for n, obj in enumerate(moving, 1):
        label = f"跟踪移动水印 {n}/{len(moving)}"
        tracker = SamTracker.shared()
        tracks.append(tracker.track(
            session.video_path, object_prompt(obj),
            progress=lambda done, total, label=label: progress and progress(label, done / max(total, 1)),
            cancelled=cancelled,
        ))
    combined = MaskTrack(height=info.height, width=info.width)
    length = max(len(t) for t in tracks)
    for i in range(length):
        mask = static.copy()
        for t in tracks:
            mask = np.maximum(mask, t.get(i))
        combined.append(mask)
    return combined
