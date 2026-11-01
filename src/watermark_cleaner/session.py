"""Per-upload working directories: the video, detected/selected watermark masks, metadata."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

import cv2
import numpy as np

from .i18n import tr

_ID = re.compile(r"^[0-9a-f]{32}$")
_OBJ_ID = re.compile(r"^[0-9a-f]{8,32}$")


@dataclass
class SessionData:
    session_id: str
    directory: Path

    @property
    def metadata_path(self) -> Path:
        return self.directory / "meta.json"

    @property
    def video_path(self) -> Path:
        name = self.load_metadata().get("video_filename") or "input_video.mp4"
        return self.directory / name

    def load_metadata(self) -> Dict[str, Any]:
        if not self.metadata_path.exists():
            return {}
        return json.loads(self.metadata_path.read_text(encoding="utf-8"))

    def save_metadata(self, data: Dict[str, Any]) -> None:
        tmp = self.metadata_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.metadata_path)

    # -- watermark objects (auto candidates and manual selections) ------------------

    def objects(self) -> List[Dict[str, Any]]:
        return self.load_metadata().get("objects", [])

    def mask_path(self, object_id: str) -> Path:
        if not _OBJ_ID.match(object_id):
            raise KeyError(object_id)
        return self.directory / f"mask_{object_id}.png"

    def save_mask(self, object_id: str, mask: np.ndarray) -> None:
        cv2.imwrite(str(self.mask_path(object_id)), np.where(mask > 0, 255, 0).astype(np.uint8))

    def load_mask(self, object_id: str) -> np.ndarray:
        mask = cv2.imread(str(self.mask_path(object_id)), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise KeyError(object_id)
        return mask

    def add_object(self, entry: Dict[str, Any], mask: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Add a watermark object; document objects (deleted structurally) have no mask."""
        if mask is not None:
            self.save_mask(entry["id"], mask)
        meta = self.load_metadata()
        meta.setdefault("objects", []).append(entry)
        self.save_metadata(meta)
        return entry

    def update_object(self, object_id: str, **changes: Any) -> Dict[str, Any]:
        meta = self.load_metadata()
        for obj in meta.get("objects", []):
            if obj["id"] == object_id:
                obj.update(changes)
                self.save_metadata(meta)
                return obj
        raise KeyError(object_id)

    def remove_object(self, object_id: str) -> None:
        meta = self.load_metadata()
        meta["objects"] = [o for o in meta.get("objects", []) if o["id"] != object_id]
        self.save_metadata(meta)
        self.mask_path(object_id).unlink(missing_ok=True)


class SessionManager:
    def __init__(self, base_dir: Optional[Path] = None, max_age_hours: float = 24.0) -> None:
        if base_dir is None:
            base_dir = Path(tempfile.gettempdir()) / "watermark_cleaner_sessions"
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._purge_older_than(max_age_hours * 3600)

    def _purge_older_than(self, seconds: float) -> None:
        cutoff = time.time() - seconds
        for child in self.base_dir.iterdir():
            if child.is_dir() and _ID.match(child.name) and child.stat().st_mtime < cutoff:
                shutil.rmtree(child, ignore_errors=True)

    def create(self) -> SessionData:
        session_id = uuid4().hex
        directory = self.base_dir / session_id
        directory.mkdir(parents=True, exist_ok=True)
        return SessionData(session_id=session_id, directory=directory)

    def load(self, session_id: str) -> SessionData:
        if not _ID.match(session_id or ""):
            raise FileNotFoundError(tr("无效的会话编号。"))
        directory = self.base_dir / session_id
        if not directory.exists():
            raise FileNotFoundError(tr("会话不存在或已过期，请重新上传视频。"))
        return SessionData(session_id=session_id, directory=directory)

    def cleanup(self, session_id: str) -> None:
        if _ID.match(session_id or ""):
            shutil.rmtree(self.base_dir / session_id, ignore_errors=True)
