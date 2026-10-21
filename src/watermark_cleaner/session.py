from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional
from uuid import uuid4


@dataclass
class SessionData:
    session_id: str
    directory: Path
    video_path: Path
    metadata_path: Path
    mask_path: Optional[Path] = None

    def load_metadata(self) -> Dict[str, Any]:
        if not self.metadata_path.exists():
            return {}
        return json.loads(self.metadata_path.read_text(encoding="utf-8"))

    def save_metadata(self, data: Dict[str, Any]) -> None:
        self.metadata_path.write_text(json.dumps(data), encoding="utf-8")


class SessionManager:
    def __init__(self, base_dir: Optional[Path] = None) -> None:
        if base_dir is None:
            base_dir = Path(tempfile.gettempdir()) / "watermark_cleaner_sessions"
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def create(self) -> SessionData:
        session_id = uuid4().hex
        directory = self.base_dir / session_id
        directory.mkdir(parents=True, exist_ok=True)
        video_path = directory / "input_video.mp4"
        metadata_path = directory / "meta.json"
        return SessionData(session_id=session_id, directory=directory, video_path=video_path, metadata_path=metadata_path)

    def load(self, session_id: str) -> SessionData:
        directory = self.base_dir / session_id
        if not directory.exists():
            raise FileNotFoundError(f"Session {session_id} not found.")
        metadata_path = directory / "meta.json"
        video_path = None
        if metadata_path.exists():
            try:
                meta = json.loads(metadata_path.read_text(encoding="utf-8"))
                filename = meta.get("video_filename")
                if filename:
                    candidate = directory / filename
                    if candidate.exists():
                        video_path = candidate
            except json.JSONDecodeError:
                pass
        if video_path is None:
            video_path = next(directory.glob("input_video.*"), None)
        if video_path is None:
            video_path = directory / "input_video.mp4"
        mask_path = next(directory.glob("mask.*"), None)
        session = SessionData(
            session_id=session_id,
            directory=directory,
            video_path=video_path,
            metadata_path=metadata_path,
            mask_path=mask_path,
        )
        return session

    def cleanup(self, session_id: str) -> None:
        directory = self.base_dir / session_id
        shutil.rmtree(directory, ignore_errors=True)
