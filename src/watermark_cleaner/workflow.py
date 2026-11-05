"""Glue between sessions, SAM tracking and engines, shared by the web app."""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .engines import Engine, create_engine
from .i18n import tr
from .image_io import IMAGE_SUFFIXES, read_image
from .masking import MaskTrack, combine_tracks
from .session import SessionData
from .tracking import Prompt, SamTracker
from .video_io import probe, read_frame

VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".flv", ".ts"}
PDF_SUFFIXES = {".pdf"}
DOCX_SUFFIXES = {".docx"}
WORD_LEGACY_SUFFIXES = {".doc", ".wps", ".rtf"}   # converted to .docx with Microsoft Word


def media_of(suffix: str) -> Optional[str]:
    suffix = suffix.lower()
    if suffix in VIDEO_SUFFIXES:
        return "video"
    if suffix in IMAGE_SUFFIXES:
        return "image"
    if suffix in PDF_SUFFIXES:
        return "pdf"
    if suffix in DOCX_SUFFIXES | WORD_LEGACY_SUFFIXES:
        return "docx"
    return None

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

    def release_all(self) -> None:
        """Unload every engine not in use (after its files were replaced, say)."""
        with self._guard:
            keys = list(self._engines)
        for k in keys:
            lock = self.lock(k[0])
            if lock.acquire(blocking=False):
                try:
                    with self._guard:
                        old = self._engines.pop(k, None)
                    if old is not None:
                        old.unload()
                finally:
                    lock.release()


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
    """Combine the selected objects into one MaskTrack (tracking moving ones with SAM,
    and masking timed ones only on the frames they are shown on)."""
    objects = {o["id"]: o for o in session.objects()}
    chosen = [objects[i] for i in object_ids if i in objects]
    if not chosen:
        raise ValueError("请至少选择一个水印区域。")
    info = probe(session.video_path)

    static = np.zeros((info.height, info.width), np.uint8)
    moving: List[dict] = []
    timed: List[Tuple[np.ndarray, List[List[int]]]] = []
    for obj in chosen:
        if obj.get("track") and obj.get("prompt"):
            moving.append(obj)
        elif obj.get("frames"):
            timed.append((session.load_mask(obj["id"]), obj["frames"]))
        else:
            static = np.maximum(static, session.load_mask(obj["id"]))
    if not moving and not timed:
        return MaskTrack.from_static(static)

    tracks: List[MaskTrack] = []
    for n, obj in enumerate(moving, 1):
        label = tr("跟踪移动水印 {n}/{total}", n=n, total=len(moving))
        tracker = SamTracker.shared()
        tracks.append(tracker.track(
            session.video_path, object_prompt(obj),
            progress=lambda done, total, label=label: progress and progress(label, done / max(total, 1)),
            cancelled=cancelled,
        ))
    return combine_tracks(static, timed, tracks, info.frame_count)


def shown_at(obj: dict, index: int) -> bool:
    """Whether a video object's watermark is on frame `index` (objects found on part of
    the video carry the frame ranges they are shown in)."""
    ranges = obj.get("frames")
    return not ranges or any(a <= index < b for a, b in ranges)


# -- stills and documents ---------------------------------------------------------------

class _DocumentCache:
    """Keeps a few parsed PDFs open (parsing a large PDF on every request is slow)."""

    def __init__(self, size: int = 4) -> None:
        self._items: "OrderedDict[str, object]" = OrderedDict()
        self._size = size
        self._guard = threading.Lock()

    def pdf(self, session: SessionData):
        from .documents.pdf_doc import PdfDocument

        with self._guard:
            doc = self._items.get(session.session_id)
            if doc is None:
                doc = PdfDocument(session.video_path)
                self._items[session.session_id] = doc
                while len(self._items) > self._size:
                    _, old = self._items.popitem(last=False)
                    old.close()
            self._items.move_to_end(session.session_id)
            return doc


DOCUMENTS = _DocumentCache()


def session_media(session: SessionData) -> str:
    return session.load_metadata().get("media", "video")


def docx_pages_pdf(session: SessionData, ids: Optional[List[str]] = None,
                   replacements: Optional[Dict[str, bytes]] = None, variant: str = "") -> Path:
    """Word's own rendering of the document (optionally with watermarks `ids` removed and
    pictures swapped for `replacements`; `variant` names what produced them), as PDF."""
    from .documents.docx_doc import DocxDocument, word_export_pdf

    if not ids and not replacements:
        target = session.directory / "pages_original.pdf"
        if not target.exists():
            word_export_pdf(session.video_path, target)
        return target
    digest = hashlib.sha1((",".join(sorted(ids or [])) + "|" + variant).encode()).hexdigest()[:12]
    target = session.directory / f"pages_{digest}.pdf"
    if not target.exists():
        cleaned = session.directory / f"clean_{digest}.docx"
        doc = DocxDocument(session.video_path)
        try:
            doc.write_clean(cleaned, set(ids or []), replacements)
        finally:
            doc.close()
        word_export_pdf(cleaned, target)
    return target


def render_pdf_file(path: Path, index: int, dpi: float) -> np.ndarray:
    from .documents.pdf_doc import render_file

    return render_file(path, index, dpi)


def load_still(session: SessionData, index: int = 0, keys: Tuple[str, ...] = ()) -> np.ndarray:
    """The picture the user draws on: a video frame, the image, or a rendered page."""
    from .documents.pdf_doc import VIEW_DPI

    media = session_media(session)
    if media == "image":
        return read_image(session.video_path)[0]
    if media == "pdf":
        doc = DOCUMENTS.pdf(session)
        with doc.lock:
            return doc.render(min(max(0, index), doc.page_count - 1), keys)
    if media == "docx":
        return render_pdf_file(docx_pages_pdf(session, list(keys) or None), index, VIEW_DPI)
    return read_frame(session.video_path, max(0, index))


def split_selection(session: SessionData, object_ids: List[str]) -> Tuple[List[dict], List[dict]]:
    """(structural document objects, pixel-mask objects) among the selected ids."""
    objects = {o["id"]: o for o in session.objects()}
    chosen = [objects[i] for i in object_ids if i in objects]
    return [o for o in chosen if o.get("kind") == "struct"], [o for o in chosen if o.get("kind") != "struct"]


def still_mask(session: SessionData, objects: List[dict], page: int, shape: Tuple[int, int]) -> np.ndarray:
    """Union of pixel masks that apply to `page`, resized to `shape` (h, w).

    PDF selections are drawn on one page; with `track` on they apply to every page of
    the same shape (the watermark sits at the same place on each page, scaled with the
    page). Pages with another aspect ratio (landscape, rotated) are left alone.
    """
    h, w = shape
    mask = np.zeros((h, w), np.uint8)
    for obj in objects:
        if not obj.get("track") and int(obj.get("page", 0)) != page:
            continue
        m = session.load_mask(obj["id"])
        if abs(m.shape[1] / m.shape[0] - w / h) > 0.03 * (w / h):
            continue
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        mask = np.maximum(mask, m)
    return mask


def raster_pages(objects: List[dict], count: int) -> List[int]:
    if any(o.get("track") for o in objects):
        return list(range(count))
    return sorted({int(o.get("page", 0)) for o in objects if 0 <= int(o.get("page", 0)) < count})


# -- automatic finding on stills (Florence-2 + confirmation, see still_detect) --------------

AUTO_PAGE_LIMIT = 12      # scanned pages compared / pictures checked per document


def _entry(label: str, finding, mask: np.ndarray, **extra) -> Tuple[dict, np.ndarray]:
    x, y, w, h = cv2.boundingRect((mask > 0).astype(np.uint8))
    detail = tr("AI 识别") + " · " + tr("已确认" if finding.confirmed else "未确认，预览后再决定")
    entry = {"id": uuid4_hex(), "kind": "auto", "label": label, "detail": detail,
             "bbox": [int(x), int(y), int(w), int(h)], "area": int((mask > 0).sum()), "score": None,
             "track": False, "prompt": None, "refined": True, "preselect": bool(finding.confirmed), "page": 0}
    entry.update(extra)
    return entry, mask


def uuid4_hex() -> str:
    import uuid

    return uuid.uuid4().hex[:16]


def find_on_image(session: SessionData) -> List[Tuple[dict, np.ndarray]]:
    from .still_detect import find_in_image

    image = read_image(session.video_path)[0]
    found = []
    for n, f in enumerate(find_in_image(image), 1):
        found.append(_entry(f"{f.label} {n}", f, f.mask))
    return found


def _clock(frame: int, fps: float) -> str:
    seconds = frame / fps
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def find_on_video(session: SessionData, cancelled: Optional[Callable[[], bool]] = None) -> List[Tuple[dict, np.ndarray]]:
    """Watermarks on a video, found by AI on sampled frames (see video_detect): static ones
    with the frame ranges they are shown in, moving ones as objects to track."""
    from .video_detect import find_in_video

    info = probe(session.video_path)
    fps = info.fps or 25.0
    findings = list(find_in_video(session.video_path, cancelled=cancelled))
    # Named by where they sit, so one watermark that jumps corners reads as such; a number
    # is added only when two findings would share a name.
    labels = [tr("移动水印") if f.moving else
              tr("{what}（{where}）", what=_finding_label(f), where=_position(f.box, info.width, info.height))
              for f in findings]
    found = []
    for n, (f, label) in enumerate(zip(findings, labels), 1):
        if labels.count(label) > 1:
            label = f"{label} {labels[:n].count(label)}"
        entry, mask = _entry(label, f, f.mask)
        if f.moving:
            entry["detail"] += " · " + tr("会跟踪画面移动")
            entry.update(track=True, prompt={"frame_index": f.frame_index, "points": [],
                                             "box": [float(v) for v in f.box]})
        elif f.frames:
            shown = ", ".join(f"{_clock(a, fps)}–{_clock(b, fps)}" for a, b in f.frames)
            entry["detail"] += " · " + tr("出现在 {ranges}", ranges=shown)
            entry["frames"] = [[int(a), int(b)] for a, b in f.frames]
        found.append((entry, mask))
    return found


def _position(box, width: int, height: int) -> str:
    """Where a box sits in the frame, in words (by its centre, in thirds)."""
    x0, y0, x1, y1 = box
    col = min(2, int(3 * (x0 + x1) / 2 / max(width, 1)))
    row = min(2, int(3 * (y0 + y1) / 2 / max(height, 1)))
    return tr([["左上角", "顶部", "右上角"], ["左侧", "中间", "右侧"], ["左下角", "底部", "右下角"]][row][col])


def _finding_label(f) -> str:
    from .still_detect import Finding

    return Finding(f.box, f.kind, f.confirmed).label


def find_on_pdf(session: SessionData) -> List[Tuple[dict, np.ndarray]]:
    """Scanned PDFs: watermarks repeated on the page images. Other PDFs: watermarks inside
    their pictures (photos, illustrations)."""
    from .still_detect import find_in_image, find_in_pages

    doc = DOCUMENTS.pdf(session)
    found = []
    with doc.lock:
        scanned = doc.looks_scanned()
        count = doc.page_count
        if scanned:
            pages = [doc.render(i) for i in range(min(count, AUTO_PAGE_LIMIT))]
        else:
            pictures = []
            seen = set()
            for index in range(min(count, 30)):
                view = doc.page_size(index)[::-1]
                for pl in doc.placements(index):
                    share = (pl.footprint(view) > 0).mean()
                    if pl.xref in seen or share < 0.02 or min(pl.width, pl.height) < 96:
                        continue
                    seen.add(pl.xref)
                    try:
                        image, _alpha, _gray = doc.image(pl.xref)
                    except RuntimeError:  # an encoding the image decoder can't read
                        continue
                    pictures.append((index, pl, view, image))
                    if len(pictures) >= AUTO_PAGE_LIMIT:
                        break
                if len(pictures) >= AUTO_PAGE_LIMIT:
                    break
    if scanned:
        for n, (index, f) in enumerate(find_in_pages(pages), 1):
            every = f.kind == "repeated" or count > 1
            found.append(_entry(f"{f.label} {n}", f, f.mask, page=index, track=every))
        return found
    for index, pl, view, image in pictures:
        scale = min(1.0, 1600 / max(image.shape[:2]))
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
        for f in find_in_image(small):
            local = cv2.resize(f.mask, (pl.width, pl.height), interpolation=cv2.INTER_NEAREST)
            mask = pl.to_page(local, view)
            if not (mask > 0).any():
                continue
            found.append(_entry(tr("第 {page} 页插图里的{label}", page=index + 1, label=f.label), f, mask, page=index))
    return found


def find_on_docx(session: SessionData) -> List[Tuple[dict, np.ndarray]]:
    """Watermarks inside the document's pictures (masks are in the picture's own pixels)."""
    from .documents.docx_doc import DocxDocument
    from .still_detect import find_in_image

    doc = DocxDocument(session.video_path)
    try:
        pictures = [(name, doc.read_part(name)) for name in doc.pictures(AUTO_PAGE_LIMIT)]
    finally:
        doc.close()
    found = []
    for name, data in pictures:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        for f in find_in_image(image):
            entry, mask = _entry(tr("插图 {name} 里的{label}", name=Path(name).name, label=f.label), f, f.mask)
            entry.update({"kind": "media", "key": name})
            entry["detail"] += " · " + tr("修补后放回文档")
            found.append((entry, mask))
    return found


def docx_replacements(session: SessionData, objects: List[dict], clean: Callable[[np.ndarray, np.ndarray], np.ndarray]
                      ) -> Dict[str, bytes]:
    """Cleaned bytes of the pictures that the selected media objects mark."""
    from .documents.docx_doc import DocxDocument
    from .image_io import encode_image

    by_part: Dict[str, np.ndarray] = {}
    for obj in objects:
        m = session.load_mask(obj["id"])
        by_part[obj["key"]] = m if obj["key"] not in by_part else np.maximum(by_part[obj["key"]], m)
    doc = DocxDocument(session.video_path)
    try:
        out = {}
        for name, mask in by_part.items():
            data = doc.read_part(name)
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != mask.shape:
                continue
            out[name] = encode_image(clean(image, mask), Path(name).suffix)
        return out
    finally:
        doc.close()
