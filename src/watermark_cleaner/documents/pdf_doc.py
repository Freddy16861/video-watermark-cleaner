"""PDF watermark removal.

Most PDF watermarks are separate objects drawn on top of (or under) the page: a text
block, an image or a form XObject repeated on every page, often rotated and translucent,
sometimes tagged as a watermark artifact, put in a "Watermark" layer or added as a
watermark annotation. Those are found by walking each page's content stream (pikepdf)
and deleted outright: the rest of the page is byte-for-byte untouched and text stays
selectable.

Watermarks burnt into scanned page images have no object to delete. Such pages are
rendered, inpainted like a still image and replaced by the cleaned image.
"""

from __future__ import annotations

import hashlib
import io
import math
import re
import threading
import zlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from ..i18n import tr

VIEW_DPI = 144                 # pages are shown, and selections are drawn, at this resolution
IDENTITY = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
WATERMARK_NAME = re.compile(r"water\s*mark|水印", re.I)

# Operators that put marks on the page. Only these are dropped inside a removed segment;
# state operators (q/Q, cm, gs, fonts, colours) are kept so later content draws as before.
_PATH_OPS = {"m", "l", "c", "v", "y", "h", "re"}
_PAINT_OPS = {"S", "s", "f", "F", "f*", "B", "B*", "b", "b*", "n", "W", "W*", "sh"}
_SHOW_OPS = {"Tj", "TJ", "'", '"'}
_DROPPABLE = _PATH_OPS | _PAINT_OPS | _SHOW_OPS | {"Do"}


def _pikepdf():
    try:
        import pikepdf
    except ImportError as exc:  # pragma: no cover - dependency hint
        raise RuntimeError(tr("未安装 pikepdf，请运行 pip install pikepdf pypdfium2")) from exc
    return pikepdf


def _pdfium():
    try:
        import pypdfium2
    except ImportError as exc:  # pragma: no cover - dependency hint
        raise RuntimeError(tr("未安装 pypdfium2，请运行 pip install pikepdf pypdfium2")) from exc
    return pypdfium2


def unavailable_reason() -> Optional[str]:
    try:
        import pikepdf  # noqa: F401
        import pypdfium2  # noqa: F401
    except ImportError:
        return tr("未安装 pikepdf / pypdfium2，请运行 pip install -r requirements.txt")
    return None


# -- rendering (PDFium) ----------------------------------------------------------------

# PDFium is not thread-safe: every call, on any document, goes through this lock.
_PDFIUM_LOCK = threading.RLock()


def _open_pdfium(source):
    """A PDFium document from a path or PDF bytes, with form fields ready to draw."""
    pdfium = _pdfium()
    with _PDFIUM_LOCK:
        doc = pdfium.PdfDocument(str(source) if isinstance(source, Path) else source)
        doc.init_forms()
        return doc


def _close_pdfium(doc) -> None:
    with _PDFIUM_LOCK:
        doc.close()


def _render_size(doc, index: int, dpi: float) -> Tuple[int, int]:
    """(width, height) of page `index` rendered at `dpi`, rotation applied."""
    with _PDFIUM_LOCK:
        page = doc[index]
        try:
            w, h = page.get_size()
        finally:
            page.close()
    return math.ceil(w * dpi / 72), math.ceil(h * dpi / 72)


def _render(doc, index: int, dpi: float, annots: bool = True) -> np.ndarray:
    """Page `index` as BGR pixels (rotation applied, crop box only)."""
    with _PDFIUM_LOCK:
        page = doc[index]
        try:
            bitmap = page.render(scale=dpi / 72, draw_annots=annots, may_draw_forms=annots)
            try:
                return np.array(bitmap.to_numpy()[..., :3])  # BGR; copied before the bitmap is freed
            finally:
                bitmap.close()
        finally:
            page.close()


def _words(doc, index: int) -> List[str]:
    with _PDFIUM_LOCK:
        page = doc[index]
        try:
            textpage = page.get_textpage()
            try:
                return textpage.get_text_range().split()
            finally:
                textpage.close()
        finally:
            page.close()


def render_file(path: Path, index: int, dpi: float) -> np.ndarray:
    """Page `index` (clamped) of the PDF at `path`, without opening it for editing."""
    doc = _open_pdfium(Path(path))
    try:
        with _PDFIUM_LOCK:
            count = len(doc)
        return _render(doc, min(max(0, index), count - 1), dpi)
    finally:
        _close_pdfium(doc)


def page_sizes(path: Path, dpi: float) -> List[List[int]]:
    """[width, height] of every page of the PDF at `path` rendered at `dpi`."""
    doc = _open_pdfium(Path(path))
    try:
        with _PDFIUM_LOCK:
            count = len(doc)
        return [list(_render_size(doc, i, dpi)) for i in range(count)]
    finally:
        _close_pdfium(doc)


# -- content stream analysis ----------------------------------------------------------

def _mul(m1: Sequence[float], m2: Sequence[float]) -> Tuple[float, ...]:
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (a1 * a2 + b1 * c2, a1 * b2 + b1 * d2, c1 * a2 + d1 * c2, c1 * b2 + d1 * d2,
            e1 * a2 + f1 * c2 + e2, e1 * b2 + f1 * d2 + f2)


def _diagonal(m: Sequence[float]) -> bool:
    """True when the matrix draws at a slant (not a multiple of 90 degrees)."""
    if abs(m[0]) + abs(m[1]) < 1e-9:
        return False
    angle = math.degrees(math.atan2(m[1], m[0])) % 90
    return min(angle, 90 - angle) > 3


@dataclass
class Segment:
    start: int        # first instruction index (inclusive)
    end: int          # last instruction index (inclusive)
    key: str
    kind: str         # text | image | form | marked
    slanted: bool = False
    translucent: bool = False


def _inherited(page_obj, name: str):
    node, depth = page_obj, 0
    while node is not None and depth < 32:
        if name in node:
            return node[name]
        node = node.get("/Parent")
        depth += 1
    return None


def _floats(operands) -> Tuple[float, ...]:
    return tuple(float(v) for v in operands)


def _box(page_obj, name: str) -> Optional[Tuple[float, float, float, float]]:
    try:
        x0, y0, x1, y1 = (float(v) for v in list(_inherited(page_obj, name))[:4])
    except Exception:  # missing or malformed
        return None
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


def _crop(page_obj) -> Tuple[float, float, float, float]:
    """The visible page area in user space: the crop box clipped to the media box."""
    media = _box(page_obj, "/MediaBox") or (0.0, 0.0, 612.0, 792.0)
    crop = _box(page_obj, "/CropBox") or media
    x0, y0 = max(crop[0], media[0]), max(crop[1], media[1])
    x1, y1 = min(crop[2], media[2]), min(crop[3], media[3])
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else media


def _rotation(page_obj) -> int:
    try:
        return int(_inherited(page_obj, "/Rotate") or 0) % 360
    except Exception:  # malformed
        return 0


def _to_view(page_obj, dpi: float) -> np.ndarray:
    """3x3 matrix: PDF user space -> pixels of the page rendered at `dpi`, the way PDFium
    draws it (crop box only, top-left origin, /Rotate applied)."""
    x0, y0, x1, y1 = _crop(page_obj)
    s = dpi / 72
    m = np.array([[s, 0, -x0 * s], [0, -s, y1 * s], [0, 0, 1]], np.float64)
    w, h = (x1 - x0) * s, (y1 - y0) * s
    rotation = _rotation(page_obj)
    turn = {90: [[0, -1, h], [1, 0, 0]], 180: [[-1, 0, w], [0, -1, h]], 270: [[0, 1, 0], [-1, 0, w]]}.get(rotation)
    if turn is not None:
        m = np.array(turn + [[0, 0, 1]], np.float64) @ m
    return m


def _affine(m: Sequence[float]) -> np.ndarray:
    """A PDF matrix (a b c d e f) as a 3x3 matrix acting on column vectors."""
    a, b, c, d, e, f = m
    return np.array([[a, c, e], [b, d, f], [0, 0, 1]], np.float64)


class _Walker:
    """Splits one page's instructions into removable segments with stable keys."""

    def __init__(self, pikepdf, resources, xobject_keys: Dict[Tuple[int, int], str]) -> None:
        self.p = pikepdf
        self.resources = resources if resources is not None else pikepdf.Dictionary()
        self.xobject_keys = xobject_keys

    def _lookup(self, category: str, name):
        group = self.resources.get(category)
        if group is None:
            return None
        return group.get(name)

    def _alpha(self, name) -> Optional[float]:
        state = self._lookup("/ExtGState", name)
        if state is None:
            return None
        values = [float(state[k]) for k in ("/ca", "/CA") if k in state]
        return min(values) if values else None

    def _xobject_key(self, xobj) -> str:
        ident = xobj.objgen
        if ident in self.xobject_keys and ident != (0, 0):
            return self.xobject_keys[ident]
        digest = hashlib.sha1()
        digest.update(str(xobj.get("/Subtype")).encode())
        try:
            digest.update(xobj.read_raw_bytes())
        except Exception:  # unreadable stream: fall back to identity
            digest.update(repr(ident).encode())
        key = "xobj:" + digest.hexdigest()[:16]
        if ident != (0, 0):
            self.xobject_keys[ident] = key
        return key

    def _marked_key(self, operator: str, operands) -> Optional[str]:
        tag = str(operands[0]) if operands else ""
        props = operands[1] if len(operands) > 1 else None
        if props is not None and isinstance(props, self.p.Name):
            props = self._lookup("/Properties", props)
        if props is not None and isinstance(props, self.p.Dictionary):
            if tag == "/Artifact" and str(props.get("/Subtype", "")) == "/Watermark":
                return "mark:artifact"
            if tag == "/OC":
                name = str(props.get("/Name", ""))
                if WATERMARK_NAME.search(name):
                    return "mark:layer:" + name
        if WATERMARK_NAME.search(tag):
            return "mark:tag:" + tag
        return None

    def walk(self, instructions) -> List[Segment]:
        segments: List[Segment] = []
        ctm, alpha = IDENTITY, 1.0
        stack: List[Tuple[Tuple[float, ...], float]] = []
        marked: List[Tuple[int, Optional[str]]] = []
        text_start: Optional[int] = None
        parts: List[bytes] = []
        tm = IDENTITY
        slanted = translucent = False

        for i, ins in enumerate(instructions):
            if isinstance(ins, self.p.ContentStreamInlineImage):
                continue
            op = str(ins.operator)
            args = ins.operands
            if op == "q":
                stack.append((ctm, alpha))
            elif op == "Q":
                if stack:
                    ctm, alpha = stack.pop()
            elif op == "cm" and len(args) == 6:
                ctm = _mul(_floats(args), ctm)
            elif op == "gs" and args:
                value = self._alpha(args[0])
                if value is not None:
                    alpha = value
            elif op in ("BDC", "BMC"):
                marked.append((i, self._marked_key(op, args)))
            elif op == "EMC":
                if marked:
                    start, key = marked.pop()
                    if key:
                        segments.append(Segment(start, i, key, "marked"))
            elif op == "BT":
                text_start, parts, tm = i, [], IDENTITY
                slanted = translucent = False
            elif op == "Tm" and len(args) == 6:
                tm = _floats(args)
            elif op in _SHOW_OPS:
                strings = []
                for arg in args:
                    if isinstance(arg, self.p.Array):
                        strings.extend(bytes(x) for x in arg if isinstance(x, self.p.String))
                    elif isinstance(arg, self.p.String):
                        strings.append(bytes(arg))
                parts.append(b"".join(strings))
                slanted = slanted or _diagonal(_mul(tm, ctm))
                translucent = translucent or alpha < 0.99
            elif op == "ET":
                if text_start is not None and any(p.strip() for p in parts):
                    key = "text:" + hashlib.sha1(b"\x00".join(parts)).hexdigest()[:16]
                    segments.append(Segment(text_start, i, key, "text", slanted, translucent))
                text_start = None
            elif op == "Do" and args:
                xobj = self._lookup("/XObject", args[0])
                if xobj is None:
                    continue
                kind = "image" if str(xobj.get("/Subtype")) == "/Image" else "form"
                segments.append(Segment(i, i, self._xobject_key(xobj), kind, _diagonal(ctm), alpha < 0.99))
        return segments


def _annot_key(annot) -> Optional[str]:
    subtype = str(annot.get("/Subtype", ""))
    if subtype == "/Watermark":
        return "annot:watermark"
    if subtype == "/Stamp":
        return "annot:stamp"
    return None


# -- candidates -------------------------------------------------------------------------

@dataclass
class Placement:
    """One raster image drawn on a page."""

    xref: Tuple[int, int]  # (object number, generation) of the image XObject
    width: int
    height: int
    to_view: np.ndarray   # 2x3 affine: image pixel -> rendered page pixel

    def footprint(self, shape: Tuple[int, int]) -> np.ndarray:
        corners = np.array([[0, 0], [self.width, 0], [self.width, self.height], [0, self.height]], np.float64)
        pts = corners @ self.to_view[:, :2].T + self.to_view[:, 2]
        mask = np.zeros(shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, np.round(pts).astype(np.int32), 255)
        return mask

    def to_image(self, view_mask: np.ndarray) -> np.ndarray:
        """A rendered-page mask in this image's own pixels."""
        return cv2.warpAffine(view_mask, self.to_view, (self.width, self.height),
                              flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)

    def to_page(self, image_mask: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
        """An image-pixel mask on the rendered page."""
        return cv2.warpAffine(image_mask, self.to_view, (shape[1], shape[0]), flags=cv2.INTER_NEAREST)


@dataclass
class Candidate:
    key: str
    kind: str
    pages: List[int]
    count: int
    slanted: bool
    translucent: bool
    preselect: bool
    label: str = ""
    detail: str = ""


@dataclass
class _Stats:
    kind: str
    pages: Set[int] = field(default_factory=set)
    count: int = 0
    slanted: bool = False
    translucent: bool = False
    size: Tuple[int, int] = (0, 0)


class PdfDocument:
    """One open PDF (pikepdf for editing, PDFium for rendering). Not thread-safe: use `lock`."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.p = _pikepdf()
        self.lock = threading.RLock()
        try:
            self.pdf = self.p.open(str(self.path))
        except self.p.PasswordError as exc:
            raise RuntimeError(tr("这个 PDF 有打开密码，请先解除密码再上传。")) from exc
        self.doc = _open_pdfium(self.path)
        self._xobject_keys: Dict[Tuple[int, int], str] = {}
        self._segments: Dict[int, List[Segment]] = {}

    def close(self) -> None:
        _close_pdfium(self.doc)
        self.pdf.close()

    @property
    def page_count(self) -> int:
        return len(self.pdf.pages)

    def page_size(self, index: int, dpi: float = VIEW_DPI) -> Tuple[int, int]:
        return _render_size(self.doc, index, dpi)

    # -- structure --------------------------------------------------------------------

    def _instructions(self, page):
        try:
            return self.p.parse_content_stream(page)
        except Exception:
            return []

    def _walker(self, page) -> _Walker:
        return _Walker(self.p, _inherited(page.obj, "/Resources"), self._xobject_keys)

    def segments(self, index: int) -> List[Segment]:
        if index not in self._segments:
            page = self.pdf.pages[index]
            self._segments[index] = self._walker(page).walk(self._instructions(page))
        return self._segments[index]

    def analyze(self, limit: int = 30) -> List[Candidate]:
        stats: Dict[str, _Stats] = {}
        n = self.page_count
        for index, page in enumerate(self.pdf.pages):
            for seg in self.segments(index):
                st = stats.setdefault(seg.key, _Stats(seg.kind))
                st.pages.add(index)
                st.count += 1
                st.slanted |= seg.slanted
                st.translucent |= seg.translucent
            for annot in page.obj.get("/Annots", []) or []:
                key = _annot_key(annot)
                if key:
                    st = stats.setdefault(key, _Stats("annot"))
                    st.pages.add(index)
                    st.count += 1

        candidates: List[Candidate] = []
        for key, st in stats.items():
            pages = sorted(st.pages)
            strong = key.startswith("mark:") or key == "annot:watermark"
            repeated = n >= 2 and len(pages) >= max(2, math.ceil(0.5 * n))
            tiled = st.kind == "text" and st.count >= 3 * len(pages) and (st.slanted or st.translucent)
            styled = st.slanted or st.translucent
            if not (strong or repeated or styled or key == "annot:stamp"):
                continue
            preselect = strong or (styled and (repeated or n == 1 or tiled))
            candidates.append(Candidate(key, st.kind, pages, st.count, st.slanted, st.translucent, preselect))
        candidates.sort(key=lambda c: (not c.preselect, -len(c.pages), -c.count))
        candidates = candidates[:limit]
        for cand in candidates:
            self._describe(cand)
        return candidates

    def _describe(self, cand: Candidate) -> None:
        page = cand.pages[0]
        removed = self.removed_text(page, {cand.key})
        quoted = tr("「{text}」", text=removed[:40] + ("…" if len(removed) > 40 else "")) if removed else ""
        names = {
            "text": "文字", "image": "图片", "form": "图形对象", "marked": "标记为水印的内容", "annot": "批注",
        }
        if cand.key == "annot:watermark":
            label = tr("水印批注")
        elif cand.key == "annot:stamp":
            label = tr("图章批注")
        elif cand.key.startswith("mark:layer:"):
            label = tr("水印图层 {name}", name=cand.key[len("mark:layer:"):].lstrip("/"))
        else:
            label = tr(names.get(cand.kind, "对象"))
            label = label[:1].upper() + label[1:]
        cand.label = f"{label} {quoted}".strip() if cand.kind != "text" or quoted else tr("不可见文字")
        tags = []
        if len(cand.pages) == self.page_count and self.page_count > 1:
            tags.append(tr("每页都有"))
        else:
            tags.append(_page_span(cand.pages))
        if cand.count > len(cand.pages):
            tags.append(tr("共 {count} 处", count=cand.count))
        if cand.slanted:
            tags.append(tr("斜放"))
        if cand.translucent:
            tags.append(tr("半透明"))
        if cand.key.startswith("mark:") or cand.key == "annot:watermark":
            tags.append(tr("文件标注为水印"))
        cand.detail = " · ".join(tags)

    # -- editing ------------------------------------------------------------------------

    def _apply(self, pdf, page, index: int, keys: Set[str]) -> bool:
        """Remove `keys` from `page` (a page of `pdf`, possibly a copy of page `index`)."""
        changed = False
        if any(k.startswith("annot:") for k in keys) and "/Annots" in page.obj:
            annots = list(page.obj.Annots)
            kept = [a for a in annots if _annot_key(a) not in keys]
            if len(kept) != len(annots):
                page.obj.Annots = self.p.Array(kept)
                changed = True
        segments = [s for s in self.segments(index) if s.key in keys]
        if not segments:
            return changed
        instructions = self._instructions(self.pdf.pages[index])
        drop: Set[int] = set()
        for seg in segments:
            for i in range(seg.start, seg.end + 1):
                ins = instructions[i]
                if isinstance(ins, self.p.ContentStreamInlineImage) or str(ins.operator) in _DROPPABLE:
                    drop.add(i)
        kept = [ins for i, ins in enumerate(instructions) if i not in drop]
        page.obj.Contents = pdf.make_stream(self.p.unparse_content_stream(kept))
        return True

    def single_page_pdf(self, index: int, keys: Set[str]) -> Optional[bytes]:
        """The page with `keys` removed as a one-page PDF, or None if nothing changes."""
        out = self.p.new()
        out.pages.append(self.pdf.pages[index])
        if not self._apply(out, out.pages[0], index, keys):
            return None
        buf = io.BytesIO()
        out.save(buf)
        return buf.getvalue()

    def _view(self, index: int, keys: Set[str]):
        """(PDFium document, page number, temporary document to close or None) showing page
        `index` with `keys` removed."""
        data = self.single_page_pdf(index, keys) if keys else None
        if data is None:
            return self.doc, index, None
        tmp = _open_pdfium(data)
        return tmp, 0, tmp

    def removed_text(self, index: int, keys: Set[str]) -> str:
        doc, number, tmp = self._view(index, keys)
        if tmp is None:
            return ""
        try:
            after = Counter(_words(doc, number))
        finally:
            _close_pdfium(tmp)
        before = _words(self.doc, index)
        missing = []
        for word in before:
            if after[word] > 0:
                after[word] -= 1
            else:
                missing.append(word)
        text = " ".join(dict.fromkeys(missing))  # repeated tiles: show each word once
        return re.sub(r"\s+", " ", text).strip()

    def render(self, index: int, keys: Iterable[str] = (), dpi: float = VIEW_DPI, annots: bool = True) -> np.ndarray:
        doc, number, tmp = self._view(index, set(keys))
        try:
            return _render(doc, number, dpi, annots)
        finally:
            if tmp is not None:
                _close_pdfium(tmp)

    def removal_mask(self, index: int, keys: Iterable[str], dpi: float = VIEW_DPI) -> np.ndarray:
        """Pixels that change on page `index` when `keys` are removed (for highlighting)."""
        keys = set(keys)
        before = self.render(index, (), dpi)
        if not keys:
            return np.zeros(before.shape[:2], np.uint8)
        after = self.render(index, keys, dpi)
        if after.shape != before.shape:
            after = cv2.resize(after, (before.shape[1], before.shape[0]))
        diff = cv2.absdiff(before, after).max(axis=2)
        mask = (diff > 12).astype(np.uint8) * 255
        return cv2.dilate(mask, np.ones((3, 3), np.uint8))

    def looks_scanned(self) -> bool:
        """Most pages are one big image (a scan or photo of paper)."""
        scanned = 0
        sample = range(min(self.page_count, 20))
        for index in sample:
            if self.cover_image_dpi(index):
                scanned += 1
        return scanned >= max(1, math.ceil(0.6 * len(sample)))

    def cover_image_dpi(self, index: int) -> Optional[float]:
        """Resolution of a picture covering most of page `index`, if there is one."""
        w, h = self.page_size(index, 72)
        best = None
        for _xobj, pl in self._draws(index, 72):  # inline images count too
            pts = np.array([[0, 0], [pl.width, 0], [pl.width, pl.height], [0, pl.height]], np.float64)
            pts = pts @ pl.to_view[:, :2].T + pl.to_view[:, 2]
            (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
            step = math.hypot(pl.to_view[0, 0], pl.to_view[1, 0])  # points per image pixel
            if (x1 - x0) * (y1 - y0) >= 0.8 * w * h and step > 0:
                best = max(best or 0, 72 / step)
        return best

    def raster_dpi(self, index: int) -> int:
        native = self.cover_image_dpi(index)
        return int(np.clip(native, 150, 300)) if native else 200


    # -- pictures on the page -------------------------------------------------------------

    def _image_draws(self, page) -> List[Tuple[object, int, int, Tuple[float, ...]]]:
        """(image XObject or None for an inline image, width, height, matrix it is drawn with)
        for every image painted on `page`, including those inside form XObjects."""
        out: List[Tuple[object, int, int, Tuple[float, ...]]] = []

        def walk(owner, resources, ctm, seen) -> None:
            try:
                instructions = self.p.parse_content_stream(owner)
            except Exception:
                return
            xobjects = resources.get("/XObject") if resources is not None else None
            stack: List[Tuple[float, ...]] = []
            for ins in instructions:
                if isinstance(ins, self.p.ContentStreamInlineImage):
                    try:
                        out.append((None, int(ins.iimage.width), int(ins.iimage.height), ctm))
                    except Exception:  # malformed inline image
                        pass
                    continue
                op, args = str(ins.operator), ins.operands
                if op == "q":
                    stack.append(ctm)
                elif op == "Q":
                    if stack:
                        ctm = stack.pop()
                elif op == "cm" and len(args) == 6:
                    ctm = _mul(_floats(args), ctm)
                elif op == "Do" and args and xobjects is not None:
                    xobj = xobjects.get(args[0])
                    if xobj is None:
                        continue
                    subtype = str(xobj.get("/Subtype"))
                    if subtype == "/Image":
                        out.append((xobj, int(xobj.get("/Width", 0)), int(xobj.get("/Height", 0)), ctm))
                    elif subtype == "/Form" and xobj.objgen not in seen and len(seen) < 8:
                        matrix = xobj.get("/Matrix")
                        matrix = _floats(matrix) if matrix is not None and len(matrix) == 6 else IDENTITY
                        walk(xobj, xobj.get("/Resources", resources), _mul(matrix, ctm), seen | {xobj.objgen})

        walk(page, _inherited(page.obj, "/Resources"), IDENTITY, frozenset())
        return out

    def _draws(self, index: int, dpi: float, pdf=None) -> List[Tuple[object, "Placement"]]:
        """(image XObject or None, placement) for every image drawn on page `index`."""
        page = (pdf or self.pdf).pages[index]
        view = _to_view(page.obj, dpi)
        out = []
        for xobj, w, h, ctm in self._image_draws(page):
            if w < 2 or h < 2:
                continue
            # image pixels (top-left origin) -> unit square -> user space -> rendered page
            unit = np.array([[1 / w, 0, 0], [0, -1 / h, 1], [0, 0, 1]], np.float64)
            m = view @ _affine(ctm) @ unit
            out.append((xobj, Placement(xobj.objgen if xobj is not None else (0, 0), w, h, m[:2].copy())))
        return out

    def placements(self, index: int, dpi: float = VIEW_DPI, pdf=None) -> List["Placement"]:
        """Image XObjects drawn on page `index` (of `pdf`, default this document), with their
        image-pixel -> rendered-pixel matrices."""
        return [pl for xobj, pl in self._draws(index, dpi, pdf) if xobj is not None and pl.xref != (0, 0)]

    def image(self, xref: Tuple[int, int], pdf=None) -> Tuple[np.ndarray, bool, bool]:
        """(BGR pixels of image `xref`, whether it has a soft mask / alpha, whether it is greyscale).
        Raises RuntimeError for an image that can't be decoded."""
        obj = (pdf or self.pdf).get_object(xref)
        try:
            picture = self.p.PdfImage(obj).as_pil_image()
        except Exception as exc:
            raise RuntimeError(tr("无法读取 PDF 里的图片：{error}", error=exc)) from exc
        gray = picture.mode in ("1", "L", "LA", "I", "I;16", "F")
        has_alpha = "/SMask" in obj or picture.mode in ("RGBA", "LA", "PA")
        rgb = np.asarray(picture.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), has_alpha, gray


def _page_span(pages: List[int]) -> str:
    if len(pages) == 1:
        return tr("第 {page} 页", page=pages[0] + 1)
    if pages == list(range(pages[0], pages[-1] + 1)):
        return tr("第 {first}–{last} 页", first=pages[0] + 1, last=pages[-1] + 1)
    return tr("{count} 页", count=len(pages))


# -- output -----------------------------------------------------------------------------

MaskFn = Callable[[int, Tuple[int, int]], Optional[np.ndarray]]  # (page index, (h, w) of the rendered page) -> mask
CleanFn = Callable[[np.ndarray, np.ndarray], np.ndarray]         # (image, mask) -> cleaned image


def write_clean_pdf(
    document: PdfDocument,
    output: Path,
    keys: Set[str],
    raster_pages: Sequence[int] = (),
    mask_for: Optional[MaskFn] = None,
    clean: Optional[CleanFn] = None,
    progress: Optional[Callable[[str, float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Path:
    """Remove watermark objects (`keys`) everywhere, then inpaint the pixel masks of `raster_pages`.

    A mask that lies on pictures (a scanned page is one big picture) is mapped into each
    picture's own pixels, inpainted at its native resolution and the picture is swapped
    in place: text layer, vector content and file structure stay. Only a mask that
    reaches beyond the pictures (vector content) makes the page itself a cleaned image.
    """
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    p = document.p
    with document.lock:
        work = p.open(str(document.path))
        snapshot = None  # PDFium copy of `work` for rendering; dropped whenever `work` changes
        try:
            total = document.page_count
            for index, page in enumerate(work.pages):
                if cancelled and cancelled():
                    raise RuntimeError(tr("任务已取消。"))
                if keys:
                    document._apply(work, page, index, keys)
                if progress:
                    progress(tr("删除水印对象"), (index + 1) / total)
            if keys:
                work.remove_unreferenced_resources()

            pages = sorted(set(raster_pages))
            done: Set[Tuple[int, int]] = set()
            for n, index in enumerate(pages, 1):
                if cancelled and cancelled():
                    raise RuntimeError(tr("任务已取消。"))
                page = work.pages[index]
                w, h = document.page_size(index)
                mask = mask_for(index, (h, w)) if mask_for else None
                if mask is not None and (mask > 0).any() and clean is not None:
                    if not _clean_pictures(document, work, index, mask, clean, done):
                        if snapshot is None:
                            buf = io.BytesIO()
                            work.save(buf)
                            snapshot = _open_pdfium(buf.getvalue())
                        image = _render(snapshot, index, document.raster_dpi(index), annots=False)
                        big = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
                        _replace_with_image(work, page, clean(image, big))
                    if snapshot is not None:
                        _close_pdfium(snapshot)
                        snapshot = None
                if progress:
                    progress(tr("修补页面图像"), n / len(pages))
            work.save(str(output), compress_streams=True)
        finally:
            if snapshot is not None:
                _close_pdfium(snapshot)
            work.close()
    return output


def _clean_pictures(document: PdfDocument, pdf, index: int, view_mask: np.ndarray, clean: CleanFn,
                    done: Set[Tuple[int, int]]) -> bool:
    """Inpaint the pictures under `view_mask` in place. False (nothing changed) if the mask
    is not essentially on pictures, or a picture can't be swapped safely (soft mask)."""
    placements = document.placements(index, VIEW_DPI, pdf)
    marked = view_mask > 0
    hits = []
    covered = np.zeros(marked.shape, bool)
    for pl in placements:
        footprint = pl.footprint(marked.shape) > 0
        if (footprint & marked).any():
            hits.append(pl)
            covered |= footprint
    if not hits or (marked & covered).sum() < 0.95 * marked.sum():
        return False
    work = []
    for pl in hits:
        if pl.xref in done:
            continue
        try:
            image, has_alpha, gray = document.image(pl.xref, pdf)
        except RuntimeError:
            return False
        if has_alpha or image.shape[:2] != (pl.height, pl.width):
            return False
        local = pl.to_image(view_mask)
        if (local > 0).any():
            work.append((pl, image, gray, local))
    for pl, image, gray, local in work:
        _swap_image(pdf, pl.xref, clean(image, local), gray)
        done.add(pl.xref)
    return True


def _swap_image(pdf, xref: Tuple[int, int], image: np.ndarray, gray: bool) -> None:
    """Overwrite image object `xref` with `image` (same object, same size, so every use of it
    changes and nothing is left behind). JPEG pictures stay JPEG, others become Flate."""
    from pikepdf import Array, Name

    obj = pdf.get_object(xref)
    filters = obj.get("/Filter")
    filters = list(filters) if isinstance(filters, Array) else [filters]
    pixels = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if gray else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if Name.DCTDecode in filters:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR) if not gray else pixels,
                               [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise RuntimeError(tr("无法编码修补后的图片。"))
        obj.write(buf.tobytes(), filter=Name.DCTDecode)
    else:
        obj.write(zlib.compress(np.ascontiguousarray(pixels).tobytes()), filter=Name.FlateDecode)
    obj.ColorSpace = Name.DeviceGray if gray else Name.DeviceRGB
    obj.BitsPerComponent = 8
    for key in ("/DecodeParms", "/Decode", "/ImageMask"):
        if key in obj:
            del obj[key]


def _replace_with_image(pdf, page, image: np.ndarray) -> None:
    """Swap the page's drawing for `image` (rendered with the page's rotation applied)."""
    from pikepdf import Dictionary, Name, Stream

    rotation = _rotation(page.obj)
    if rotation:
        image = np.ascontiguousarray(np.rot90(image, k=rotation // 90))  # back to unrotated orientation
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError(tr("无法编码页面图像。"))
    picture = Stream(pdf, buf.tobytes())
    picture.update({"/Type": Name.XObject, "/Subtype": Name.Image, "/Width": image.shape[1],
                    "/Height": image.shape[0], "/ColorSpace": Name.DeviceRGB, "/BitsPerComponent": 8,
                    "/Filter": Name.DCTDecode})
    x0, y0, x1, y1 = _crop(page.obj)
    page.obj.Resources = Dictionary({"/XObject": Dictionary({"/CleanPage": picture})})
    page.obj.Contents = pdf.make_stream(f"q {x1 - x0:.4f} 0 0 {y1 - y0:.4f} {x0:.4f} {y0:.4f} cm /CleanPage Do Q".encode())
