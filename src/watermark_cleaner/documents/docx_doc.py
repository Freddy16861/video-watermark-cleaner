"""Word (.docx) watermark removal.

Word stores a watermark as a shape in the page header: a VML WordArt shape
(`PowerPlusWaterMarkObject…`, the text watermark), a VML picture
(`WordPictureWatermark…`) or, in newer files, a DrawingML shape with the same name,
usually wrapped in `mc:AlternateContent`. WPS Office writes the same structure. We
also list other shapes placed behind the text in headers/footers and the page
background. Removing them edits only those XML elements; every other part of the
package is copied byte-for-byte.

Optional page previews use Microsoft Word through COM (export to PDF) when installed.
"""

from __future__ import annotations

import hashlib
import re
import threading
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

from ..i18n import tr

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "v": "urn:schemas-microsoft-com:vml",
    "o": "urn:schemas-microsoft-com:office:office",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "mc": "http://schemas.openxmlformats.org/markup-compatibility/2006",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "pr": "http://schemas.openxmlformats.org/package/2006/relationships",
}
PART = re.compile(r"^word/(header|footer|document)\d*\.xml$")
WATERMARK_NAME = re.compile(r"water\s*mark|水印", re.I)
PICTURE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def _etree():
    try:
        from lxml import etree
    except ImportError as exc:  # pragma: no cover - dependency hint
        raise RuntimeError(tr("未安装 lxml，请运行 pip install lxml")) from exc
    return etree


@dataclass
class DocxCandidate:
    id: str
    label: str
    detail: str
    preselect: bool
    parts: Set[str] = field(default_factory=set)
    count: int = 0


def _q(tag: str) -> str:
    prefix, local = tag.split(":")
    return f"{{{NS[prefix]}}}{local}"


def _part_kind(name: str) -> str:
    m = PART.match(name)
    return {"header": "页眉", "footer": "页脚", "document": "正文"}[m.group(1)] if m else ""


class DocxDocument:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.etree = _etree()
        try:
            self.zip = zipfile.ZipFile(self.path)
        except zipfile.BadZipFile as exc:
            raise RuntimeError(tr("这不是有效的 .docx 文件（可能是旧版 .doc 或已加密）。")) from exc
        if "word/document.xml" not in self.zip.namelist():
            raise RuntimeError(tr("文件里没有 Word 正文（word/document.xml）。"))

    def close(self) -> None:
        self.zip.close()

    def _parts(self) -> List[str]:
        return sorted(n for n in self.zip.namelist() if PART.match(n))

    def _rels(self, part: str) -> Dict[str, str]:
        folder, name = part.rsplit("/", 1)
        rel_name = f"{folder}/_rels/{name}.rels"
        if rel_name not in self.zip.namelist():
            return {}
        root = self.etree.fromstring(self.zip.read(rel_name))
        out = {}
        for rel in root.findall("pr:Relationship", NS):
            target = rel.get("Target", "")
            if rel.get("TargetMode") != "External":
                target = str(Path(folder, target).as_posix()).replace("word/../", "")
            out[rel.get("Id")] = target
        return out

    # -- finding watermark-like elements --------------------------------------------

    def _elements(self, root) -> Iterable:
        """Outermost drawing containers (mc:AlternateContent, w:pict, w:drawing) and w:background."""
        for el in root.iter(_q("mc:AlternateContent"), _q("w:pict"), _q("w:drawing"), _q("w:background")):
            if any(a.tag in (_q("mc:AlternateContent"), _q("w:pict"), _q("w:drawing")) for a in el.iterancestors()):
                continue
            yield el

    def _classify(self, el, part: str, rels: Dict[str, str]) -> Optional[Tuple[str, str, bool]]:
        """(group key, label, preselect) for a watermark-like element, else None."""
        in_header = _part_kind(part) in ("页眉", "页脚")
        if el.tag == _q("w:background"):
            return "background", tr("页面背景（颜色或图片）"), False

        names = [v.get("id", "") for v in el.iter(_q("v:shape"))]
        names += [d.get("name", "") for d in el.iter(_q("wp:docPr"))]
        named = any(WATERMARK_NAME.search(n) for n in names)
        texts = [t.get("string", "") for t in el.iter(_q("v:textpath"))]
        texts = [t for t in texts if t.strip()]
        if not texts:
            texts = ["".join(t.text or "" for t in el.iter(_q("w:t"), _q("a:t")))]
            texts = [t for t in texts if t.strip()]
        images = [i.get(_q("r:id")) for i in el.iter(_q("v:imagedata"))]
        images += [b.get(_q("r:embed")) for b in el.iter(_q("a:blip"))]
        images = [rels.get(i, "") for i in images if i]
        behind = any(a.get("behindDoc") == "1" for a in el.iter(_q("wp:anchor")))
        behind = behind or any("z-index:-" in (v.get("style") or "").replace(" ", "") for v in el.iter(_q("v:shape")))
        wordart = bool(list(el.iter(_q("v:textpath"))))

        if not (named or (in_header and (behind or wordart))):
            return None
        if texts:
            text = texts[0].strip()
            key, label = "text:" + text, tr("文字水印「{text}」", text=text[:40])
        elif images:
            media = images[0]
            try:
                digest = hashlib.sha1(self.zip.read(media)).hexdigest()[:16]
            except KeyError:
                digest = media
            key, label = "image:" + digest, tr("图片水印 {name}", name=Path(media).name)
        else:
            key, label = "shape:" + "|".join(sorted(set(names))), tr("衬于文字下方的图形")
        if not named:
            label += tr("（衬于文字下方）")
        return key, label, named or (wordart and in_header)

    def _scan(self) -> Dict[str, List[Tuple[str, object, str, str, bool]]]:
        """part -> [(candidate id, element, key, label, preselect)] with each part parsed once."""
        found: Dict[str, list] = {}
        self._roots: Dict[str, object] = {}
        for part in self._parts():
            root = self.etree.fromstring(self.zip.read(part))
            self._roots[part] = root
            rels = self._rels(part)
            for el in self._elements(root):
                info = self._classify(el, part, rels)
                if info is None:
                    continue
                key, label, preselect = info
                cid = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
                found.setdefault(part, []).append((cid, el, key, label, preselect))
        return found

    def analyze(self) -> List[DocxCandidate]:
        candidates: Dict[str, DocxCandidate] = {}
        for part, items in self._scan().items():
            for cid, _el, _key, label, preselect in items:
                cand = candidates.setdefault(cid, DocxCandidate(cid, label, "", preselect))
                cand.parts.add(part)
                cand.count += 1
                cand.preselect = cand.preselect or preselect
        for cand in candidates.values():
            kinds = sorted({_part_kind(p) for p in cand.parts})
            cand.detail = tr("位于{parts} · 共 {count} 处", parts=tr("、").join(tr(k) for k in kinds), count=cand.count)
            if cand.preselect and tr("（衬于文字下方）") not in cand.label:
                cand.detail += " · " + tr("Word 标注为水印")
        return sorted(candidates.values(), key=lambda c: (not c.preselect, -c.count))

    # -- writing --------------------------------------------------------------------

    def pictures(self, limit: int = 12, min_side: int = 96) -> List[str]:
        """Package paths of raster pictures used in the body, headers and footers (largest first)."""
        import cv2
        import numpy as np

        found = []
        for part in self._parts():
            for target in self._rels(part).values():
                if Path(target).suffix.lower() in PICTURE_SUFFIXES and target in self.zip.namelist():
                    found.append(target)
        found = [name for name in found if name not in self._watermark_pictures()]
        sized = []
        for name in dict.fromkeys(found):
            image = cv2.imdecode(np.frombuffer(self.zip.read(name), np.uint8), cv2.IMREAD_COLOR)
            if image is not None and min(image.shape[:2]) >= min_side:
                sized.append((image.shape[0] * image.shape[1], name))
        return [name for _, name in sorted(sized, reverse=True)[:limit]]

    def _watermark_pictures(self) -> Set[str]:
        """Pictures that are Word watermarks themselves (deleted whole, never inpainted)."""
        names: Set[str] = set()
        for part, items in self._scan().items():
            rels = self._rels(part)
            r_ns = "{" + NS["r"] + "}"
            for _cid, el, *_rest in items:
                ids = [v for node in el.iter() for k, v in node.attrib.items() if k.startswith(r_ns)]
                names.update(rels[i] for i in ids if i in rels)
        return names

    def read_part(self, name: str) -> bytes:
        return self.zip.read(name)

    def write_clean(self, output: Path, ids: Set[str], replacements: Optional[Dict[str, bytes]] = None) -> Path:
        """Copy of the document without watermark elements `ids`, with package parts
        (cleaned pictures) swapped for `replacements`."""
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        changed: Dict[str, bytes] = dict(replacements or {})
        for part, items in self._scan().items():
            hits = [el for cid, el, *_ in items if cid in ids]
            if not hits:
                continue
            for el in hits:
                parent = el.getparent()
                if parent is not None:
                    parent.remove(el)
            changed[part] = self.etree.tostring(self._roots[part], xml_declaration=True,
                                                encoding="UTF-8", standalone=True)
        tmp = output.with_name(output.name + ".part")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as out:
            for info in self.zip.infolist():
                data = changed.get(info.filename)
                if data is None:
                    out.writestr(info, self.zip.read(info.filename))
                else:
                    out.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
        tmp.replace(output)
        return output


# -- Microsoft Word automation (optional) --------------------------------------------

_WORD_LOCK = threading.Lock()


def word_unavailable_reason() -> Optional[str]:
    try:
        import winreg

        winreg.CloseKey(winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, r"Word.Application\CLSID"))
    except (ImportError, OSError):
        return tr("未检测到 Microsoft Word")
    try:
        import win32com.client  # noqa: F401
    except ImportError:
        return tr("未安装 pywin32")
    return None


def _with_word(action):
    import pythoncom
    import win32com.client

    with _WORD_LOCK:
        pythoncom.CoInitialize()
        word = None
        try:
            word = win32com.client.DispatchEx("Word.Application")
            word.Visible = False
            word.DisplayAlerts = 0
            return action(word)
        finally:
            if word is not None:
                try:
                    word.Quit(0)
                except Exception:
                    pass
            pythoncom.CoUninitialize()


def word_export_pdf(source: Path, target: Path) -> Path:
    """Render a Word document to PDF with Microsoft Word (for previews)."""
    target = Path(target)

    def run(word):
        doc = word.Documents.Open(str(Path(source).resolve()), ConfirmConversions=False, ReadOnly=True,
                                  AddToRecentFiles=False, Visible=False)
        try:
            doc.ExportAsFixedFormat(str(target.resolve()), 17)  # wdExportFormatPDF
        finally:
            doc.Close(0)
        return target

    return _with_word(run)


def word_convert_to_docx(source: Path, target: Path) -> Path:
    """Convert a legacy .doc (or .wps / .rtf) to .docx with Microsoft Word."""
    target = Path(target)

    def run(word):
        doc = word.Documents.Open(str(Path(source).resolve()), ConfirmConversions=False, ReadOnly=True,
                                  AddToRecentFiles=False, Visible=False)
        try:
            doc.SaveAs2(str(target.resolve()), FileFormat=16)  # wdFormatXMLDocument
        finally:
            doc.Close(0)
        return target

    return _with_word(run)

