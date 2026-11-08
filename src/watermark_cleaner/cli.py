from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2
from tqdm import tqdm

from .engines import DEFAULT_ENGINE, DEFAULT_IMAGE_ENGINE, ENGINES
from .masking import MaskTrack
from .pipeline import remove_watermark
from .processor import WatermarkRemovalPipeline
from .video_io import probe, read_frame


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fremover",
        description="Remove watermarks from videos (ProPainter / MiniMax-Remover), images (LaMa), "
                    "PDF and Word documents (watermark objects are deleted from the file).",
        epilog="Videos: locate the watermark with exactly one of --auto, --box, --template or --mask. "
               "Images: --auto, --box or --mask. PDF / .docx: watermark objects are found automatically "
               "(see --list); for scanned PDFs --auto also finds watermarks repeated on the page images, and "
               "a PDF --box is cleaned on every page of that size.",
    )
    parser.add_argument("--input", required=True, type=Path, help="Source video, image, PDF or .docx.")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output file (.mp4 for video; same type as the input otherwise). Required unless --list.")
    parser.add_argument("--list", action="store_true", help="PDF / .docx: only list the watermark objects found.")
    parser.add_argument("--remove", default="likely",
                        help="PDF / .docx: which objects to delete — likely (default: those marked or styled as "
                             "watermarks), all, or comma-separated numbers from --list.")

    where = parser.add_argument_group("watermark location")
    where.add_argument("--auto", action="store_true",
                       help="Detect fixed-position watermarks automatically (refined with SAM 2.1 when available).")
    where.add_argument("--auto-count", type=int, default=2,
                       help="With --auto: remove at most this many top candidates. Default=2.")
    where.add_argument("--box", type=str, default=None,
                       help="Box around the watermark as x0,y0,x1,y1 in video pixels; segmented with SAM 2.1.")
    where.add_argument("--box-frame", type=int, default=0, help="Frame the --box refers to. Default=0.")
    where.add_argument("--track", action="store_true",
                       help="With --box: the watermark moves; track it through every frame.")
    where.add_argument("--template", type=Path, default=None,
                       help="Image of the watermark (alpha channel = its shape); located in every frame.")
    where.add_argument("--mask", type=Path, default=None,
                       help="Binary mask (255 = watermark). Same size as the video, or as --template when used with it.")
    where.add_argument("--invert-mask", action="store_true",
                       help="With --template and no alpha/mask: the watermark is dark on a light background.")
    where.add_argument("--mask-threshold", type=int, default=235,
                       help="With --template and no alpha/mask: brightness threshold (0-255). Default=235.")
    where.add_argument("--threshold", type=float, default=0.65,
                       help="With --template: matching confidence threshold (0-1). Default=0.65.")
    where.add_argument("--search-expansion", type=int, default=16,
                       help="With --template: search margin around the last location. Default=16.")
    where.add_argument("--detect-every", type=int, default=5,
                       help="With --template: full re-detection every N frames. Default=5.")

    engine = parser.add_argument_group("removal")
    engine.add_argument("--engine", choices=list(ENGINES), default=None,
                        help=f"propainter (fast, temporally consistent), minimax (diffusion, best on large marks), "
                             f"opencv (no GPU); lama for images / PDF pages. Default={DEFAULT_ENGINE} for video, "
                             f"{DEFAULT_IMAGE_ENGINE} for images and PDF pages.")
    engine.add_argument("--dilate", type=int, default=3, help="Grow the mask by N pixels to cover halos. Default=3.")
    engine.add_argument("--feather", type=int, default=3, help="Blend width at the mask edge in pixels. Default=3.")
    engine.add_argument("--crf", type=int, default=16, help="Quality on the x264 CRF scale (lower = better), mapped to whichever encoder is used. Default=16.")
    engine.add_argument("--minimax-steps", type=int, default=6, help="MiniMax-Remover sampling steps. Default=6.")
    engine.add_argument("--inpaint-method", choices=["telea", "ns"], default="telea",
                        help="OpenCV engine algorithm. Default=telea.")

    parser.add_argument("--log", default="info", choices=["debug", "info", "warning", "error"])
    parser.add_argument("--no-progress", action="store_true", help="Disable the progress bar.")
    return parser


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _engine_options(args, name: str) -> dict:
    if name == "minimax":
        return {"steps": args.minimax_steps}
    if name == "opencv":
        return {"method": args.inpaint_method}
    return {}


def _track_from_ai(args) -> MaskTrack | None:
    """Watermarks found by AI on frames across the video (None when it finds none)."""
    import numpy as np

    from .masking import combine_tracks
    from .tracking import Prompt, SamTracker
    from .video_detect import find_in_video

    findings = find_in_video(args.input)
    chosen = [f for f in findings if f.confirmed][: max(1, args.auto_count)] or findings[:1]
    if not chosen:
        return None
    info = probe(args.input)
    static = np.zeros((info.height, info.width), np.uint8)
    timed, tracks = [], []
    for f in chosen:
        logging.info("自动检测到水印：%s 位置 %s，出现在 %s", f.kind, [int(v) for v in f.box],
                     "整段视频" if f.frames is None else f.frames)
        if f.moving:
            tracks.append(SamTracker.shared().track(args.input, Prompt(frame_index=f.frame_index, box=f.box)))
        elif f.frames:
            timed.append((f.mask, f.frames))
        else:
            static = np.maximum(static, f.mask)
    if not timed and not tracks:
        return MaskTrack.from_static(static)
    return combine_tracks(static, timed, tracks, info.frame_count)


def _track_from_auto(args) -> MaskTrack:
    from .detector import detect_static_watermark
    from .still_detect import unavailable_reason as ai_unavailable
    from .tracking import sharpen_candidates, unavailable_reason

    if ai_unavailable() is None:
        track = _track_from_ai(args)
        if track is not None:
            return track

    result = detect_static_watermark(args.input)
    if unavailable_reason() is None:
        sharpen_candidates(result)
    info = probe(args.input)
    limit = 0.12 * info.width * info.height
    chosen = [c for c in result.candidates if c.area <= limit][: max(1, args.auto_count)]
    if not chosen:
        raise RuntimeError("没有检测到水印，请改用 --box 指定位置。")
    mask = chosen[0].mask.copy()
    for cand in chosen:
        logging.info("自动检测到水印：位置 %s，面积 %d", cand.bbox, cand.area)
        mask = cv2.max(mask, cand.mask)
    return MaskTrack.from_static(mask)


def _track_from_box(args) -> MaskTrack:
    from .tracking import Prompt, SamTracker, box_mask, unavailable_reason

    try:
        box = tuple(float(v) for v in args.box.split(","))
        assert len(box) == 4
    except (ValueError, AssertionError):
        raise SystemExit("--box 的格式是 x0,y0,x1,y1") from None
    prompt = Prompt(frame_index=args.box_frame, box=box)
    if not args.track and unavailable_reason() is not None:  # no CUDA: the box itself is the mask
        return MaskTrack.from_static(box_mask(read_frame(args.input, args.box_frame).shape[:2], box))
    tracker = SamTracker.shared()
    if args.track:
        with tqdm(desc="跟踪水印", disable=args.no_progress, unit="帧") as bar:
            def progress(done, total):
                bar.total = total
                bar.n = done
                bar.refresh()
            return tracker.track(args.input, prompt, progress=progress)
    return MaskTrack.from_static(tracker.segment(read_frame(args.input, args.box_frame), prompt))


def _parse_box(text: str) -> tuple:
    try:
        box = tuple(float(v) for v in text.split(","))
        assert len(box) == 4
    except (ValueError, AssertionError):
        raise SystemExit("--box 的格式是 x0,y0,x1,y1") from None
    return box


def _still_mask(args, image):
    """Mask for one still from --mask or --box (SAM 2.1 when available, else the box itself)."""
    import numpy as np

    from .masking import solidify
    from .tracking import Prompt, SamTracker, unavailable_reason

    h, w = image.shape[:2]
    if args.mask:
        mask = cv2.imread(str(args.mask), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"无法读取遮罩 {args.mask}")
        return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    box = _parse_box(args.box)
    if unavailable_reason() is None:
        return solidify(SamTracker.shared().segment(image, Prompt(box=box)), max(2, min(h, w) // 300))
    mask = np.zeros((h, w), np.uint8)
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    mask[max(0, y0):y1, max(0, x0):x1] = 255
    return mask


def _auto_mask(image):
    """Union of the confirmed AI findings on one still."""
    import numpy as np

    from .still_detect import find_in_image

    mask = np.zeros(image.shape[:2], np.uint8)
    for f in find_in_image(image):
        logging.getLogger(__name__).info("识别到%s：%s", "" if f.confirmed else "（未确认，跳过）", f.label)
        if f.confirmed:
            mask = np.maximum(mask, f.mask)
    if not (mask > 0).any():
        raise RuntimeError("没有识别到水印，请改用 --box 指定位置。")
    return mask


def _auto_pdf_mask(doc):
    """Confirmed findings repeated on the scanned pages, as a page-1 mask (None if none)."""
    import numpy as np

    from .still_detect import find_in_pages

    pages = [doc.render(i) for i in range(min(doc.page_count, 12))]
    mask = None
    for index, f in find_in_pages(pages):
        logging.getLogger(__name__).info("第 %d 页识别到%s：%s", index + 1, "" if f.confirmed else "（未确认，跳过）", f.label)
        if f.confirmed:
            m = cv2.resize(f.mask, (pages[0].shape[1], pages[0].shape[0]), interpolation=cv2.INTER_NEAREST)
            mask = m if mask is None else np.maximum(mask, m)
    return mask


def _choose(candidates, how: str, preselected) -> set:
    if how == "all":
        return set(range(len(candidates)))
    if how == "likely":
        return {i for i, c in enumerate(candidates) if preselected(c)}
    try:
        return {int(v) - 1 for v in how.split(",") if v.strip()}
    except ValueError:
        raise SystemExit("--remove 取 likely、all 或 --list 里的编号，如 1,3") from None


def _run_still(args, media: str) -> Path:
    """Images, PDF and .docx (no temporal pipeline)."""
    from .engines import create_engine
    from .pipeline import clean_still

    log = logging.getLogger(__name__)
    engine_name = args.engine or DEFAULT_IMAGE_ENGINE
    if media == "pdf" and not args.engine:
        from .documents.pdf_doc import PdfDocument
        from .engines import DEFAULT_DOCUMENT_ENGINE

        probe_doc = PdfDocument(args.input)
        if probe_doc.looks_scanned():
            engine_name = DEFAULT_DOCUMENT_ENGINE  # keeps the text under the watermark
        probe_doc.close()

    def engine():
        return create_engine(engine_name, **_engine_options(args, engine_name))

    if media == "image":
        from .image_io import read_image, write_image

        if not (args.box or args.mask or args.auto):
            raise SystemExit("图片请用 --auto 自动识别，或用 --box / --mask 指定水印位置。")
        image, alpha = read_image(args.input)
        mask = _auto_mask(image) if args.auto else _still_mask(args, image)
        cleaned = clean_still(image, mask, engine(), args.dilate, args.feather)
        return write_image(args.output, cleaned, alpha)

    if media == "docx":
        from .documents.docx_doc import DocxDocument

        doc = DocxDocument(args.input)
        try:
            found = doc.analyze()
            for n, c in enumerate(found, 1):
                log.info("%d. %s%s — %s", n, "[默认删除] " if c.preselect else "", c.label, c.detail)
            if args.list:
                return args.input
            chosen = _choose(found, args.remove, lambda c: c.preselect)
            if not chosen:
                raise RuntimeError("没有要删除的水印对象（用 --list 查看，--remove 指定）。")
            return doc.write_clean(args.output, {found[i].id for i in chosen if 0 <= i < len(found)})
        finally:
            doc.close()

    from .documents.pdf_doc import VIEW_DPI, PdfDocument, write_clean_pdf

    doc = PdfDocument(args.input)
    try:
        found = doc.analyze()
        for n, c in enumerate(found, 1):
            log.info("%d. %s%s — %s", n, "[默认删除] " if c.preselect else "", c.label, c.detail)
        if args.list:
            return args.input
        keys = {found[i].key for i in _choose(found, args.remove, lambda c: c.preselect) if 0 <= i < len(found)}
        if not keys and not (args.box or args.mask or args.auto):
            raise RuntimeError("没有找到可删除的水印对象；扫描件请用 --auto 自动识别，"
                               "或用 --box 指定水印位置（第 1 页、144 dpi 像素）。")
        if not (args.box or args.mask or args.auto):
            return write_clean_pdf(doc, args.output, keys)
        if args.auto:
            drawn = _auto_pdf_mask(doc)
            if drawn is None:
                if not keys:
                    raise RuntimeError("没有识别到扫描页上的水印。")
                return write_clean_pdf(doc, args.output, keys)
        else:
            drawn = _still_mask(args, doc.render(0, (), VIEW_DPI))
        ratio = drawn.shape[1] / drawn.shape[0]

        def mask_for(index, shape):
            h, w = shape
            if abs(w / h - ratio) > 0.03 * ratio:
                return None
            return cv2.resize(drawn, (w, h), interpolation=cv2.INTER_NEAREST)

        eng = engine()
        return write_clean_pdf(doc, args.output, keys, raster_pages=range(doc.page_count), mask_for=mask_for,
                               clean=lambda image, mask: clean_still(image, mask, eng, args.dilate, args.feather))
    finally:
        doc.close()


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log)

    from .workflow import media_of

    media = media_of(args.input.suffix)
    if media is None:
        parser.error(f"不支持的文件类型：{args.input.suffix}")
    if args.output is None and not args.list:
        parser.error("请用 --output 指定输出文件。")
    if not args.list:
        from . import licensing

        try:
            licensing.require_access()   # no-op in the personal edition
        except licensing.LicenseError as exc:
            logging.getLogger(__name__).error("%s", exc)
            return 2
    if media != "video":
        if args.input.suffix.lower() in (".doc", ".wps", ".rtf"):
            parser.error("命令行只支持 .docx；请先在 Word 里另存为 .docx。")
        try:
            result = _run_still(args, media)
        except Exception as exc:  # pragma: no cover - CLI level
            logging.getLogger(__name__).error("去水印失败：%s", exc, exc_info=args.log == "debug")
            return 1
        if not args.list:
            logging.getLogger(__name__).info("完成：%s", result)
        return 0
    if args.output is None:
        parser.error("请用 --output 指定输出文件。")
    args.engine = args.engine or DEFAULT_ENGINE

    modes = [bool(args.auto), bool(args.box), bool(args.template), bool(args.mask and not args.template)]
    if sum(modes) != 1:
        parser.error("请且只请选择一种定位方式：--auto、--box、--template 或 --mask。")

    try:
        if args.auto:
            track = _track_from_auto(args)
        elif args.box:
            track = _track_from_box(args)
        else:
            track = WatermarkRemovalPipeline(
                input_video=args.input, output_path=args.output, template_path=args.template,
                mask_path=args.mask, invert_mask=args.invert_mask, mask_threshold=args.mask_threshold,
                match_threshold=args.threshold, search_expansion=args.search_expansion,
                detection_interval=args.detect_every,
            ).build_track()

        from .engines import create_engine

        engine = create_engine(args.engine, **_engine_options(args, args.engine))
        with tqdm(desc="去除水印", disable=args.no_progress, unit="帧") as bar:
            def progress(done, total):
                bar.total = total or None
                bar.n = done
                bar.refresh()
            remove_watermark(args.input, args.output, track, engine, dilate_px=args.dilate,
                             feather_px=args.feather, crf=args.crf, progress=progress)
        engine.unload()
    except Exception as exc:  # pragma: no cover - CLI level
        logging.getLogger(__name__).error("去水印失败：%s", exc, exc_info=args.log == "debug")
        return 1
    logging.getLogger(__name__).info("完成：%s", args.output)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
