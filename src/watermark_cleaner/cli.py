from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2
from tqdm import tqdm

from .engines import DEFAULT_ENGINE, ENGINES
from .masking import MaskTrack
from .pipeline import remove_watermark
from .processor import WatermarkRemovalPipeline
from .video_io import probe, read_frame


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="watermark-cleaner",
        description="Remove video watermarks with ProPainter / MiniMax-Remover video inpainting.",
        epilog="Locate the watermark with exactly one of --auto, --box, --template or --mask.",
    )
    parser.add_argument("--input", required=True, type=Path, help="Source video.")
    parser.add_argument("--output", required=True, type=Path, help="Output .mp4 (H.264, original audio kept).")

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
    engine.add_argument("--engine", choices=list(ENGINES), default=DEFAULT_ENGINE,
                        help=f"propainter (fast, temporally consistent), minimax (diffusion, best on large marks), "
                             f"opencv (no GPU). Default={DEFAULT_ENGINE}.")
    engine.add_argument("--dilate", type=int, default=3, help="Grow the mask by N pixels to cover halos. Default=3.")
    engine.add_argument("--feather", type=int, default=3, help="Blend width at the mask edge in pixels. Default=3.")
    engine.add_argument("--crf", type=int, default=16, help="x264 quality (lower = better). Default=16.")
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


def _engine_options(args) -> dict:
    if args.engine == "minimax":
        return {"steps": args.minimax_steps}
    if args.engine == "opencv":
        return {"method": args.inpaint_method}
    return {}


def _track_from_auto(args) -> MaskTrack:
    from .detector import detect_static_watermark
    from .tracking import sharpen_candidates, unavailable_reason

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
    from .tracking import Prompt, SamTracker

    try:
        box = tuple(float(v) for v in args.box.split(","))
        assert len(box) == 4
    except (ValueError, AssertionError):
        raise SystemExit("--box 的格式是 x0,y0,x1,y1") from None
    prompt = Prompt(frame_index=args.box_frame, box=box)
    tracker = SamTracker.shared()
    if args.track:
        with tqdm(desc="跟踪水印", disable=args.no_progress, unit="帧") as bar:
            def progress(done, total):
                bar.total = total
                bar.n = done
                bar.refresh()
            return tracker.track(args.input, prompt, progress=progress)
    return MaskTrack.from_static(tracker.segment(read_frame(args.input, args.box_frame), prompt))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log)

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

        engine = create_engine(args.engine, **_engine_options(args))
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
