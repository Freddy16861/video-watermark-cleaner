from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .processor import WatermarkRemovalPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="watermark-cleaner",
        description="Remove static video watermarks via high-quality template-guided inpainting.",
    )
    parser.add_argument("--input", required=True, type=Path, help="Path to the source video file.")
    parser.add_argument(
        "--template",
        required=True,
        type=Path,
        help="Path to an image of the watermark (supports alpha transparency).",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Path to the output video file (audio will be preserved).",
    )
    parser.add_argument(
        "--mask",
        type=Path,
        default=None,
        help="Optional explicit binary mask for the watermark (same size as template).",
    )
    parser.add_argument(
        "--invert-mask",
        action="store_true",
        help="Invert automatically generated mask (useful if template watermark is dark on light background).",
    )
    parser.add_argument(
        "--mask-threshold",
        type=int,
        default=235,
        help="Pixel threshold (0-255) for building the mask from the template. Default=235.",
    )
    parser.add_argument(
        "--dilate",
        type=int,
        default=2,
        help="Iterations of dilation applied to the binary mask to cover halo pixels. Default=2.",
    )
    parser.add_argument(
        "--feather",
        type=int,
        default=3,
        help="Softens mask edges (in pixels) before inpainting to avoid hard seams. Default=3.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.65,
        help="Template matching confidence threshold (0-1). Default=0.65.",
    )
    parser.add_argument(
        "--search-expansion",
        type=int,
        default=16,
        help="Pixel margin around the previous location used for faster tracking. Default=16.",
    )
    parser.add_argument(
        "--detect-every",
        type=int,
        default=5,
        help="Re-run full template matching every N frames. Lower values improve robustness. Default=5.",
    )
    parser.add_argument(
        "--radius",
        type=float,
        default=3.0,
        help="Inpainting radius passed to OpenCV. Larger values remove stronger marks but blur more. Default=3.0.",
    )
    parser.add_argument(
        "--inpaint-method",
        choices=["telea", "navier-stokes"],
        default="telea",
        help="Choose between Telea (fast, sharp) or Navier-Stokes (smoother) inpainting.",
    )
    parser.add_argument(
        "--backend",
        choices=["opencv", "lama"],
        default="opencv",
        help="Select the inpainting backend; 'lama' requires the simple-lama-inpainting package.",
    )
    parser.add_argument(
        "--log",
        default="info",
        choices=["debug", "info", "warning", "error"],
        help="Logging verbosity level. Default=info.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress bar output.",
    )
    return parser


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    configure_logging(args.log)

    pipeline = WatermarkRemovalPipeline(
        input_video=args.input,
        template_path=args.template,
        output_path=args.output,
        mask_path=args.mask,
        invert_mask=args.invert_mask,
        mask_threshold=args.mask_threshold,
        dilate_iterations=args.dilate,
        feather=args.feather,
        match_threshold=args.threshold,
        search_expansion=args.search_expansion,
        detection_interval=args.detect_every,
        inpaint_radius=args.radius,
        inpaint_method=args.inpaint_method,
        progress=not args.no_progress,
        backend=args.backend,
    )

    try:
        pipeline.run()
    except Exception as exc:  # pragma: no cover - CLI level
        logging.getLogger(__name__).exception("Failed to remove watermark: %s", exc)
        return 1

    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
