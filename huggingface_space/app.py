"""
Gradio app template for turning the InstantX/Qwen inpainting model
into a short-video watermark cleaner on Hugging Face Spaces.

Workflow:
1. Upload a <=10s clip (MP4/MOV recommended).
2. The first frame appears with a sketch tool to mark the watermark.
3. Every frame is inpainted with the same mask.
4. Frames are reassembled and the original audio track is remuxed with ffmpeg.

Drop this file into your Space (together with requirements.txt) and
set the SDK to Gradio.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, List, Optional, Tuple

import spaces  # must be imported before torch / diffusers on Zero GPU
import cv2
import gradio as gr
from gradio import processing_utils as gr_processing_utils
import numpy as np
import torch
from diffusers import AutoPipelineForInpainting
from PIL import Image

try:
    from gradio.components import ImageEditor as GrImageEditor
except (ImportError, AttributeError):  # pragma: no cover - older gradio fallback
    GrImageEditor = None


SPACE_MODEL_ID = "InstantX/Qwen-Image-ControlNet-Inpainting"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_pipeline: AutoPipelineForInpainting | None = None


def get_pipeline() -> AutoPipelineForInpainting:
    global _pipeline
    if _pipeline is None:
        _pipeline = AutoPipelineForInpainting.from_pretrained(
            SPACE_MODEL_ID,
            torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
            trust_remote_code=True,
        ).to(DEVICE)
        print("Loading pipeline with trust_remote_code:", SPACE_MODEL_ID)
        try:
            _pipeline.enable_xformers_memory_efficient_attention()
        except Exception:
            # xFormers is optional; skip if not available.
            pass
    return _pipeline

VideoMetadata = Tuple[float, int, int, int]


def resolve_video_path(video_input: Any) -> Optional[Path]:
    if isinstance(video_input, (str, Path)):
        return Path(video_input)
    if isinstance(video_input, dict):
        data = video_input.get("data") or video_input.get("name") or video_input.get("path")
        if data:
            return Path(data)
    return None


def read_metadata(video_path: Path) -> VideoMetadata:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("Cannot open the uploaded video. Please upload MP4 or MOV.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap.release()
    if frame_count == 0:
        raise RuntimeError("Video has no readable frames. Try re-encoding it.")
    return (fps, width, height, frame_count)


def read_first_frame(video_path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("Unable to read the first frame from the video.")
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("The video seems empty or corrupted; first frame read failed.")
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return frame_rgb


def mask_from_input(data: Any, target_size: Tuple[int, int]) -> Image.Image:
    if data is None:
        raise ValueError("Please provide a mask by painting or uploading a black/white image.")

    mask_source = data
    if isinstance(data, dict):
        mask_source = data.get("mask") or data.get("image") or data.get("layers")

    if isinstance(mask_source, dict):
        if "layers" in mask_source:
            mask_source = mask_source["layers"]
        else:
            mask_source = mask_source.get("image") or mask_source.get("data")

    if isinstance(mask_source, list) and mask_source:
        # multiple layers -> merge alpha
        combined = None
        for layer in mask_source:
            layer_img = mask_from_input(layer, target_size)
            if combined is None:
                combined = np.array(layer_img, dtype=np.uint8)
            else:
                combined = np.maximum(combined, np.array(layer_img, dtype=np.uint8))
        return Image.fromarray(combined, mode="L")

    if isinstance(mask_source, str):
        mask_image = gr_processing_utils.decode_base64_to_image(mask_source)
    elif isinstance(mask_source, Image.Image):
        mask_image = mask_source
    else:
        mask_array = np.asarray(mask_source)
        mask_image = Image.fromarray(mask_array.astype(np.uint8))

    mask_image = mask_image.convert("L")
    mask_image = mask_image.resize(target_size, Image.NEAREST)
    mask_array = np.asarray(mask_image)
    mask_array = (mask_array > 0).astype(np.uint8) * 255
    return Image.fromarray(mask_array, mode="L")


def ensure_ffmpeg() -> None:
    try:
        subprocess.run(["ffmpeg", "-version"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("ffmpeg is unavailable in this Space. Enable it under Settings > Hardware.") from exc


def run_ffmpeg(args: List[str]) -> None:
    try:
        subprocess.run(args, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"ffmpeg failed: {exc.stdout}") from exc


DEFAULT_PROMPT = "remove watermark, clean background, keep details, photorealistic"
SKETCH_SUPPORT = GrImageEditor is not None


@spaces.GPU
def claim_gpu() -> str:
    """Hint to Spaces runtime that this app needs GPU."""
    return DEVICE


def clean_video(
    video_input: Any,
    sketch_data: dict,
    prompt: str,
    guidance_scale: float,
    steps: int,
    progress=gr.Progress(track_tqdm=True),
) -> Tuple[Optional[str], str]:
    video_path = resolve_video_path(video_input)
    if not video_path:
        return None, "Upload a video clip first."

    ensure_ffmpeg()

    tmp_root = Path(tempfile.mkdtemp(prefix="wmc_"))
    try:
        src_video = Path(video_path)
        fps, width, height, frame_count = read_metadata(src_video)
        if frame_count > fps * 12:
            return None, "This demo only supports clips of about 10 seconds or shorter. Please trim the input."

        mask_image = mask_from_input(sketch_data, (width, height))
        mask_np = np.array(mask_image)

        pipeline = get_pipeline()

        output_frames = tmp_root / "frames"
        output_frames.mkdir(exist_ok=True)

        cap = cv2.VideoCapture(str(src_video))
        if not cap.isOpened():
            raise RuntimeError("Cannot reopen the video stream for processing.")

        progress(0, desc="Removing watermark frame by frame...")
        for idx in range(frame_count):
            ok, frame = cap.read()
            if not ok:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_image = Image.fromarray(frame_rgb)
            mask_for_frame = Image.fromarray(mask_np, mode="L")

            result = pipeline(
                prompt or DEFAULT_PROMPT,
                image=frame_image,
                mask_image=mask_for_frame,
                guidance_scale=guidance_scale,
                num_inference_steps=steps,
            ).images[0]

            result.save(output_frames / f"{idx:05d}.png")
            progress((idx + 1) / max(frame_count, 1), desc=f"Processed {idx + 1}/{frame_count} frames")

        cap.release()

        audio_path = tmp_root / "audio.aac"
        run_ffmpeg(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(src_video),
                "-vn",
                "-acodec",
                "copy",
                str(audio_path),
            ]
        )

        merged_path = tmp_root / "merged.mp4"
        run_ffmpeg(
            [
                "ffmpeg",
                "-y",
                "-framerate",
                str(fps),
                "-i",
                str(output_frames / "%05d.png"),
                "-i",
                str(audio_path),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-shortest",
                str(merged_path),
            ]
        )

        final_path = Path(tempfile.gettempdir()) / f"cleaned_{merged_path.stat().st_mtime_ns}.mp4"
        shutil.copy2(merged_path, final_path)
        return str(final_path), "Done. Download the cleaned clip below."
    except Exception as exc:  # pragma: no cover - runtime safeguard
        return None, f"Processing failed: {exc}"
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


with gr.Blocks(title="Video Watermark Cleaner") as demo:
    gr.Markdown(
        """
        # Video Watermark Cleaner
        1. Upload a short MP4/MOV clip (about 10 seconds, <=720p recommended).  
        2. Paint the watermark once on the first frame using the brush.  
        3. Click **Start Cleaning** and wait for the processed video.
        """
    )

    with gr.Row():
        video_input = gr.Video(label="Upload video (<=10s)", sources=["upload"])
        if SKETCH_SUPPORT:
            mask_editor = GrImageEditor(
                label="Paint watermark area (white = remove)",
                image_mode="RGB",
            )
        else:
            mask_editor = gr.Image(
                label="Upload mask image (white = watermark)",
                type="numpy",
                image_mode="L",
            )

    status_box = gr.Markdown("Upload a video to load the first frame for masking.")
    frame_preview = gr.Image(label="First frame preview", interactive=False)

    if not SKETCH_SUPPORT:
        gr.Markdown(
            "Warning: The current Gradio version on this Space does not support drawing directly. "
            "Please upload a black/white mask image that matches the video resolution; white pixels mark the watermark region."
        )

    prompt_box = gr.Textbox(
        value=DEFAULT_PROMPT,
        lines=2,
        label="Prompt used for inpainting",
    )
    with gr.Row():
        guidance_slider = gr.Slider(3.0, 12.0, 7.5, label="Guidance scale")
        steps_slider = gr.Slider(20, 50, 32, step=1, label="Inference steps")

    submit_btn = gr.Button("Start Cleaning", variant="primary")
    result_video = gr.Video(label="Cleaned video", interactive=False)

    def update_preview(video_input: Any) -> Tuple[Optional[np.ndarray], str, Optional[np.ndarray]]:
        video_path = resolve_video_path(video_input)
        if not video_path:
            return None, "Upload a video to start.", None
        try:
            fps, width, height, frame_count = read_metadata(video_path)
            first_frame = read_first_frame(video_path)
            note = ""
            if width * height > 1280 * 720:
                note = "Warning: High resolution detected, expect slower processing."
            message = f"Frames: {frame_count} @ {fps:.2f}fps ({width}x{height}). {note}"
            if SKETCH_SUPPORT:
                return first_frame, message, first_frame
            return None, message + " Upload a mask image where white = watermark.", first_frame
        except Exception as exc:  # pragma: no cover - preview safeguard
            return None, f"Failed to load first frame: {exc}", None

    video_input.change(
        fn=update_preview,
        inputs=video_input,
        outputs=[mask_editor, status_box, frame_preview],
    )

    submit_btn.click(
        fn=clean_video,
        inputs=[video_input, mask_editor, prompt_box, guidance_slider, steps_slider],
        outputs=[result_video, status_box],
    )

if __name__ == "__main__":
    demo.launch()



