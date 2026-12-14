# Fremover

**A local watermark remover for videos, images, PDFs and Word files, with AI detection, pixel-accurate masks and video inpainting that keeps every frame, audio track and subtitle.**

[中文说明](README.zh-CN.md)

| File | How the watermark is removed | Output |
| --- | --- | --- |
| Video (MP4, MOV, MKV, WEBM…) | A video inpainting model fills the area from neighbouring frames | MP4 (H.264, or 10-bit HEVC for 10-bit/HDR sources) with original timestamps, all audio tracks, subtitles, chapters and metadata |
| Image (PNG, JPG, WEBP, BMP, TIFF) | Detected automatically (or boxed by hand) and filled with LaMa | Same format; PNG keeps transparency |
| PDF | Watermark objects (text, images, layers, annotations) are deleted from the file; watermarks printed on scans or figures are detected and repaired in place | New PDF with text layer intact |
| Word (.docx; .doc, .wps, .rtf need Word installed) | Header watermarks are deleted; watermarks inside pictures are repaired | New .docx; everything else is kept byte for byte |

## Highlights

- **Engines:** ProPainter (default, fast and temporally stable), MiniMax-Remover (diffusion, for large watermarks on static shots), and an OpenCV fallback for machines without an NVIDIA GPU.
- **Detection:** Florence-2 finds candidates on sampled frames, OCR confirms them, and SAM 2.1 cuts the exact outline. It finds watermarks that appear only for part of a video and works out the time range, and it tracks moving watermarks frame by frame.
- **Only the watermark changes:** each watermark is cropped with context, repaired at full resolution and feathered back. Every other pixel goes to the encoder untouched.
- **No dropped frames:** variable frame rate, rotation, short audio tracks and HDR are handled.

On 720p test clips, ProPainter scored 32.9–37.2 dB PSNR in the watermark area, against 22.2–29.1 dB for plain OpenCV inpainting (RTX 5070 Ti Laptop, about 2.2 GB VRAM). The Chinese README has the full table.

## Install

Windows, Python 3.10+, [FFmpeg](https://www.gyan.dev/ffmpeg/builds/) on `PATH`, and an NVIDIA GPU for the AI engines.

```bash
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e . --no-deps
.venv\Scripts\python scripts\setup_models.py
```

`setup_models.py` downloads about 3.9 GB of pinned model weights (ProPainter, MiniMax-Remover, SAM 2.1, LaMa, Florence-2). They are not stored in git. To get only some of them, run `setup_models.py lama florence sam2`. RTX 50-series cards need a CUDA 12.8+ PyTorch build.

## Use

Double-click `start-server.bat`; it opens http://127.0.0.1:8615/ in the background. `stop-server.bat` stops it. In the page: drop a file, pick an engine, detect watermarks or draw a box, preview, then start. Results go to `output\`. The UI is in English by default and can switch to Chinese.

Command line:

```bash
.venv\Scripts\python -m watermark_cleaner.cli --input in.mp4 --output out.mp4 --auto
.venv\Scripts\python -m watermark_cleaner.cli --input in.mp4 --output out.mp4 --box 920,25,1160,75 --engine minimax
.venv\Scripts\python -m watermark_cleaner.cli --input in.mp4 --output out.mp4 --box 100,80,260,140 --box-frame 30 --track
```

The Chinese README lists more options, including images, PDF and Word. Optional Modal cloud GPU inference and a standalone Windows build (`scripts\build_release.py`) are documented there too.

## Tests

```bash
.venv\Scripts\python -m pip install pytest
.venv\Scripts\python -m pytest
```

The tests generate small videos with FFmpeg (variable frame rate, short audio, rotation, 10-bit HDR, multiple tracks and subtitles) and check frame counts, timestamps, streams, metadata, and that pixels outside the mask are unchanged.

## Responsible use

Only process files you own or have permission to edit. Removing watermarks from other people's work may break copyright law or platform terms.

## License

This project's own code is [MIT](LICENSE). Models and third-party code keep their own licenses, which MIT does not override:

- ProPainter (NTU S-Lab License 1.0) and MiniMax-Remover (CC BY-NC 4.0): **non-commercial use only**.
- SAM 2.1, LaMa and Florence-2: Apache-2.0 or MIT.
- FFmpeg, when bundled in a release: GPL.
