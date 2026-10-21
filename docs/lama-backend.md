# LaMa Backend Usage

This project now supports an optional deep-learning watermark/logo remover powered by [simple-lama-inpainting](https://pypi.org/project/simple-lama-inpainting/).

## Installation

```bash
pip install simple-lama-inpainting
# install PyTorch manually if it is not pulled in automatically
```

- CPU-only inference works but is slow; a CUDA-enabled GPU is highly recommended.
- The first invocation will download LaMa model weights (~100 MB) into the user cache directory.

## Command Line

```bash
python -m watermark_cleaner.cli \
  --input path/to/video.mp4 \
  --template path/to/logo.png \
  --output path/to/output.mp4 \
  --backend lama
```

CLI options remain the same; only `--backend lama` switches from OpenCV inpainting to LaMa.

## Web UI

1. Upload the source video and run “上传并分析水印”.
2. In step 3 select **LaMa 深度模型** under “处理引擎”.
3. Click **预览去除效果** to verify a single frame, then run the full export.

If the backend is not installed, the API will respond with `simple-lama-inpainting is not installed`. Install the package and restart the server.
