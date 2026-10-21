# 视频水印高级抠除工具 / High-Grade Video Watermark Cleaner

> 逐帧抠图 + 模板匹配 + 高质量修复，目标是达到接近 Photoshop 的去水印效果。

## 功能特点
- **模板驱动匹配**：提供一张水印截图（支持透明通道），程序自动在视频每一帧定位。
- **自适应遮罩**：可自动从模板中推断遮罩，或自备精细遮罩，支持膨胀、羽化等边缘优化。
- **双通道修复**：先通过 OpenCV inpaint 重建内容，再把非遮罩区域与原帧融合，最大限度保持画质。
- **音视频重组**：逐帧修复后自动把音频无损合并回成品视频。
- **日志 & 进度条**：实时了解处理状态，方便调参与定位问题。

## 环境安装

```bash
python -m venv .venv
.\.venv\Scripts\activate          # Windows PowerShell
pip install -e .
# 如果需要启用 LaMa 深度修复后端：
# pip install -e .[lama]
# （若下载失败，可先执行 `pip install simple-lama-inpainting==0.1.2` 后再安装）
```

> 依赖项包含 `opencv-python`、`numpy`、`tqdm`。如果想尝试 `opencv-contrib-python` 的高级修复算法，可自行安装并在代码中扩展。

请确保系统已安装 `ffmpeg`（并已加入 PATH），用于音频提取与合成。

## 基本用法

```bash
python -m watermark_cleaner.cli ^
  --input path\to\video.mp4 ^
  --template path\to\watermark.png ^
  --output path\to\clean_video.mp4
```

### 可选参数
- `--mask path\to\mask.png`：若模板没有透明通道，可提供显式二值遮罩（255 表示要抠除的区域）。
- `--invert-mask`：自动生成遮罩时反转黑白（适合暗色水印）。
- `--mask-threshold 235`：灰度阈值，调大可让遮罩覆盖更亮的像素。
- `--dilate 2`：膨胀次数，帮助遮罩覆盖发光边缘或抗锯齿层。
- `--feather 3`：羽化像素半径，柔化遮罩边缘，避免硬边。
- `--threshold 0.65`：模板匹配置信度阈值，提升可避免误检（0~1）。
- `--search-expansion 16`：跟踪时在旧位置周围扩大的像素范围，可加速并稳定匹配。
- `--detect-every 5`：每隔多少帧执行一次完整匹配（其余帧沿用跟踪结果），越小越稳但更慢。
- `--radius 3.0`：修复半径，越大越容易覆盖强对比水印，但可能模糊细节。
- `--inpaint-method telea/navier-stokes`：切换 OpenCV inpaint 策略。
- `--log debug`：输出更详细日志。
- `--no-progress`：关闭 tqdm 进度条（适合在 GUI/日志环境运行）。

## 工作流程
1. 载入模板 & 遮罩，预处理（膨胀、羽化）。
2. 打开视频逐帧读取，按设定频率进行模板匹配（失败时自动回退到上次成功位置）。
3. 根据匹配坐标生成全帧遮罩，调用 `cv2.inpaint` 修复水印区域。
4. 将修复结果与未受影响的区域融合，写入临时无音轨视频。
5. 使用 `ffmpeg` 把原始音频复制到新视频，输出最终成品。

## 启动 Web 应用

已内置 FastAPI Web 端，可在浏览器中上传文件并配置参数。

```bash
.\.venv\Scripts\activate
uvicorn watermark_cleaner.web.app:app --host 0.0.0.0 --port 8000 --reload
```

浏览器打开 `http://127.0.0.1:8000/`，新版本提供自动水印检测及逐帧预览：

1. 上传视频后系统会分析并分割出多个候选区域（无需准备模板）；
2. 候选区域会罗列在网页上，逐个勾选需要去除的水印区块，可随时取消或重新选择；
3. 点击“预览去除效果”即可携带当前勾选结果生成去水印预览，确认无误后再导出成品；
4. 若自动检测没有命中，可配合“遮罩膨胀”“羽化像素”等参数继续微调后再次预览；

> Web 端处理仍会占用本机算力，长视频建议耐心等待；如需集群或后台任务，可将 `WatermarkRemovalPipeline` 托管到 Celery/RQ 等任务队列。

## 提升效果的小提示
- 自动检测依赖水印在整个视频中保持稳定位置与形状，若素材中水印闪烁或移动，可先剪成稳定片段分别处理。
- 遮罩内若仍有残影，可适当增大 `遮罩膨胀次数` 或 `修复半径`；若背景复杂，可尝试把羽化调高一些。
- 处理完成后如果画面略模糊，可减小修复半径或切换为 `Telea` 算法；若出现纹理断裂，可改用 `Navier-Stokes`。
- 命令行模式仍支持自备模板与遮罩，适用于自动检测效果不理想的场景。

## 常见问题
- **报错找不到 ffmpeg**：安装后把 ffmpeg 的 `bin` 路径加入环境变量。
- **匹配失败**：检查模板是否与视频帧一致、是否有透明通道；必要时调低 `--threshold`。
- **画面有明显涂抹**：尝试使用 `--inpaint-method navier-stokes`，或减小 `--radius` 并增加羽化。

欢迎根据需求继续扩展，如：批量处理、多模板切换、半透明水印的 alpha 拟合、基于深度学习的修复模型等。




## Deploy on Hugging Face Space

1. Copy huggingface_space/app.py into your Space as app.py (replace the existing file).
2. Replace the Space requirements.txt with huggingface_space/requirements.txt from this repo.
3. In the Space settings select a GPU runtime (A10 or T4) so the diffusion model and ffmpeg have enough resources.
4. Restart the Space, upload a <=10s MP4/MOV, paint the watermark mask on the first frame, then click Start Cleaning.
5. The pipeline reuses the image inpainting model for every frame and remuxes the original audio into the cleaned video.

> Tip: If you hit out-of-memory, lower the guidance scale / steps sliders or downscale the video before uploading.
