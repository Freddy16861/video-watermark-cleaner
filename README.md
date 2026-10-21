# 视频去水印 / Video Watermark Cleaner

本机运行的视频去水印工具：找到水印 → 用视频修复模型参考前后帧把被挡住的画面补回来 → 输出 H.264 成品并保留原音轨。

- **去除引擎**
  - **ProPainter（标准，默认）**：光流传播 + Transformer 视频修复（ICCV 2023）。借助前后帧的真实画面补洞，速度快、前后帧连贯不闪烁。
  - **MiniMax-Remover（高质量）**：基于 Wan2.1 的视频扩散模型（NeurIPS 2025），6 步采样。适合大块水印、固定机位（前后帧里也看不到背景）的素材，速度较慢。
  - **OpenCV（无显卡）**：传统逐帧修补，只作没有 NVIDIA 显卡时的兜底。
- **定位水印**
  - **自动检测**：多帧统计找出固定位置的水印候选，再用 SAM 2.1 精修出水印的真实轮廓（像素级，不是一整块矩形）。
  - **拖框 / 点选**：在画面上框住水印，SAM 2.1 自动分割；勾选“随画面移动”后逐帧跟踪移动的水印。
  - 命令行另支持水印模板图匹配、自备遮罩图。
- **只动水印区域**：每个水印单独裁出一块（含周围上下文）以原分辨率送进模型，修好后羽化贴回，水印以外的像素完全不变；显存占用低（ProPainter 约 2 GB）。

> ⚠️ ProPainter（NTU S-Lab License 1.0）与 MiniMax-Remover（CC BY-NC 4.0）**仅限非商业用途**。请只处理你拥有版权或已获授权的视频。

## 实测效果

720p 实拍素材（81 帧），叠加半透明文字水印 + 不透明圆形台标，与无水印原片对比水印区域的 PSNR（越高越接近原片）：

| 引擎 | 樱桃（镜头移动、水印压在主体上） | 小鸟 | 花丛 | 耗时 | 显存峰值 |
| --- | --- | --- | --- | --- | --- |
| 旧版 OpenCV | 22.2 dB | 28.3 dB | 29.1 dB | 5 秒 | — |
| **ProPainter** | **32.9 dB** | **37.2 dB** | **36.4 dB** | 21–30 秒 | 2.2 GB |
| MiniMax-Remover | 25.7 dB | 32.7 dB | 33.4 dB | 55–70 秒 | 3.5 GB |

MiniMax 是生成式模型，会“重画”出合理但不完全相同的内容，PSNR 会偏低；肉眼看两者都几乎无痕迹。自动检测 + SAM 精修在三段素材上找到台标的覆盖率 99.7–99.9%，文字水印在两段素材上 100%；第三段（文字压在浅色虚化背景上）需要手动拖框。测试机：RTX 5070 Ti Laptop 12 GB。

## 一键启动（推荐）

双击项目根目录的：

- **`start-server.bat`**：后台启动服务（不留黑窗口），就绪后自动打开 <http://127.0.0.1:8615/>。重复双击会复用已在运行的服务。
- **`stop-server.bat`**：只停止本项目启动的服务进程。

日志在 `.local-server\web.stdout.log` / `web.stderr.log`。成品保存在 `output\` 文件夹，网页任务列表里可直接播放、下载或“打开文件夹”。

网页用法：拖入视频 → 选引擎（标准 / 高质量 / 无显卡）→「上传并定位水印」→ 勾选自动候选或在画面上拖框 →「预览这一帧」确认 →「开始去水印」。遮罩外扩、羽化、成品画质等在右上角「偏好设置」。

## 首次安装

需要：Windows + Python 3.10+、[ffmpeg](https://www.gyan.dev/ffmpeg/builds/)（加入 PATH）、NVIDIA 显卡（AI 引擎和 SAM 需要；没有显卡只能用 OpenCV 引擎）。

```bash
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e . --no-deps
.venv\Scripts\python scripts\setup_models.py
```

- RTX 50 系（Blackwell）必须用 cu128 或更新的 PyTorch；老显卡可换成 `cu126` 等索引。
- `setup_models.py` 会下载约 3.7 GB：ProPainter 代码与权重（`third_party/`、`models/propainter`）、MiniMax-Remover（`models/minimax-remover`）、SAM 2.1 Large（`models/sam2.1-hiera-large`），都固定版本、不进 git。可只下载一部分：`setup_models.py propainter sam2`。
- 缺少某个模型时，网页上对应的选项会变灰并提示原因，其他功能照常可用。

## 命令行

```bash
# 自动检测固定位置的水印
.venv\Scripts\python -m watermark_cleaner.cli --input in.mp4 --output out.mp4 --auto

# 框住水印（视频像素坐标 x0,y0,x1,y1），用高质量引擎
.venv\Scripts\python -m watermark_cleaner.cli --input in.mp4 --output out.mp4 --box 920,25,1160,75 --engine minimax

# 水印会移动：从第 30 帧的框开始逐帧跟踪
.venv\Scripts\python -m watermark_cleaner.cli --input in.mp4 --output out.mp4 --box 100,80,260,140 --box-frame 30 --track

# 水印模板图（透明通道 = 水印形状），或整帧遮罩图（255 = 水印）
.venv\Scripts\python -m watermark_cleaner.cli --input in.mp4 --output out.mp4 --template logo.png
.venv\Scripts\python -m watermark_cleaner.cli --input in.mp4 --output out.mp4 --mask mask.png
```

常用参数：`--engine propainter|minimax|opencv`、`--dilate`（遮罩外扩像素，默认 3）、`--feather`（羽化，默认 3）、`--crf`（画质，默认 16）、`--minimax-steps`（默认 6）。`--help` 查看全部。

## 提示

- 水印位置固定时**不要**勾选“随画面移动”：静态遮罩最稳，效果最好；跟踪只用于真正会移动的水印。
- 有残影：把「遮罩外扩」调大（如 6–8），水印的描边、发光会被一起盖住。
- 固定机位、水印下方的背景从未露出过：换「高质量」引擎（MiniMax），它会生成合理内容，而不是只能从前后帧借像素。
- 长视频按时间窗口分段处理，内存和显存不随时长增长；处理在后台排队进行，可以在任务列表里取消。

## 代码结构

| 模块 | 作用 |
| --- | --- |
| `pipeline.py` | 按水印分区裁剪、时间窗口重叠渐变、羽化合成、编码输出 |
| `engines/` | ProPainter、MiniMax-Remover、OpenCV 三个引擎（统一接口） |
| `detector.py` | 固定水印自动检测（时序统计 + 轮廓细化） |
| `tracking.py` | SAM 2.1 框选/点选分割、流式逐帧跟踪、自动候选精修 |
| `processor.py` | 模板匹配定位 |
| `video_io.py` | OpenCV 解码、ffmpeg H.264 编码与音轨合并 |
| `web/` | FastAPI 服务与网页（任务队列见 `jobs.py`、`workflow.py`） |

`huggingface_space/` 是早期的 Hugging Face Space 原型，未随本次升级维护。
