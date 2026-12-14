# Fremover · 去水印

[English](README.md)

Fremover 是本机运行的去水印工具，支持**视频、图片、PDF、Word** 四种文件：

| 文件 | 怎么去 | 成品 |
| --- | --- | --- |
| 视频（MP4 / MOV / MKV / WEBM…） | 视频修复模型参考前后帧，把被挡住的画面补回来 | MP4（H.264；10 位 / HDR 源输出 10 位 HEVC），保留每帧时间戳、全部音轨、字幕、章节和元数据 |
| 图片（PNG / JPG / WEBP / BMP / TIFF） | **自动识别**水印（也可框选），LaMa 图片修复模型补出自然纹理 | 与原图同格式，PNG 保留透明通道 |
| PDF | 单独存放的水印对象（文字、图片、表单对象、水印图层、水印批注）**直接从文件里删除**；扫描页、插图上印着的水印**自动识别**后按原分辨率就地修补 | 新 PDF；正文、文字层都保留 |
| Word（.docx；.doc / .wps / .rtf 需本机装有 Word） | 页眉里的文字水印、图片水印（Word / WPS 的「水印」功能生成的）**直接删除**；插图里印着的水印**自动识别**后修补放回 | 新 .docx，其他内容按字节原样保留 |

以下先介绍视频部分，图片 / PDF / Word 见[「图片、PDF、Word」](#图片pdfword)。

- **去除引擎**
  - **ProPainter（标准，默认）**：光流传播 + Transformer 视频修复（ICCV 2023）。借助前后帧的真实画面补洞，速度快、前后帧连贯不闪烁。
  - **MiniMax-Remover（高质量）**：基于 Wan2.1 的视频扩散模型（NeurIPS 2025），6 步采样。适合大块水印、固定机位（前后帧里也看不到背景）的素材，速度较慢。
  - **OpenCV（无显卡）**：传统逐帧修补，只作没有 NVIDIA 显卡时的兜底。
- **定位水印**
  - **自动检测**：在整段视频里均匀抽 8 帧，每帧像图片一样用 Florence-2 找水印、文字识别确认，再按位置归组：每帧都在的是全程水印；只在部分帧出现的（比如抖音水印前半段在左上、后半段跳到右下）逐帧比对它的样子，算出出现的时间段，**只在那段时间里修补**，列表里会写「出现在 0:00.0–0:08.3」；在相邻几帧换了位置、大小不变的是移动水印，自动勾上「随画面移动」交给 SAM 2.1 跟踪。轮廓由 SAM 2.1 抠出（像素级，不是一整块矩形）。没有 NVIDIA 显卡或 AI 没找到时，退回多帧统计找固定位置的候选。
  - **拖框 / 点选**：在画面上框住水印，SAM 2.1 自动分割；勾选“随画面移动”后逐帧跟踪移动的水印（在哪一帧标记都行，前后两个方向都跟踪，内存不随视频长度增长）。
  - 同一行里相邻的几段文字（如 “SAMPLE” 和 “WM”）会合并成一个候选。
  - 命令行另支持水印模板图匹配、自备遮罩图。
- **只动水印区域**：每个水印单独裁出一块（含周围上下文）以原分辨率送进模型，修好后羽化贴回；水印以外的像素按解码出的原始数据直接送进编码器，不做任何颜色转换。移动的水印按时间窗口只裁它在这一段里经过的范围，范围太大时缩短窗口而不是缩小画面。显存占用低（ProPainter 约 2 GB）。
- **不丢帧、不错位**：逐帧沿用原视频的时间戳，可变帧率的手机录像、录屏也不会丢帧或音画不同步；音轨比画面短时画面不会被截短。竖屏（带旋转信息）的视频输出为正向画面。

> ⚠️ ProPainter（NTU S-Lab License 1.0）与 MiniMax-Remover（CC BY-NC 4.0）**仅限非商业用途**。请只处理你拥有版权或已获授权的文件。

## 实测效果

720p 实拍素材（81 帧），叠加半透明文字水印 + 不透明圆形台标，与无水印原片对比水印区域的 PSNR（越高越接近原片）：

| 引擎 | 樱桃（镜头移动、水印压在主体上） | 小鸟 | 花丛 | 耗时 | 显存峰值 |
| --- | --- | --- | --- | --- | --- |
| 旧版 OpenCV | 22.2 dB | 28.3 dB | 29.1 dB | 5 秒 | — |
| **ProPainter** | **32.9 dB** | **37.2 dB** | **36.4 dB** | 21–30 秒 | 2.2 GB |
| MiniMax-Remover | 25.7 dB | 32.7 dB | 33.4 dB | 55–70 秒 | 3.5 GB |

MiniMax 是生成式模型，会“重画”出合理但不完全相同的内容，PSNR 会偏低；肉眼看两者都几乎无痕迹。自动检测 + SAM 精修在三段素材上找到台标的覆盖率 99.7–99.9%，文字水印在两段素材上 100%；第三段（文字压在浅色虚化背景上）需要手动拖框。测试机：RTX 5070 Ti Laptop 12 GB。

## 一键启动（推荐）

本机部署、公网域名、Cloudflare 共用隧道、Modal GPU 配置及排障步骤见[本机部署说明](DEPLOYMENT_LOCAL.md)。

双击项目根目录的：

- **`start-server.bat`**：后台启动服务（不留黑窗口），就绪后自动打开 <http://127.0.0.1:8615/>。重复双击会复用已在运行的服务。
- **`stop-server.bat`**：只停止本项目启动的服务进程。

日志在 `.local-server\web.stdout.log` / `web.stderr.log`。成品保存在 `output\` 文件夹，网页任务列表里可直接播放、下载或“打开文件夹”。

网页用法：拖入文件 → 选引擎 →「上传并定位水印」→ 勾选自动候选或在画面上拖框 →「预览」确认 →「开始去水印」。遮罩外扩、羽化、成品画质等在右上角「偏好设置」。界面默认英文，见下文「界面语言」。

## 图片、PDF、Word

**图片**：上传后自动识别水印并默认勾选，漏掉的可以在画面上拖框（或点一下）补上，SAM 2.1 找出轮廓；「预览效果」确认后开始。引擎有「AI 修复」（LaMa，默认；有显卡更快，没有也能用 CPU）、「文档净化」（拍的 / 扫的文件，见下）和「快速」（OpenCV）。

**自动识别是怎么做的**（图片、扫描页、文档插图通用，需要 NVIDIA 显卡）：

1. Florence-2（微软开源视觉模型）找出“像水印”的位置。它**每张图都会框出点什么**，干净照片上也会框一朵花，所以不能直接信。
2. 逐个确认：把框放大后做文字识别，读出真实字母 / 汉字才算水印（绝大多数水印是文字或带文字）；没有文字、又在角落里的只作为「未确认」候选，不默认勾选。
3. 平铺水印（同一行斜字铺满全图）：从文字识别结果里找同一角度、同样大小的 4 处以上文字，再按它们排出的网格补上被图片边缘截断的那几处。
4. 用 SAM 2.1 把确认的框抠成水印本身的轮廓，只修补水印像素。

自测（樱桃、花丛 6 张实拍底图 × 5 种水印：角落半透明英文、微博式中文署名、居中斜放大字、不透明台标、平铺斜字；外加 10 张无水印照片）：30 张全部识别出来，平铺水印覆盖 100%，居中大字覆盖 78–100%；10 张干净照片没有一处误判。每张约 0.6 秒，平铺约 2.5 秒。真实素材千差万别，结果仅供参考：识别不到的手动框选；画面里本来就有的文字（招牌、衣服上的字）有可能被当成水印，「水印范围」里看一眼再开始。

**PDF**：上传后自动分析每一页的内容流，列出像水印的对象：

- 文件自己标注成水印的（水印标记内容、名为“水印 / Watermark”的图层、水印批注）——默认勾选；
- 斜放或半透明、并且在大部分页面上重复（或文档只有一页）的文字、图片、图形对象——默认勾选；只在个别页出现的斜放 / 半透明对象列出但不勾选；
- 每页都重复出现的对象（页眉 Logo、公司名等）——列出来但**不**默认勾选，需要的话自己勾。

「水印范围」视图用绿色标出删除后会消失的部分，「去除效果」显示删除后的页面。删除只去掉这些对象的绘制指令，正文、排版、字体、链接都不动。

扫描件（每页是一张图片）里的水印没有单独对象可删，会自动识别：在前 3 页上找候选，再看它在其余页面（最多 12 页）上是不是**逐像素出现在同一位置**——扫描 App 后加的水印每页一模一样，而扫进来的内容（哪怕是每页都有的页眉）每张纸都会错开几个像素，这样就能把水印和页眉分开。每页同位置的**黑色**文字可能是没有扫描抖动的页眉，只列出不勾选；只有一两页的扫描件没法对比，找到的候选都不默认勾选。也可以自己在页面上拖框，默认「每一页」都在同一位置处理（只作用于同尺寸、同横竖方向的页面）。

扫描页默认用「**文档净化**」引擎而不是 AI 修复：AI 修复会把压在水印下的正文“重画”成看着像、其实错误的字；文档净化用大窗口中值滤波估出“纸 + 水印”的底色，除掉它，水印变回纸色、下面的黑字原样保留，不透明的台标直接填成纸色。自测（6 页合同扫描件，加居中半透明红色斜字 / 角落蓝色台标，另有一份无水印对照）：两种水印都识别出来，覆盖 100%，修补后正文清楚；斜字边缘偶尔留一点淡痕；无水印对照、带每页页眉也没有误判。

修补直接替换 PDF 里那张图片本身（原分辨率、原 JPEG / 灰度格式，同一个对象），所以 **OCR 文字层、链接、其他内容都不变**，文件大小基本不变。只有框到图片以外的矢量内容时，才把那一页整页转成图片。

不是扫描件的 PDF，会检查里面的插图（每份最多 12 张），插图上的水印同样自动识别、就地修补。

**Word**：上传后找出 Word / WPS「水印」功能生成的文字水印和图片水印（存在页眉里），以及页眉页脚里衬于文字下方的图形、页面背景（后两者不默认勾选）；正文插图（每份最多 12 张）里印着的水印也会自动识别，修补后替换回文档。本机装有 Microsoft Word 时会用 Word 排版出页面预览（每次约几秒）；没有 Word 也能删除，只是看不到预览。.doc / .wps / .rtf 会先用 Word 转成 .docx 再处理，成品是 .docx。

**限制**：PDF 里用矢量路径画出来的水印（文字被转成曲线、且不斜放不透明）目前识别不到，可以在页面上框选（那一页会转成图片）；没有 NVIDIA 显卡时图片类水印不能自动识别，只能框选；带打开密码的 PDF 需要先解除密码。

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
- `setup_models.py` 会下载约 3.9 GB：ProPainter 代码与权重（`third_party/`、`models/propainter`）、MiniMax-Remover（`models/minimax-remover`）、SAM 2.1 Large（`models/sam2.1-hiera-large`）、LaMa（`models/lama`，约 200 MB，带 MD5 校验）、Florence-2 Large（`models/florence-2-large`，约 1.5 GB，用于自动识别图片里的水印），都固定版本、不进 git。可只下载一部分：`setup_models.py lama florence sam2`。
- PDF / Word 用到的 pikepdf、pypdfium2（PDF 渲染，均可商用）、lxml、pywin32 已在 `requirements.txt` 里；Word 页面预览和 .doc 转换需要本机装有 Microsoft Word。已装过旧版本的，补一句 `pip install -r requirements.txt` 和 `setup_models.py lama florence` 即可（旧版用的 PyMuPDF 已不再需要，可 `pip uninstall pymupdf`）。
- 视频读写用 PyAV（`av`）。编码器自动选第一个可用的：x264 / x265（FFmpeg 带了才有，GPL）→ NVIDIA NVENC → Intel QSV → AMD AMF → Windows 自带 H.264（Media Foundation）；画质档位按 x264 的 CRF 对齐到各编码器。可用环境变量 `WMC_ENCODERS=h264_nvenc,hevc_nvenc` 指定或排序（比如模拟不带 x264 的商用版）。没有 10-bit 编码器时，10-bit 源会输出 8-bit H.264；ffmpeg 仍用于把音轨、字幕、元数据合并回成品。从 1.3 升级的，再运行一次 `pip install -r requirements.txt`。
- 缺少某个模型时，网页上对应的选项会变灰并提示原因，其他功能照常可用。

## 组件包（ProPainter / MiniMax）

ProPainter、MiniMax-Remover 体积大、许可证只允许非商业使用，所以不放进发布包，而是做成单独的组件包，个人版和商业版都可导入：

```bash
.venv\Scripts\python scripts\make_component_packs.py --bundle   # -> ..\组件包\组件包-P.zip、组件包-M.zip 和 ..\组件包.zip
```

- 每个包是不压缩的 ZIP，`manifest.json` 记录每个文件的大小和 SHA-256、许可证与来源；软件按 manifest 识别，不看文件名，改名不影响导入。MiniMax 的代码仓库没有许可证，包里只放权重，导入时按 manifest 里固定的 commit 从 GitHub 下载两个代码文件。
- **导入**：网页「偏好设置 → 导入模型包…」弹出 Windows 选择文件对话框（单个包或合集 `组件包.zip` 都行），或命令行 `python -m watermark_cleaner.components 组件包.zip`。
- 导入时先解压到 `.import-tmp`、逐个文件校验，全部通过才把整个 `third_party/…`、`models/…` 文件夹换进去；中途失败或取消，已安装的组件保持原样。离线导入 MiniMax 时权重照装，提示联网后再导入一次补上代码。导入记录在 `models/.packages.json`。
- 有去水印任务进行时不能导入。个人版、商业版都能导入。

## 打包发布（免安装版）

```bash
.venv\Scripts\python scripts\build_release.py                        # 个人版 -> ..\发布\Fremover-<版本>-个人版\ 
.venv\Scripts\python scripts\build_release.py --edition commercial   # 商业版（带授权码管理，写入 _edition.py）
.venv\Scripts\python scripts\build_release.py --zip --force          # 覆盖旧输出并另外压缩成 .zip
```

- 用 `.venv` 运行：把当前 Python（3.12）的解释器和标准库，以及 `requirements.txt` 实际需要的依赖包（按各包的 RECORD 挑文件，不带 pytest、残留的 PyMuPDF 等）复制到 `runtime/`；不联网下载。
- 带上 SAM 2.1、LaMa、Florence-2（Apache-2.0 / MIT 可再分发）和 PATH 上的 `ffmpeg.exe`（放在 `tools/`，附 GPL 许可证）；ProPainter / MiniMax 不打包，见上一节。
- 发布文件夹根目录是 **`Fremover.exe`**：双击打开 Fremover 窗口（Windows 自带的 WebView2 显示界面，没有浏览器地址栏），关闭窗口即退出、后台服务一起结束；已打开时再双击会切回原窗口。`Fremover.exe` 是 `scripts/assets/launcher.cs` 用 Windows 自带的 C# 编译器现编的小程序，只负责启动 `runtime\pythonw.exe -m watermark_cleaner.desktop`。日志在发布文件夹的 `.local-server\desktop.log`。
- 打包最后会用 `runtime\python.exe` 自检：能导入程序、窗口组件和 torch，版本标记正确，用的是包里的 ffmpeg。
- 从源码也能用窗口方式运行：`.venv\Scripts\pythonw -m watermark_cleaner.desktop`（`start-server.bat` 仍是浏览器方式，开发时用）。
- 个人版约 6.3 GB（未压缩），其中依赖包约 3.5 GB（大头是 PyTorch CUDA 版）、模型约 2.5 GB。

## Modal GPU

公网试用额度可通过 `WMC_TRIAL_QUOTA=1` 启用。它按访客 Cookie 和 IP 各限制每天 3 次，两者任一达到上限就暂停提交。同一公网 IP 下的访客共享 IP 额度。额度按部署机器的本地日期重置，并保存在 `.local-server/trial-quota.db`。浏览器通过 HTTPS 接收访客 Cookie。

启用时，源站应监听回环地址并通过 Cloudflare Tunnel 接收公网流量，Uvicorn 使用 `--no-proxy-headers`，确保应用只接受本机隧道提供的 `CF-Connecting-IP`。试用额度只是提交限制，公开路由前还需要配置访客文件隔离和上传限制。

Windows 本机负责解码、裁剪、遮罩合成、编码和音轨。选择 Modal 引擎后，云端只接收推理所需的连续画面与遮罩或待识别的帧。OpenCV 快速修复、矩形框选和视频预览可在本机运行。选择「AI 识别（Modal GPU）」调用 Florence 和 SAM，点选或启用移动水印跟踪会调用 SAM。

在 PowerShell 中运行以下命令，然后双击 `start-server.bat`。如果服务已启动，先双击 `stop-server.bat`。

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[modal]'
.\.venv\Scripts\modal.exe token new
.\.venv\Scripts\modal.exe deploy scripts/modal_gpu.py
New-Item -ItemType Directory -Force .local-server | Out-Null
Set-Content .local-server/modal-app.txt fremover-gpu
```

模型权重在 Modal 构建镜像时下载。ProPainter 和 MiniMax 的上游权重限非商业使用。最多启动一个 GPU 容器，优先 L4，缺货时使用 A10，空闲缩容窗口为 15 秒。

## 命令行

```bash
# 自动检测水印（全程、部分时段或移动的都行）
.venv\Scripts\python -m watermark_cleaner.cli --input in.mp4 --output out.mp4 --auto

# 框住水印（视频像素坐标 x0,y0,x1,y1），用高质量引擎
.venv\Scripts\python -m watermark_cleaner.cli --input in.mp4 --output out.mp4 --box 920,25,1160,75 --engine minimax

# 水印会移动：从第 30 帧的框开始逐帧跟踪
.venv\Scripts\python -m watermark_cleaner.cli --input in.mp4 --output out.mp4 --box 100,80,260,140 --box-frame 30 --track

# 水印模板图（透明通道 = 水印形状），或整帧遮罩图（255 = 水印）
.venv\Scripts\python -m watermark_cleaner.cli --input in.mp4 --output out.mp4 --template logo.png
.venv\Scripts\python -m watermark_cleaner.cli --input in.mp4 --output out.mp4 --mask mask.png
```

图片、PDF、Word：

```bash
# 图片：框住水印（图片像素坐标），默认 LaMa
.venv\Scripts\python -m watermark_cleaner.cli --input in.jpg --output out.jpg --auto
.venv\Scripts\python -m watermark_cleaner.cli --input in.jpg --output out.jpg --box 700,640,1060,700

# PDF / Word：先列出找到的水印对象，再删除默认勾选的（likely）、全部（all）或指定编号
.venv\Scripts\python -m watermark_cleaner.cli --input in.pdf --list
.venv\Scripts\python -m watermark_cleaner.cli --input in.pdf --output out.pdf --remove 1,3
.venv\Scripts\python -m watermark_cleaner.cli --input in.docx --output out.docx

# 扫描版 PDF：--auto 自动识别每页重复的水印（默认用文档净化引擎）；
# 或者用 --box 指定第 1 页按 144 dpi 渲染后的像素坐标，所有同尺寸页面都会修补
.venv\Scripts\python -m watermark_cleaner.cli --input scan.pdf --output out.pdf --auto
.venv\Scripts\python -m watermark_cleaner.cli --input scan.pdf --output out.pdf --box 890,1550,1160,1650
```

常用参数：`--engine propainter|minimax|lama|opencv`、`--dilate`（遮罩外扩像素，默认 3）、`--feather`（羽化，默认 3）、`--crf`（画质，默认 16）、`--minimax-steps`（默认 6）。`--help` 查看全部。

## 测试

```bash
.venv\Scripts\python -m pip install pytest
.venv\Scripts\python -m pytest
```

测试用 ffmpeg 现场生成小视频（可变帧率、音轨偏短、带旋转、10 位 HDR、多音轨 + 字幕），检查成品帧数、每帧时间戳、各条流和元数据是否完整，水印是否去掉、其余像素是否不变；装有 ProPainter 时还会实际跑一次修复。

## 界面语言

网页默认英文，右上角下拉框可切换为简体中文，切换后立即生效、不丢当前进度，选择记在浏览器里（`localStorage` 键 `wmc-lang`）。

- 网页文字：`src/watermark_cleaner/web/static/i18n.js`（`MESSAGES.en` / `MESSAGES.zh`，静态文字用 `data-i18n*` 属性）。
- 服务端提示（报错、自动识别的标签、任务阶段）：`src/watermark_cleaner/i18n.py`，以中文原文为键、`EN` 表给英文；网页每个请求带 `X-UI-Lang` 头，后台任务沿用提交时的语言。
- 加一种语言：在 `i18n.js` 复制 `MESSAGES.en` 翻译并登记到 `LANGUAGES`，再在 `i18n.py` 加对应的表和 `normalize()` 映射。
- 命令行输出和日志保持中文。

## 自用版与商用版（授权）

同一份代码，两种版本：

- **自用版**：从源码运行（`start-server.bat`、命令行）就是自用版。**不检查授权、不联网、不显示授权状态**，和以前完全一样。
- **商用版**：`scripts/build_release.py --edition commercial` 在发布包里写入 `app/watermark_cleaner/_edition.py`（`EDITION = "commercial"`；源码里没有这个文件，`.gitignore` 也忽略它）。商用版接入 [Fredicense](https://fredicense-api.freclcly.cn)：第一次联网领取试用，输入 `FRED-…` 授权码激活，之后可离线使用到凭证的离线期限；顶栏显示剩余天数，点开可激活或重新检查。未授权时“预览”和“开始去水印”被拒绝并弹出授权窗口，上传、识别、设置照常可用。

实现见 `licensing.py`：Fredicense TypeScript SDK 的 Python 移植（Ed25519 验签用固定公钥 `production-v1`、绑定产品 / 设备 / 版本范围、时间回退检测、服务器拒绝后离线也保持拒绝）；设备标识是 Windows MachineGuid 按 SDK 同样方式算出的哈希，授权状态用 DPAPI 加密保存在 `%LOCALAPPDATA%\Fremover\license.dat`。测试时可设 `WMC_EDITION=commercial` 打开商用行为（只能打开，不能关闭）。授权检查在 Python 里实现，能挡住普通用户，但不能防住修改程序本身的人。

## 提示

- 水印位置固定时**不要**勾选“随画面移动”：静态遮罩最稳，效果最好；跟踪只用于真正会移动的水印。
- 有残影：把「遮罩外扩」调大（如 6–8），水印的描边、发光会被一起盖住。
- 固定机位、水印下方的背景从未露出过：换「高质量」引擎（MiniMax），它会生成合理内容，而不是只能从前后帧借像素。
- 长视频按时间窗口分段处理，内存和显存不随时长增长；处理在后台排队进行，可以在任务列表里取消。
- HDR 视频会保留 10 位色深和色彩标记（BT.2020 / PQ / HLG），但母版显示元数据（MaxCLL 等）不会带过去。
- 图形字幕（DVD / 蓝光的图片字幕）放不进 MP4，会被去掉；文字字幕转为 MP4 字幕保留。

## 代码结构

| 模块 | 作用 |
| --- | --- |
| `pipeline.py` | 按水印分区裁剪、时间窗口重叠渐变、羽化合成、编码输出 |
| `engines/` | ProPainter、MiniMax-Remover、LaMa、文档净化、OpenCV 五个引擎（统一接口；LaMa、文档净化只用于图片和文档页面） |
| `still_detect.py` | 图片类水印自动识别：Florence-2 候选 + 文字识别确认 / 跨页逐像素对比、平铺网格补全、SAM 2.1 抠轮廓 |
| `documents/pdf_doc.py` | PDF 内容流分析（pikepdf）、水印对象删除、插图 / 扫描页就地替换（pikepdf），页面渲染（PDFium） |
| `documents/docx_doc.py` | Word 页眉水印识别与删除、插图替换（lxml），Word COM 导出预览 / 转换 .doc |
| `image_io.py` | 图片读写（中文路径、透明通道） |
| `video_detect.py` | 视频水印自动识别：抽帧 Florence-2 识别、按位置归组、逐帧算出现时间段、串出移动水印 |
| `detector.py` | 固定水印自动检测（时序统计 + 轮廓细化，AI 不可用时的退路） |
| `tracking.py` | SAM 2.1 框选/点选分割、流式逐帧跟踪、自动候选精修 |
| `processor.py` | 模板匹配定位 |
| `video_io.py` | OpenCV 解码、ffmpeg H.264 编码与音轨合并 |
| `web/` | FastAPI 服务与网页（任务队列见 `jobs.py`、`workflow.py`） |
| `i18n.py` | 服务端提示的中英文表（网页文字在 `web/static/i18n.js`） |
| `licensing.py` | 商用版授权（Fredicense 客户端）；自用版直接放行 |

`huggingface_space/` 是早期的 Hugging Face Space 原型，未随本次升级维护。

## 许可

本项目自己的代码使用 [MIT](LICENSE)。模型和第三方代码各有许可：ProPainter（NTU S-Lab License 1.0）和 MiniMax-Remover（CC BY-NC 4.0）只能非商业使用；SAM 2.1、LaMa、Florence-2 是 Apache-2.0 或 MIT；打包的 FFmpeg 是 GPL。MIT 不覆盖这些模型和组件。
