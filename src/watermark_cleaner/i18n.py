"""Language of user-facing messages (web UI errors, labels, job stages).

The Chinese text is the message id: `tr("任务不存在。")` returns it unchanged for "zh" and
the English entry for "en" (the default). Templates take named fields:
`tr("第 {page} 页", page=3)`. The web app sets the language per request from the
`X-UI-Lang` header; background work runs with the language of the request that started it.
Logs stay as they are.
"""

from __future__ import annotations

import contextvars
from typing import Any

DEFAULT_LANGUAGE = "en"
LANGUAGES = ("en", "zh")
_LANG: contextvars.ContextVar[str] = contextvars.ContextVar("ui_lang", default=DEFAULT_LANGUAGE)


def normalize(code: str | None) -> str:
    code = (code or "").lower()
    return "zh" if code.startswith("zh") else DEFAULT_LANGUAGE


def get_language() -> str:
    return _LANG.get()


def set_language(code: str | None) -> contextvars.Token:
    return _LANG.set(normalize(code))


def tr(message: str, **fields: Any) -> str:
    if _LANG.get() != "zh":
        message = EN.get(message, message)
    return message.format(**fields) if fields else message


EN = {
    # media
    "视频": "video", "图片": "image", "Word 文档": "Word document",
    # web app
    "无法编码图片。": "Couldn't encode the image.",
    "未知引擎：{name}": "Unknown engine: {name}",
    "{engine} 不能处理{media}，请换一个引擎。": "{engine} can't process this {media}. Pick another engine.",
    "{engine} 不可用：{reason}": "{engine} is unavailable: {reason}",
    "不支持的文件类型 {suffix}，请上传视频、图片、PDF 或 Word 文档。":
        "Unsupported file type {suffix}. Upload a video, image, PDF or Word document.",
    "(无扩展名)": "(no extension)",
    "{suffix} 需要先用 Word 转成 .docx（{reason}），请另存为 .docx 后上传。":
        "{suffix} files must be converted to .docx in Word first ({reason}). Save as .docx and upload again.",
    "无法读取这个{media}：{error}": "Couldn't read this {media}: {error}",
    "视频没有可读取的画面。": "The video has no readable frames.",
    "PDF 没有页面。": "The PDF has no pages.",
    "自动检测失败：{error}": "Automatic detection failed: {error}",
    "自动候选 {n}": "Auto candidate {n}",
    "分析文档失败：{error}": "Couldn't analyze the document: {error}",
    "图片里的水印无法自动识别：{reason}。可以在画面上框选。":
        "Watermarks in pictures can't be found automatically: {reason}. You can draw a box around them.",
    "自动识别图片里的水印失败：{error}": "Finding watermarks in the picture failed: {error}",
    "无法使用框选/点选：{reason}": "Box and point selection are unavailable: {reason}",
    "请在画面上点一下或拖一个框。": "Click on the picture or drag a box.",
    "Word 文档请在列表里勾选识别出的水印；它们会从文件里直接删除。":
        "For Word documents, tick the watermarks found in the list. They're deleted straight from the file.",
    "分割失败：{error}": "Segmentation failed: {error}",
    "这个位置没有分割出物体，换个位置或改用拖框试试。":
        "Nothing was found at that spot. Try another spot, or drag a box instead.",
    "手动选区 {n}": "Manual selection {n}",
    "水印区域不存在。": "That watermark area no longer exists.",
    "请至少选择一个水印区域。": "Select at least one watermark area.",
    "预览失败：{error}": "Preview failed: {error}",
    "这个引擎正在处理任务，等任务结束后再预览，或换一个引擎。":
        "This engine is busy with a job. Preview again when it's done, or pick another engine.",
    "去水印": "clean",
    "任务不存在。": "Job not found.",
    "成品不存在。": "Output file not found.",
    "服务出错：{error}": "Server error: {error}",
    # job stages
    "排队中": "Queued", "准备中": "Preparing", "已完成": "Done", "已取消": "Cancelled", "失败": "Failed",
    "加载模型": "Loading model", "准备遮罩": "Preparing masks", "去除水印": "Removing watermark",
    "修补插图里的水印": "Repairing watermarks in pictures", "删除水印对象": "Deleting watermark objects",
    "修补页面图像": "Repairing page images", "跟踪移动水印 {n}/{total}": "Tracking moving watermark {n}/{total}",
    "任务已取消。": "Job cancelled.",
    # engines
    "未知引擎 '{name}'，可选：{options}": "Unknown engine '{name}'. Options: {options}",
    "未安装 PyTorch": "PyTorch isn't installed",
    "未检测到可用的 NVIDIA 显卡（CUDA）": "No usable NVIDIA graphics card (CUDA) found",
    "文档净化": "Document cleanup",
    "把水印变回纸色，压在水印下的文字原样保留。适合扫描件、合同、书页这类白底黑字的文档；不适合照片和彩色画面。":
        "Turns the watermark back into paper colour and keeps the text under it. Right for scans, contracts and book pages (dark text on light paper). Not for photos or colourful pictures.",
    "LaMa 图片修复": "LaMa image repair",
    "专为单张图片训练的 AI 修复模型。适合照片、截图、插图上的水印，大块也能补出自然纹理；压在文字上的水印会把文字一起改掉，扫描件请用文档净化。有显卡更快，没有也能用。":
        "An AI repair model trained for single images. Right for watermarks on photos, screenshots and illustrations; fills even large areas with natural texture. It repaints text under the watermark too, so use Document cleanup for scans. Faster with a graphics card, works without one.",
    "缺少 LaMa 权重，请运行 scripts/setup_models.py lama": "LaMa weights are missing. Run scripts/setup_models.py lama",
    "MiniMax-Remover 扩散": "MiniMax-Remover diffusion",
    "视频生成模型把水印下面的内容重新画出来。适合大水印、复杂纹理（树叶、水面、衣服）和固定机位；最慢，需要约 10 GB 显存，画出的是合理的内容，细小文字和精确图案可能不准。":
        "A video generation model redraws what the watermark hides. Right for large watermarks, busy textures (leaves, water, clothing) and fixed shots. Slowest, needs about 10 GB of video memory; it paints plausible content, so fine text or exact patterns may come out wrong.",
    "缺少 MiniMax-Remover 代码，请联网后在偏好设置里导入组件包-M.zip":
        "MiniMax-Remover code is missing. Go online and import 组件包-M.zip in Preferences",
    "缺少 MiniMax-Remover 权重，请在偏好设置里导入组件包-M.zip":
        "MiniMax-Remover weights are missing. Import 组件包-M.zip in Preferences",
    "OpenCV 快速": "OpenCV fast",
    "传统算法，不用显卡，几秒出结果。适合小水印、背景是纯色或平滑渐变的情况（黑边上的字、天空、墙面）；背景复杂会留下一块模糊的涂抹痕迹。":
        "Classic algorithm: no graphics card, done in seconds. Right for small watermarks on plain or smooth backgrounds (text on black bars, sky, walls). On busy backgrounds it leaves a blurry smudge.",
    "ProPainter 光流传播": "ProPainter optical flow",
    "从前后帧借真实画面补上水印处，不闪烁。适合大多数视频，尤其镜头或画面在动、水印后面的东西在别的帧里露出来过的情况；固定机位又遇上大水印时可能发糊。":
        "Fills the watermark with real pixels borrowed from nearby frames, no flicker. Right for most videos, especially when the camera or scene moves so what's behind the watermark shows in other frames. A large watermark on a fixed shot may come out soft.",
    "缺少 ProPainter 代码，请在偏好设置里导入组件包-P.zip":
        "ProPainter code is missing. Import 组件包-P.zip in Preferences",
    "缺少 ProPainter 权重 {files}，请在偏好设置里导入组件包-P.zip":
        "ProPainter weights are missing ({files}). Import 组件包-P.zip in Preferences",
    # pipeline & io
    "遮罩为空：没有需要去除的区域。": "The mask is empty: there's nothing to remove.",
    "显存不足（处理区域 {w}x{h}，{frames} 帧）。可换用 ProPainter 引擎，或减小遮罩范围后重试。":
        "Out of video memory (area {w}x{h}, {frames} frames). Switch to the ProPainter engine, or shrink the mask and try again.",
    "遮罩尺寸 {mw}x{mh} 与视频 {w}x{h} 不一致。": "Mask size {mw}x{mh} doesn't match the video size {w}x{h}.",
    "遮罩尺寸 {mw}x{mh} 与图片 {w}x{h} 不一致。": "Mask size {mw}x{mh} doesn't match the image size {w}x{h}.",
    "读取预览帧失败。": "Couldn't read the preview frame.",
    "无法读取图片：{name}": "Couldn't read the image: {name}",
    "无法编码 {suffix} 图片。": "Couldn't encode the {suffix} image.",
    "无效的会话编号。": "Invalid session id.",
    "会话不存在或已过期，请重新上传视频。": "This session doesn't exist or has expired. Upload the file again.",
    "找不到 ffmpeg，请先安装并加入 PATH（例如 winget install Gyan.FFmpeg）。":
        "ffmpeg wasn't found. Install it and add it to PATH (for example: winget install Gyan.FFmpeg).",
    "无法打开视频：{path}": "Couldn't open the video: {path}",
    "读取第 {index} 帧失败。": "Couldn't read frame {index}.",
    "视频编码失败：{error}": "Video encoding failed: {error}",
    "找不到可用的视频编码器。": "No working video encoder was found.",
    # license (commercial edition)
    "这个版本不需要授权。": "This edition doesn't need a license.",
    "无法连接授权服务，请检查网络后重试": "Can't reach the license service. Check your connection and try again.",
    "授权服务响应异常，请稍后重试": "The license service sent an unexpected reply. Try again later.",
    "授权凭证签名或格式无效": "The license credential is invalid or has been tampered with.",
    "凭证不属于此产品": "This license is for another product.",
    "凭证不属于此设备": "This license belongs to another computer.",
    "当前软件版本不在授权范围内": "This version of Fremover isn't covered by your license.",
    "检测到系统时间回退，请恢复正确时间后重试": "The system clock was set back. Correct the time and try again.",
    "授权已到期，请续期或激活新授权": "Your license has expired. Renew it or enter a new license code.",
    "离线宽限已结束，请联网验证": "The offline period is over. Connect to the internet to verify your license.",
    "请联网领取试用或激活授权": "Connect to the internet to start the trial, or enter a license code.",
    "本地授权数据损坏，请重新激活": "The saved license is damaged. Enter your license code again.",
    "本地授权存储失败，请检查权限": "Couldn't save the license. Check that your user folder is writable.",
    "授权码无效，请检查后重试": "That license code isn't valid. Check it and try again.",
    "这个授权码已达到设备数量上限": "This license code is already in use on the maximum number of computers.",
    "这台电脑已被解除授权，请重新激活": "This computer was removed from the license. Enter the code again to reactivate.",
    "授权已被停用": "This license has been suspended.",
    "授权已被撤销": "This license has been revoked.",
    "试用已关闭，请激活授权": "The trial isn't available. Enter a license code.",
    "产品暂不可用": "Fremover isn't available right now.",
    "请求过于频繁，请稍后重试": "Too many attempts. Wait a minute and try again.",
    "授权码格式不正确": "That doesn't look like a license code.",
    "服务器已确认当前授权不可用，请联网处理或激活新授权": "The license service has withdrawn this license. Enter a new code or contact the seller.",
    "授权请求失败": "The license request failed.",
    "无法把原音轨合并回成品视频。": "Couldn't merge the original audio back into the output video.",
    # SAM / Florence
    "缺少 SAM 2.1 权重，请运行 scripts/setup_models.py sam2": "SAM 2.1 weights are missing. Run scripts/setup_models.py sam2",
    "SAM 2.1 不可用：{reason}": "SAM 2.1 is unavailable: {reason}",
    "没有可用的 NVIDIA 显卡时不能点选，请在画面上拖一个框。": "Clicking needs an NVIDIA graphics card. Drag a box on the picture instead.",
    "缺少 Florence-2 权重，请运行 scripts/setup_models.py florence":
        "Florence-2 weights are missing. Run scripts/setup_models.py florence",
    "自动识别不可用：{reason}": "Automatic detection is unavailable: {reason}",
    "每页相同位置的黑色文字（可能是页眉，未确认）": "Black text in the same place on every page (maybe a header, unconfirmed)",
    "疑似文字水印（未确认）": "Possible text watermark (unconfirmed)",
    "文字水印": "Text watermark",
    "疑似台标（无文字，未确认）": "Possible logo (no text, unconfirmed)",
    "平铺水印": "Tiled watermark",
    "每页重复的水印": "Watermark repeated on every page",
    "AI 识别": "Found by AI",
    "移动水印": "Moving watermark",
    "会跟踪画面移动": "followed as it moves",
    "出现在 {ranges}": "shown {ranges}",
    "{what}（{where}）": "{what}, {where}",
    "左上角": "top left", "顶部": "top", "右上角": "top right", "左侧": "left", "中间": "centre",
    "右侧": "right", "左下角": "bottom left", "底部": "bottom", "右下角": "bottom right",
    "已确认": "confirmed",
    "未确认，预览后再决定": "unconfirmed, preview before deciding",
    "第 {page} 页插图里的{label}": "{label} in a picture on page {page}",
    "插图 {name} 里的{label}": "{label} in picture {name}",
    "修补后放回文档": "repaired and put back into the document",
    # PDF
    "未安装 pikepdf，请运行 pip install pikepdf pypdfium2": "pikepdf isn't installed. Run pip install pikepdf pypdfium2",
    "未安装 pypdfium2，请运行 pip install pikepdf pypdfium2": "pypdfium2 isn't installed. Run pip install pikepdf pypdfium2",
    "未安装 pikepdf / pypdfium2，请运行 pip install -r requirements.txt":
        "pikepdf / pypdfium2 aren't installed. Run pip install -r requirements.txt",
    "无法读取 PDF 里的图片：{error}": "Can't read a picture in the PDF: {error}",
    "这个 PDF 有打开密码，请先解除密码再上传。": "This PDF is password-protected. Remove the password and upload it again.",
    "文字": "Text", "图形对象": "Graphic object", "标记为水印的内容": "Content marked as watermark",
    "批注": "Annotation", "水印批注": "Watermark annotation", "图章批注": "Stamp annotation",
    "水印图层 {name}": "Watermark layer {name}", "对象": "Object", "不可见文字": "Invisible text",
    "「{text}」": "“{text}”",
    "每页都有": "on every page", "共 {count} 处": "{count} places", "斜放": "slanted", "半透明": "translucent",
    "文件标注为水印": "marked as watermark in the file",
    "第 {page} 页": "page {page}", "第 {first}–{last} 页": "pages {first}–{last}", "{count} 页": "{count} pages",
    "无法编码修补后的图片。": "Couldn't encode the repaired picture.",
    "无法编码页面图像。": "Couldn't encode the page image.",
    # Word
    "未安装 lxml，请运行 pip install lxml": "lxml isn't installed. Run pip install lxml",
    "页眉": "header", "页脚": "footer", "正文": "body",
    "这不是有效的 .docx 文件（可能是旧版 .doc 或已加密）。":
        "This isn't a valid .docx file (it may be an old .doc, or encrypted).",
    "文件里没有 Word 正文（word/document.xml）。": "The file has no Word body (word/document.xml).",
    "页面背景（颜色或图片）": "Page background (color or picture)",
    "文字水印「{text}」": "Text watermark “{text}”",
    "图片水印 {name}": "Picture watermark {name}",
    "衬于文字下方的图形": "Shape behind the text",
    "（衬于文字下方）": " (behind the text)",
    "位于{parts} · 共 {count} 处": "in the {parts} · {count} places",
    "、": ", ",
    "Word 标注为水印": "marked as watermark by Word",
    "未检测到 Microsoft Word": "Microsoft Word wasn't found",
    "未安装 pywin32": "pywin32 isn't installed",
    # desktop window
    "还有去水印任务没完成，关闭窗口会中止它们。确定关闭吗？":
        "Some removal jobs haven't finished. Closing the window stops them. Close anyway?",
    # component packages
    "组件包的 manifest.json 已损坏：{error}": "The package's manifest.json is damaged: {error}",
    "不认识这个组件包（{name}），请确认下载的是 Fremover 组件包。": "Unknown package ({name}). Make sure it's a Fremover component package.",
    "这个组件包需要 Fremover {need} 或更新版本（当前 {have}）。": "This package needs Fremover {need} or later (you have {have}).",
    "组件包里有不允许的路径：{path}": "The package contains a path that isn't allowed: {path}",
    "这不是 ZIP 文件：{name}": "This isn't a ZIP file: {name}",
    "{name} 里没有 manifest.json，也没有组件包，不是 Fremover 组件包。": "{name} has no manifest.json and no packages inside. It isn't a Fremover component package.",
    "已取消导入。": "Import cancelled.",
    "找不到文件：{path}": "File not found: {path}",
    "解开合集 {name}": "Unpacking {name} from the bundle",
    "{name} 不是组件包，已跳过。": "{name} isn't a component package. Skipped.",
    "合集里没有可导入的组件包。": "The bundle has no package that can be imported.",
    "校验并解压 {name}": "Checking and unpacking {name}",
    "组件包不完整，缺少 {path}。": "The package is incomplete: {path} is missing.",
    "{path} 校验失败，组件包可能下载不完整，请重新下载。": "{path} failed its checksum. The download may be incomplete. Download the package again.",
    "从 GitHub 下载 {name} 代码": "Downloading {name} code from GitHub",
    "{name} 的代码没能从 GitHub 下载（{error}）。联网后再导入一次即可。": "Couldn't download the {name} code from GitHub ({error}). Import the package again when you're online.",
    "安装 {name}": "Installing {name}",
    "无法替换组件文件夹（{error}）。请先停止正在进行的去水印任务再导入。": "Couldn't replace the component folders ({error}). Stop any running jobs and import again.",
    "已经在导入组件包，请等它完成。": "A package is already being imported. Wait for it to finish.",
    "导入失败：{error}": "Import failed: {error}",
    "只有 Windows 版支持选择文件对话框。": "The file dialog is only available on Windows.",
    "选择 Fremover 组件包": "Choose a Fremover component package",
    "组件包": "Component package",
    "有去水印任务正在进行，等它完成后再导入组件包。": "A removal job is running. Import the package once it's done.",
}
