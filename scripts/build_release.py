"""Build the Windows release of Fremover: a portable folder that runs without installing Python.

    Fremover-<version>-个人版/
      启动 Fremover.bat / 停止 Fremover.bat   start the local service hidden and open the page; stop it
      导入组件包.bat                            drop 组件包*.zip on it (same as Preferences → Import)
      使用说明.txt, 第三方许可.txt
      runtime/        Python (same version as the build venv) with exactly the packages requirements.txt needs
      app/            the watermark_cleaner package (+ _edition.py written here)
      models/         SAM 2.1, LaMa, Florence-2 (redistributable: Apache-2.0 / MIT)
      tools/          ffmpeg.exe (from PATH; merges audio / subtitles back) and its license
      third_party/    empty; ProPainter and MiniMax come as component packages (non-commercial)
      output/         finished files
      .project-launcher/

ProPainter and MiniMax-Remover are never bundled: their licenses allow non-commercial use
only. Users import 组件包-P.zip / 组件包-M.zip (scripts/make_component_packs.py); the
commercial edition refuses them.

The runtime is copied from the Python this script runs with (run it with the project's
.venv): the base interpreter and standard library, plus only the distributions that
requirements.txt pulls in (by their RECORD), so dev tools and leftovers in the venv are
not shipped. Nothing is downloaded.

Usage:
    .venv\\Scripts\\python scripts/build_release.py                      # personal edition -> ../发布/
    .venv\\Scripts\\python scripts/build_release.py --edition commercial
    .venv\\Scripts\\python scripts/build_release.py --zip                # also <folder>.zip
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT.parent / "发布"
EDITION_NAMES = {"personal": "个人版", "commercial": "商业版"}
BUNDLED_MODELS = ("sam2.1-hiera-large", "lama", "florence-2-large")
PORT = 8615

# Standard library parts an end user never needs.
STDLIB_SKIP = {"site-packages", "test", "idlelib", "turtledemo", "ensurepip", "venv", "lib2to3", "pydoc_data", "__pycache__"}
JUNK = {"__pycache__", ".pytest_cache", ".cache"}


def _version() -> str:
    text = (ROOT / "src" / "watermark_cleaner" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'__version__\s*=\s*"([^"]+)"', text)
    if not match:
        raise SystemExit("找不到 __version__")
    return match.group(1)


# -- runtime ------------------------------------------------------------------------------

def _requirements() -> list[Requirement]:
    out = []
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.append(Requirement(line))
    return out


def _closure(roots: list[Requirement]) -> dict[str, metadata.Distribution]:
    """Every installed distribution the requirements need, following extras."""
    found: dict[str, metadata.Distribution] = {}
    extras_done: set[tuple[str, str]] = set()
    queue = [(r, "") for r in roots]
    while queue:
        req, from_extra = queue.pop()
        env = {"extra": from_extra}
        if req.marker and not req.marker.evaluate(env):
            continue
        name = canonicalize_name(req.name)
        try:
            dist = found.get(name) or metadata.distribution(req.name)
        except metadata.PackageNotFoundError:
            raise SystemExit(f"环境里没有安装 {req.name}，请先 pip install -r requirements.txt") from None
        if dist.version not in req.specifier and req.specifier:
            print(f"  注意：{req.name} 装的是 {dist.version}，requirements 要求 {req.specifier}")
        first = name not in found
        found[name] = dist
        wanted = [""] if first else []
        wanted += [e for e in req.extras if (name, e) not in extras_done]
        for extra in wanted:
            extras_done.add((name, extra))
            for dep in dist.requires or []:
                dep_req = Requirement(dep)
                if dep_req.marker is None and extra:
                    continue   # already followed for the base distribution
                if dep_req.marker is not None and not dep_req.marker.evaluate({"extra": extra}):
                    continue
                queue.append((Requirement(str(dep_req).split(";")[0]), ""))
    return found


def _copy_python(dest: Path) -> None:
    base = Path(sys.base_prefix)
    dest.mkdir(parents=True)
    for item in base.iterdir():
        if item.is_file() and (item.suffix.lower() in (".exe", ".dll") or item.name == "LICENSE.txt"):
            shutil.copy2(item, dest / item.name)
    shutil.copytree(base / "DLLs", dest / "DLLs", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(base / "Lib", dest / "Lib",
                    ignore=lambda d, names: [n for n in names if Path(d) == base / "Lib" and n in STDLIB_SKIP
                                             or n == "__pycache__"])


def _copy_packages(dists: dict[str, metadata.Distribution], site: Path) -> int:
    site.mkdir(parents=True, exist_ok=True)
    total = 0
    for name, dist in sorted(dists.items()):
        files = dist.files
        if not files:
            raise SystemExit(f"{name} 没有 RECORD，无法确定它的文件")
        for rel in files:
            src = Path(dist.locate_file(rel))
            parts = Path(rel).parts
            if parts and parts[0] == "..":
                continue   # scripts outside site-packages (Scripts/*.exe)
            if "__pycache__" in parts or not src.is_file():
                continue
            target = site / Path(rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)
            total += src.stat().st_size
    return total


# -- app, models, launcher --------------------------------------------------------------------

def _copy_app(dest: Path, edition: str) -> None:
    pkg = ROOT / "src" / "watermark_cleaner"
    shutil.copytree(pkg, dest / "watermark_cleaner", ignore=shutil.ignore_patterns(*JUNK, "_edition.py"))
    (dest / "watermark_cleaner" / "_edition.py").write_text(
        f'# Written by scripts/build_release.py\nEDITION = "{edition}"\n', encoding="utf-8")


def _copy_models(dest: Path) -> None:
    for name in BUNDLED_MODELS:
        src = ROOT / "models" / name
        if not src.is_dir():
            raise SystemExit(f"缺少 models/{name}，请先运行 scripts/setup_models.py")
        shutil.copytree(src, dest / name, ignore=shutil.ignore_patterns(*JUNK))


BAT = """@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0.project-launcher\\server.ps1" -Action {action}
if errorlevel 1 (
  echo.
  echo {fail}
  if /i not "%PROJECT_LAUNCHER_NONINTERACTIVE%"=="1" pause
  exit /b 1
)
exit /b 0
"""

IMPORT_BAT = """@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
if "%~1"=="" (
  echo 把 组件包-P.zip、组件包-M.zip 或 组件包.zip 拖到这个文件上即可导入。
  echo 也可以在网页的「偏好设置」里点「导入模型包」。
  pause
  exit /b 0
)
set PYTHONUTF8=1
set "PYTHONPATH=%~dp0app"
"%~dp0runtime\\python.exe" -s -m watermark_cleaner.components %*
echo.
pause
"""


def _write_launcher(dest: Path) -> None:
    launcher = dest / ".project-launcher"
    launcher.mkdir()
    shutil.copy2(ROOT / ".project-launcher" / "server.ps1", launcher / "server.ps1")
    config = {
        "name": "fremover",
        "frontendUrl": f"http://127.0.0.1:{PORT}/",
        "requiredFiles": ["runtime/python.exe", "app/watermark_cleaner/web/app.py"],
        "services": [{
            "id": "web",
            "command": "{root}/runtime/python.exe",
            "arguments": ["-s", "-m", "uvicorn", "watermark_cleaner.web.app:app", "--host", "127.0.0.1",
                          "--port", str(PORT), "--app-dir", "{root}/app"],
            "port": PORT,
            "url": f"http://127.0.0.1:{PORT}/",
            "marker": "Fremover",
            "environment": {"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONNOUSERSITE": "1"},
        }],
    }
    (launcher / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    (dest / "启动 Fremover.bat").write_text(
        BAT.format(action="Start", fail="启动失败，日志在 .local-server 文件夹。"), encoding="utf-8")
    (dest / "停止 Fremover.bat").write_text(
        BAT.format(action="Stop", fail="停止失败，请查看上面的提示。"), encoding="utf-8")
    (dest / "导入组件包.bat").write_text(IMPORT_BAT, encoding="utf-8")


def _copy_ffmpeg(dest: Path) -> str:
    """ffmpeg.exe merges audio, subtitles and metadata back into finished videos."""
    exe = shutil.which("ffmpeg")
    if not exe:
        raise SystemExit("找不到 ffmpeg，请先安装（winget install Gyan.FFmpeg.Essentials）")
    exe = Path(exe).resolve()
    dest.mkdir()
    shutil.copy2(exe, dest / "ffmpeg.exe")
    license_file = exe.parent.parent / "LICENSE"
    if license_file.is_file():
        shutil.copy2(license_file, dest / "ffmpeg-LICENSE.txt")
    version = subprocess.run([str(exe), "-hide_banner", "-version"], capture_output=True, text=True,
                             encoding="utf-8", errors="replace").stdout.splitlines()[0]
    return version


def _write_docs(dest: Path, version: str, edition: str, ffmpeg: str) -> None:
    commercial = edition == "commercial"
    engines = ("视频：OpenCV 快速模式。\n  ProPainter、MiniMax-Remover 的许可证只允许非商业使用，商业版不能导入。"
               if commercial else
               "视频：导入组件包后可用 ProPainter（标准）和 MiniMax-Remover（高质量）；未导入时只有 OpenCV 快速模式。")
    license_part = ("授权：第一次联网时开始试用，在网页右上角输入授权码激活。之后可离线使用。\n"
                    if commercial else "")
    packs = ("" if commercial else """
导入组件包（ProPainter / MiniMax 视频引擎）
  1. 下载 组件包.zip（或单独的 组件包-P.zip、组件包-M.zip），不用解压。
  2. 打开网页 →「偏好设置」→「导入模型包…」，选中下载的文件；
     或者把文件拖到「导入组件包.bat」上。
  3. 导入时会逐个文件校验，通过后才替换；MiniMax 还会从 GitHub 下载两个代码文件（需联网）。
  组件包仅限非商业用途。
""")
    text = f"""Fremover {version} {EDITION_NAMES[edition]}：视频、图片、PDF、Word 去水印（全部在本机处理）

使用
  双击「启动 Fremover.bat」：后台启动本地服务并打开网页 http://127.0.0.1:{PORT}/
  双击「停止 Fremover.bat」：结束服务。重复启动会直接打开已运行的页面。
  成品保存在 output 文件夹。启动失败时，日志在 .local-server 文件夹。
{license_part}
功能
  图片 / PDF 扫描页：LaMa 修补，Florence-2 自动找水印，SAM 2.1 框选。
  PDF / Word：水印对象直接从文件里删除（Word 页面预览需要安装 Microsoft Word）。
  {engines}
{packs}
系统要求
  Windows 10 / 11 64 位。AI 引擎需要 NVIDIA 显卡（驱动支持 CUDA 13）{{vram}}。
  没有显卡时仍可处理 PDF / Word 里的水印对象，视频可用 OpenCV 快速模式。
  不要把文件夹放在带有特殊权限的位置（如 C:\\Program Files），放在 D:\\Fremover 这类目录即可。
"""
    text = text.replace("{vram}", "" if commercial else "，MiniMax 约需 10 GB 显存")
    (dest / "使用说明.txt").write_text(text, encoding="utf-8-sig")
    third = """本软件附带的第三方组件
  Python             PSF License                 runtime/LICENSE.txt
  SAM 2.1            Apache-2.0                  https://github.com/facebookresearch/sam2
  Big-LaMa           Apache-2.0                  https://github.com/advimman/lama
  Florence-2-large   MIT                         https://huggingface.co/microsoft/Florence-2-large
  FFmpeg             GPL-3.0（tools/ffmpeg-LICENSE.txt）  {ffmpeg}
                     作为独立程序调用，未修改；源代码见 https://ffmpeg.org 与 https://www.gyan.dev/ffmpeg/builds/
  PyTorch 等 Python 库的许可证见 runtime/Lib/site-packages/*.dist-info。
""".format(ffmpeg=ffmpeg)
    (dest / "第三方许可.txt").write_text(third, encoding="utf-8-sig")


# -- check & zip ---------------------------------------------------------------------------

def _check(dest: Path, edition: str) -> None:
    code = ("import sys; sys.path.insert(0, r'%s');"
            "import watermark_cleaner.web.app as a, watermark_cleaner.paths as p, torch;"
            "assert p.edition() == %r, p.edition();"
            "assert str(p.PROJECT_ROOT) == r'%s', p.PROJECT_ROOT;"
            "import watermark_cleaner.video_io as v; assert v.ensure_ffmpeg().startswith(str(p.PROJECT_ROOT)), v.ensure_ffmpeg();"
            "print('  Python', sys.version.split()[0], '· torch', torch.__version__, '· edition', p.edition())"
            ) % (dest / "app", edition, dest)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "VIRTUAL_ENV", "WMC_"))}
    env.update(PYTHONNOUSERSITE="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    done = subprocess.run([str(dest / "runtime" / "python.exe"), "-s", "-c", code], cwd=dest, env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    if done.returncode != 0:
        raise SystemExit(f"打包结果自检失败：\n{done.stdout}\n{done.stderr}")
    print(done.stdout.rstrip())


def _zip(dest: Path) -> Path:
    target = dest.with_name(dest.name + ".zip")
    tmp = target.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as z:
        for path in sorted(dest.rglob("*")):
            if path.is_file() and ".local-server" not in path.parts:
                z.write(path, f"{dest.name}/{path.relative_to(dest).as_posix()}")
    tmp.replace(target)
    return target


def _size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def main() -> None:
    parser = argparse.ArgumentParser(description="打包 Fremover 免安装版（Windows）。")
    parser.add_argument("--edition", choices=sorted(EDITION_NAMES), default="personal", help="版本，默认 personal（个人版）")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"输出文件夹，默认 {DEFAULT_OUT}")
    parser.add_argument("--zip", action="store_true", help="另外压缩成 <文件夹名>.zip")
    parser.add_argument("--force", action="store_true", help="覆盖已存在的同名输出")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.platform != "win32":
        raise SystemExit("只能在 Windows 上打包。")
    if sys.prefix == sys.base_prefix:
        print("注意：没有在虚拟环境里运行，将从当前 Python 的全部已安装包里挑选依赖。")

    version = _version()
    dest = args.out / f"Fremover-{version}-{EDITION_NAMES[args.edition]}"
    if dest.exists():
        if not args.force:
            raise SystemExit(f"{dest} 已存在，加 --force 覆盖")
        if (dest / ".local-server" / "state.json").exists():
            print("  提示：如果这个文件夹里的 Fremover 正在运行，请先双击「停止 Fremover.bat」。")
        shutil.rmtree(dest)
    args.out.mkdir(parents=True, exist_ok=True)
    dest.mkdir()

    print(f"[1/6] Python 运行环境（{sys.version.split()[0]}）")
    _copy_python(dest / "runtime")
    dists = _closure(_requirements())
    size = _copy_packages(dists, dest / "runtime" / "Lib" / "site-packages")
    print(f"  {len(dists)} 个依赖包，{size / 1e9:.2f} GB")
    print("[2/6] 程序")
    _copy_app(dest / "app", args.edition)
    print(f"[3/6] 模型与 ffmpeg：{', '.join(BUNDLED_MODELS)}")
    _copy_models(dest / "models")
    ffmpeg = _copy_ffmpeg(dest / "tools")
    print(f"  {ffmpeg}")
    (dest / "third_party").mkdir()
    (dest / "output").mkdir()
    print("[4/6] 启动 / 停止 / 导入入口与说明")
    _write_launcher(dest)
    _write_docs(dest, version, args.edition, ffmpeg)
    print("[5/6] 自检")
    _check(dest, args.edition)
    print(f"完成：{dest}  {_size(dest) / 1e9:.2f} GB")
    if args.zip:
        print("[6/6] 压缩（需要几分钟）")
        target = _zip(dest)
        print(f"  {target}  {target.stat().st_size / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
