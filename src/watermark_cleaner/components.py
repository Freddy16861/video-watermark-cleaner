"""Import component packages (组件包-P.zip / 组件包-M.zip, or the bundle 组件包.zip).

A package is a stored ZIP built by scripts/make_component_packs.py: manifest.json lists every
file (path, size, SHA-256) laid out like the install root (third_party/..., models/...). A
package is recognised by its manifest, never by its file name. The bundle is a ZIP whose
entries are package ZIPs.

Importing extracts into a staging folder under the install root, checks every file against
the manifest, fetches code the package may not carry (MiniMax: two files from GitHub at a
pinned commit), and only then swaps each install folder into place. A failure at any step
leaves the installed components as they were.

    python -m watermark_cleaner.components 组件包.zip
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import sys
import threading
import time
import urllib.request
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Callable, Dict, List, Optional

from . import __version__, paths
from .i18n import tr

LOGGER = logging.getLogger(__name__)

# What each package may install, and the folders it replaces as a whole.
KNOWN = {
    "propainter": {"name": "ProPainter", "dirs": ("third_party/ProPainter", "models/propainter")},
    "minimax": {"name": "MiniMax-Remover", "dirs": ("third_party/MiniMax-Remover", "models/minimax-remover")},
}
RECORD = "models/.packages.json"
RAW_URL = "https://raw.githubusercontent.com/{repo}/{commit}/{file}"
BLOCK = 1 << 22

Progress = Callable[[str, float], None]


class PackageError(Exception):
    """A package that can't be imported; the message is shown to the user."""


@dataclass
class ImportResult:
    installed: List[Dict[str, str]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def _version_tuple(text: str) -> tuple:
    out = []
    for part in str(text).split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


def _root() -> Path:
    return paths.PROJECT_ROOT


def installed() -> List[Dict[str, object]]:
    """Each known package: whether its files are in place and which version was imported."""
    from .engines import ENGINES

    record = _read_record()
    engines = {"propainter": "propainter", "minimax": "minimax"}
    out = []
    for key, spec in KNOWN.items():
        reason = ENGINES[engines[key]].availability()
        files_missing = any(not (_root() / d).exists() for d in spec["dirs"])
        out.append({"package": key, "name": spec["name"], "installed": not files_missing,
                    "version": (record.get(key) or {}).get("version"),
                    "unavailable": reason})
    return out


def _read_record() -> Dict[str, dict]:
    try:
        return json.loads((_root() / RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write_record(key: str, manifest: dict) -> None:
    record = _read_record()
    record[key] = {"version": manifest.get("version"), "created": manifest.get("created"),
                   "imported": time.strftime("%Y-%m-%d %H:%M:%S")}
    target = _root() / RECORD
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


# -- reading packages --------------------------------------------------------------------

def _manifest(z: zipfile.ZipFile) -> Optional[dict]:
    try:
        return json.loads(z.read("manifest.json"))
    except KeyError:
        return None
    except ValueError as exc:
        raise PackageError(tr("组件包的 manifest.json 已损坏：{error}", error=exc)) from exc


def _check_manifest(manifest: dict) -> str:
    key = str(manifest.get("package", "")).lower()
    if manifest.get("format") != 1 or key not in KNOWN:
        raise PackageError(tr("不认识这个组件包（{name}），请确认下载的是 Fremover 组件包。",
                              name=manifest.get("name") or key or "?"))
    need = manifest.get("min_app_version")
    if need and _version_tuple(need) > _version_tuple(__version__):
        raise PackageError(tr("这个组件包需要 Fremover {need} 或更新版本（当前 {have}）。", need=need, have=__version__))
    if paths.edition() == "commercial" and not (manifest.get("license") or {}).get("commercial", False):
        raise PackageError(tr("{name} 的许可证只允许非商业使用，商业版不能导入。", name=KNOWN[key]["name"]))
    allowed = KNOWN[key]["dirs"]
    for entry in manifest.get("files", []):
        rel = PurePosixPath(entry["path"])
        if rel.is_absolute() or ".." in rel.parts or not any(
                str(rel).startswith(d + "/") for d in allowed):
            raise PackageError(tr("组件包里有不允许的路径：{path}", path=entry["path"]))
    for item in manifest.get("fetch", []):
        if item.get("install_to") not in allowed:
            raise PackageError(tr("组件包里有不允许的路径：{path}", path=item.get("install_to")))
    return key


# -- importing ---------------------------------------------------------------------------

class _Meter:
    """Overall progress across all bytes to read."""

    def __init__(self, total: int, progress: Optional[Progress], cancelled: Callable[[], bool]):
        self.total, self.done, self.progress, self.cancelled = max(total, 1), 0, progress, cancelled
        self.stage = ""
        self._last = 0.0

    def set_stage(self, stage: str) -> None:
        self.stage = stage
        self._report(force=True)

    def add(self, n: int) -> None:
        self.done += n
        if self.cancelled():
            raise PackageError(tr("已取消导入。"))
        self._report()

    def _report(self, force: bool = False) -> None:
        now = time.monotonic()
        if self.progress and (force or now - self._last > 0.25):
            self._last = now
            self.progress(self.stage, min(1.0, self.done / self.total))


def import_packages(path: Path, progress: Optional[Progress] = None,
                    cancelled: Callable[[], bool] = lambda: False) -> ImportResult:
    """Install the package (or every package in the bundle) at `path`."""
    path = Path(path)
    if not path.is_file():
        raise PackageError(tr("找不到文件：{path}", path=path))
    if not zipfile.is_zipfile(path):
        raise PackageError(tr("这不是 ZIP 文件：{name}", name=path.name))
    staging = _root() / ".import-tmp" / uuid.uuid4().hex[:12]
    staging.mkdir(parents=True, exist_ok=True)
    result = ImportResult()
    try:
        with zipfile.ZipFile(path) as z:
            manifest = _manifest(z)
            if manifest is not None:
                total = sum(e["size"] for e in manifest.get("files", []))
                meter = _Meter(total, progress, cancelled)
                _import_one(z, manifest, staging, meter, result)
                return result
            inner = [i for i in z.infolist() if i.filename.lower().endswith(".zip") and not i.is_dir()]
            if not inner:
                raise PackageError(tr("{name} 里没有 manifest.json，也没有组件包，不是 Fremover 组件包。", name=path.name))
            # a bundle: each package is read once to unpack it and once to install it
            meter = _Meter(2 * sum(i.file_size for i in inner), progress, cancelled)
            for info in inner:
                meter.set_stage(tr("解开合集 {name}", name=PurePosixPath(info.filename).name))
                packed = staging / f"pack-{uuid.uuid4().hex[:8]}.zip"
                with z.open(info) as src, open(packed, "wb") as dst:
                    while block := src.read(BLOCK):
                        dst.write(block)
                        meter.add(len(block))
                try:
                    with zipfile.ZipFile(packed) as pz:
                        inner_manifest = _manifest(pz)
                        if inner_manifest is None:
                            result.warnings.append(tr("{name} 不是组件包，已跳过。", name=info.filename))
                            meter.add(info.file_size)
                            continue
                        _import_one(pz, inner_manifest, staging, meter, result)
                finally:
                    packed.unlink(missing_ok=True)
            if not result.installed:
                raise PackageError(tr("合集里没有可导入的组件包。"))
            return result
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        try:
            staging.parent.rmdir()   # only when no other import is staging
        except OSError:
            pass


def _import_one(z: zipfile.ZipFile, manifest: dict, staging: Path, meter: _Meter, result: ImportResult) -> None:
    key = _check_manifest(manifest)
    spec = KNOWN[key]
    stage_root = staging / key
    meter.set_stage(tr("校验并解压 {name}", name=spec["name"]))
    names = set(z.namelist())
    for entry in manifest.get("files", []):
        if entry["path"] not in names:
            raise PackageError(tr("组件包不完整，缺少 {path}。", path=entry["path"]))
        target = stage_root / entry["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        digest, size = hashlib.sha256(), 0
        with z.open(entry["path"]) as src, open(target, "wb") as dst:
            while block := src.read(BLOCK):
                digest.update(block)
                dst.write(block)
                size += len(block)
                meter.add(len(block))
        if size != entry["size"] or digest.hexdigest() != entry["sha256"]:
            raise PackageError(tr("{path} 校验失败，组件包可能下载不完整，请重新下载。", path=entry["path"]))

    for source in manifest.get("sources", []):
        if source.get("kind") == "code" and source.get("commit"):
            code_dir = next(d for d in spec["dirs"] if d.startswith("third_party/"))
            (stage_root / code_dir).mkdir(parents=True, exist_ok=True)
            (stage_root / code_dir / ".commit").write_text(source["commit"])

    replace = [d for d in spec["dirs"] if (stage_root / d).exists()]
    for item in manifest.get("fetch", []):
        meter.set_stage(tr("从 GitHub 下载 {name} 代码", name=spec["name"]))
        target_dir = stage_root / item["install_to"]
        try:
            _fetch_code(item, target_dir)
            replace.append(item["install_to"])
        except Exception as exc:  # weights are still worth installing; the engine reports the missing code
            LOGGER.warning("下载 %s 代码失败：%s", item.get("repo"), exc)
            shutil.rmtree(target_dir, ignore_errors=True)
            result.warnings.append(tr("{name} 的代码没能从 GitHub 下载（{error}）。联网后再导入一次即可。",
                                      name=spec["name"], error=exc))

    meter.set_stage(tr("安装 {name}", name=spec["name"]))
    _swap_in(stage_root, sorted(set(replace)))
    _write_record(key, manifest)
    result.installed.append({"package": key, "name": spec["name"], "version": str(manifest.get("version"))})


def _fetch_code(item: dict, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for name in item.get("files", []):
        rel = PurePosixPath(name)
        if rel.is_absolute() or ".." in rel.parts:
            raise PackageError(tr("组件包里有不允许的路径：{path}", path=name))
        url = RAW_URL.format(repo=item["repo"], commit=item["commit"], file=name)
        request = urllib.request.Request(url, headers={"User-Agent": f"Fremover/{__version__}"})
        with urllib.request.urlopen(request, timeout=30) as resp:
            data = resp.read()
        dest = target_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    (target_dir / ".commit").write_text(item["commit"])


def _swap_in(stage_root: Path, dirs: List[str]) -> None:
    """Replace each install folder with its staged copy. Old folders are moved aside first and
    put back if anything fails, so a half-installed package is never left behind."""
    root = _root()
    moved: List[list] = []   # [live, backup or None, staged copy moved in]
    try:
        for rel in dirs:
            live = root / rel
            record = [live, None, False]
            moved.append(record)
            if live.exists():
                record[1] = live.with_name(live.name + f".old-{uuid.uuid4().hex[:6]}")
                live.rename(record[1])
            live.parent.mkdir(parents=True, exist_ok=True)
            (stage_root / rel).rename(live)
            record[2] = True
    except OSError as exc:
        for live, backup, swapped in reversed(moved):
            if swapped:
                shutil.rmtree(live, ignore_errors=True)
            if backup is not None and backup.exists():
                backup.rename(live)
        raise PackageError(tr("无法替换组件文件夹（{error}）。请先停止正在进行的去水印任务再导入。", error=exc)) from exc
    for _live, backup, _swapped in moved:
        if backup is not None:
            shutil.rmtree(backup, ignore_errors=True)


# -- background task for the web UI -------------------------------------------------------

class ImportTask:
    """One import at a time, run in a thread; the page polls `snapshot()`."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: Dict[str, object] = {"state": "idle"}
        self._cancel = threading.Event()

    def snapshot(self) -> Dict[str, object]:
        with self._lock:
            return dict(self._state)

    def running(self) -> bool:
        return self.snapshot().get("state") == "running"

    def cancel(self) -> None:
        self._cancel.set()

    def start(self, path: Path, run_in_context: Callable[[Callable[[], None]], None]) -> Dict[str, object]:
        with self._lock:
            if self._state.get("state") == "running":
                raise PackageError(tr("已经在导入组件包，请等它完成。"))
            self._cancel.clear()
            self._state = {"state": "running", "file": Path(path).name, "stage": tr("准备中"), "progress": 0.0}

        def update(stage: str, value: float) -> None:
            with self._lock:
                self._state.update(stage=stage, progress=round(value, 4))

        def work() -> None:
            try:
                result = import_packages(path, update, self._cancel.is_set)
                with self._lock:
                    self._state.update(state="done", progress=1.0, installed=result.installed,
                                       warnings=result.warnings)
            except PackageError as exc:
                with self._lock:
                    self._state.update(state="error", error=str(exc))
            except Exception as exc:  # noqa: BLE001 - shown to the user
                LOGGER.exception("导入组件包失败")
                with self._lock:
                    self._state.update(state="error", error=tr("导入失败：{error}", error=exc))

        threading.Thread(target=lambda: run_in_context(work), name="component-import", daemon=True).start()
        return self.snapshot()


def pick_file() -> Optional[str]:
    """Windows' own open-file dialog (the browser can't hand the server a local path)."""
    if sys.platform != "win32":
        raise PackageError(tr("只有 Windows 版支持选择文件对话框。"))
    import base64
    import subprocess

    # Text goes in as -EncodedCommand (UTF-16) and the path comes back as base64 UTF-8, so
    # Chinese titles and file names survive whatever code page the console uses.
    script = (
        "Add-Type -AssemblyName System.Windows.Forms;"
        "$owner = New-Object System.Windows.Forms.Form -Property @{TopMost=$true; ShowInTaskbar=$false};"
        "$d = New-Object System.Windows.Forms.OpenFileDialog;"
        f"$d.Title = '{tr('选择 Fremover 组件包')}';"
        f"$d.Filter = '{tr('组件包')} (*.zip)|*.zip';"
        "if ($d.ShowDialog($owner) -eq 'OK') { [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($d.FileName)) }"
    )
    encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    done = subprocess.run(["powershell.exe", "-NoLogo", "-NoProfile", "-STA", "-EncodedCommand", encoded],
                          capture_output=True, timeout=3600,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    chosen = done.stdout.decode("ascii", "ignore").strip()
    return base64.b64decode(chosen).decode("utf-8") if chosen else None


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="导入 Fremover 组件包（组件包-P.zip、组件包-M.zip 或合集 组件包.zip）。")
    parser.add_argument("package", type=Path, nargs="+", help="组件包文件")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from .i18n import set_language

    set_language("zh")   # command-line output stays Chinese, like the rest of the CLI
    code = 0
    for package in args.package:
        last = [""]

        def show(stage: str, value: float) -> None:
            if stage != last[0]:
                last[0] = stage
                print(f"\n{stage}", flush=True)
            print(f"\r  {value * 100:5.1f}%", end="", flush=True)

        try:
            result = import_packages(package, show)
        except PackageError as exc:
            print(f"\n{package.name}：{exc}")
            code = 1
            continue
        print()
        for item in result.installed:
            print(f"已安装 {item['name']}（版本 {item['version']}）")
        for warning in result.warnings:
            print(f"注意：{warning}")
    return code


if __name__ == "__main__":
    sys.exit(main())
