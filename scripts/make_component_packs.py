"""Build the component packages that users import into Fremover (or install by hand).

Each package is one stored (uncompressed) ZIP laid out like the app's install root
(third_party/..., models/...), with manifest.json (every file's size and SHA-256, the
license, where it came from), the original LICENSE and a 说明.txt. Weights hardly
compress, so storing keeps import close to a plain copy.

Only non-commercial components are packaged here:
    ProPainter       code + weights   (NTU S-Lab License 1.0, non-commercial redistribution allowed)
    MiniMax-Remover  weights only     (CC BY-NC 4.0); its code has no license, so the manifest
                                      only says where the app fetches it (pinned commit)

Names (the ones published): 组件包-P.zip (ProPainter) and 组件包-M.zip (MiniMax) in the folder
组件包 next to the project; with --bundle also 组件包.zip, that folder zipped as one download.
The package version is in manifest.json, not in the file name, and the app identifies a
package by its manifest, so renaming a file does not break importing it.

Usage (after scripts/setup_models.py has downloaded them):
    python scripts/make_component_packs.py                     # -> ../组件包/组件包-M.zip, 组件包-P.zip
    python scripts/make_component_packs.py --bundle            # ... and ../组件包.zip
    python scripts/make_component_packs.py --out D:/packs propainter
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT.parent / "组件包"
FILE_NAMES = {"ProPainter": "组件包-P.zip", "MiniMax": "组件包-M.zip"}
MIN_APP_VERSION = "1.3.0"
NON_COMMERCIAL = "仅限非商业用途。不得用于商业目的，不得随收费产品提供，不得用于接单、公司业务等商业场景。"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def _collect(*dirs: str) -> list[Path]:
    files = []
    for d in dirs:
        base = ROOT / d
        if not base.exists():
            raise SystemExit(f"缺少 {d}，请先运行 scripts/setup_models.py")
        for p in sorted(base.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and ".cache" not in p.parts and p.name != ".commit":
                files.append(p)
    return files


def _commit(code_dir: str) -> str:
    marker = ROOT / code_dir / ".commit"
    if not marker.exists():
        raise SystemExit(f"缺少 {code_dir}/.commit，请先运行 scripts/setup_models.py")
    return marker.read_text().strip()


def _build(out: Path, name: str, version: str, files: list[Path], extra: dict, texts: dict) -> Path:
    target = out / FILE_NAMES[name]
    entries = [{"path": p.relative_to(ROOT).as_posix(), "size": p.stat().st_size, "sha256": _sha256(p)} for p in files]
    manifest = {"format": 1, "package": name.lower(), "name": name, "version": version,
                "created": date.today().isoformat(), "min_app_version": MIN_APP_VERSION, **extra, "files": entries}
    tmp = target.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        z.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        for arcname, text in texts.items():
            z.writestr(arcname, text)
        for p in files:
            z.write(p, p.relative_to(ROOT).as_posix())
    tmp.replace(target)
    _verify(target)
    print(f"{target}  {target.stat().st_size / 1e6:.1f} MB，{len(entries)} 个文件已校验")
    return target


def _verify(path: Path) -> None:
    """Read every file back and compare it with the manifest."""
    with zipfile.ZipFile(path) as z:
        manifest = json.loads(z.read("manifest.json"))
        for entry in manifest["files"]:
            digest = hashlib.sha256()
            with z.open(entry["path"]) as fh:
                for block in iter(lambda: fh.read(1 << 24), b""):
                    digest.update(block)
            if digest.hexdigest() != entry["sha256"]:
                raise SystemExit(f"校验失败：{path.name} 里的 {entry['path']}")


def pack_propainter(out: Path, version: str) -> Path:
    commit = _commit("third_party/ProPainter")
    note = f"""Fremover 组件包：ProPainter（代码 + 权重）

用途：Fremover 的「标准」视频去水印引擎（光流传播）。
导入：在 Fremover 里点「导入模型包」选中本压缩包，无需解压。
      手动安装：把压缩包里的 third_party、models 两个文件夹合并到 Fremover 目录下。

来源（原样提取，未作任何修改）：
  代码  https://github.com/sczhou/ProPainter  commit {commit}
  权重  https://github.com/sczhou/ProPainter/releases/tag/v0.1.0
作者：Shangchen Zhou, Chongyi Li, Kelvin C.K. Chan, Chen Change Loy（S-Lab, Nanyang Technological University）
许可：NTU S-Lab License 1.0，全文见 third_party/ProPainter/LICENSE。
      {NON_COMMERCIAL}
      商业使用须联系作者取得授权（联系方式见 LICENSE 末尾）。

本组件包与原作者无关，由 Fremover 用户为方便安装而整理。文件校验值见 manifest.json。
"""
    return _build(out, "ProPainter", version, _collect("third_party/ProPainter", "models/propainter"), {
        "license": {"id": "S-Lab-1.0", "commercial": False, "file": "third_party/ProPainter/LICENSE"},
        "sources": [{"kind": "code", "url": "https://github.com/sczhou/ProPainter", "commit": commit},
                    {"kind": "weights", "url": "https://github.com/sczhou/ProPainter/releases/tag/v0.1.0"}],
    }, {"说明.txt": note})


def pack_minimax(out: Path, version: str) -> Path:
    commit = _commit("third_party/MiniMax-Remover")
    code = ["README.md", "transformer_minimax_remover.py", "pipeline_minimax_remover.py"]
    note = f"""Fremover 组件包：MiniMax-Remover（仅权重）

用途：Fremover 的「高质量」视频去水印引擎（视频扩散模型），需要约 10 GB 显存的 NVIDIA 显卡。
导入：在 Fremover 里点「导入模型包」选中本压缩包，无需解压。
      导入时软件会另外从原作者的 GitHub 下载两个代码文件（约 30 KB，见下）。
      手动安装：把压缩包里的 models 文件夹合并到 Fremover 目录下，再按下方地址取得代码放到
      third_party/MiniMax-Remover/。

权重来源（原样，未作任何修改）：https://huggingface.co/zibojia/minimax-remover
作者：zibojia（MiniMax-Remover: Taming Bad Noise Helps Video Object Removal）
许可：Creative Commons 署名-非商业性使用 4.0 国际（CC BY-NC 4.0）
      https://creativecommons.org/licenses/by-nc/4.0/
      {NON_COMMERCIAL}

代码不在本包内：原作者的代码仓库没有附带开源许可证，不能转发。
      代码地址 https://github.com/zibojia/MiniMax-Remover  commit {commit}
      需要的文件：{", ".join(code[1:])}
      使用前请自行确认作者的授权。

本组件包与原作者无关，由 Fremover 用户为方便安装而整理。文件校验值见 manifest.json。
"""
    license_text = """MiniMax-Remover model weights
Source: https://huggingface.co/zibojia/minimax-remover
License: Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)
https://creativecommons.org/licenses/by-nc/4.0/legalcode
The weights are redistributed unmodified. Non-commercial use only.
"""
    return _build(out, "MiniMax", version, _collect("models/minimax-remover"), {
        "license": {"id": "CC-BY-NC-4.0", "commercial": False, "file": "LICENSE-MiniMax-weights.txt"},
        "sources": [{"kind": "weights", "url": "https://huggingface.co/zibojia/minimax-remover"}],
        "fetch": [{"kind": "code", "repo": "zibojia/MiniMax-Remover", "commit": commit, "files": code,
                   "install_to": "third_party/MiniMax-Remover", "note": "no license in the repository; not redistributed"}],
    }, {"说明.txt": note, "LICENSE-MiniMax-weights.txt": license_text})


PACKS = {"propainter": pack_propainter, "minimax": pack_minimax}


def bundle(out: Path) -> Path:
    """The whole output folder as one ZIP next to it (<folder>.zip, entries under <folder>/),
    for a single download."""
    target = out.with_name(out.name + ".zip")
    packs = sorted(out.glob("*.zip"))
    tmp = target.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as z:
        z.writestr(out.name + "/", "")
        for p in packs:
            z.write(p, f"{out.name}/{p.name}")
    tmp.replace(target)
    with zipfile.ZipFile(target) as z:
        if z.testzip() is not None:
            raise SystemExit(f"合集包损坏：{target}")
    print(f"{target}  {target.stat().st_size / 1e6:.1f} MB，含 {', '.join(p.name for p in packs)}")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="打包可导入 Fremover 的组件包（不压缩的 ZIP + manifest.json）。")
    parser.add_argument("packs", nargs="*", choices=sorted(PACKS), help="要打的包，默认全部")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"输出文件夹，默认 {DEFAULT_OUT}")
    parser.add_argument("--version", default="1", help="包的版本号，写进 manifest，默认 1")
    parser.add_argument("--bundle", action="store_true", help="另外把整个输出文件夹打成一个合集包（<文件夹名>.zip）")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.packs or sorted(PACKS):
        PACKS[name](args.out, args.version)
    if args.bundle:
        bundle(args.out)


if __name__ == "__main__":
    main()
