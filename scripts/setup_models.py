"""Download third-party code and model weights used by the AI engines.

Everything lands inside the project folder:

    third_party/ProPainter        code, pinned commit (NTU S-Lab License 1.0, non-commercial)
    third_party/MiniMax-Remover   code, pinned commit
    models/propainter             ProPainter / RAFT / flow-completion weights
    models/minimax-remover        MiniMax-Remover weights (CC BY-NC 4.0, non-commercial)
    models/sam2.1-hiera-large     SAM 2.1 weights (Apache-2.0)
    models/lama                   Big-LaMa TorchScript weights for images / PDF pages (Apache-2.0)
    models/florence-2-large       Florence-2 for finding watermarks on stills (MIT)

Usage:
    python scripts/setup_models.py                 # everything
    python scripts/setup_models.py propainter sam2 # only some parts
"""

from __future__ import annotations

import argparse
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY = ROOT / "third_party"
MODELS = ROOT / "models"

PROPAINTER_COMMIT = "e870e79321c31b733e2031af5aa2fb1fe3ac7eec"
MINIMAX_COMMIT = "28e12b450d8a72a7547b86940a4985e6ad90d75b"
PROPAINTER_WEIGHTS = ("ProPainter.pth", "recurrent_flow_completion.pth", "raft-things.pth")
PROPAINTER_WEIGHTS_URL = "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/"
LAMA_URL = "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt"
LAMA_MD5 = "e3aa4aaa15225a33ec84f9f4bc47e500"
FLORENCE_REVISION = "4271c66b88cdbc05735372ec13b2360108de5317"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  下载 {url}")
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as fh:
        shutil.copyfileobj(resp, fh, length=1 << 20)
    tmp.replace(dest)


def _fetch_repo(repo: str, commit: str, dest: Path, keep: tuple[str, ...]) -> None:
    marker = dest / ".commit"
    if marker.exists() and marker.read_text().strip() == commit:
        print(f"  {repo} 已是 {commit[:7]}，跳过")
        return
    url = f"https://github.com/{repo}/archive/{commit}.zip"
    print(f"  下载 {url}")
    with urllib.request.urlopen(url) as resp:
        archive = zipfile.ZipFile(io.BytesIO(resp.read()))
    if dest.exists():
        shutil.rmtree(dest)
    prefix = archive.namelist()[0].split("/")[0] + "/"
    for name in archive.namelist():
        rel = name[len(prefix):]
        if not rel or name.endswith("/"):
            continue
        if not any(rel == k or rel.startswith(k.rstrip("/") + "/") for k in keep):
            continue
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.read(name))
    marker.write_text(commit)


def setup_propainter() -> None:
    print("[ProPainter]")
    _fetch_repo(
        "sczhou/ProPainter",
        PROPAINTER_COMMIT,
        THIRD_PARTY / "ProPainter",
        keep=("LICENSE", "model/", "RAFT/", "core/utils.py", "utils/"),
    )
    for name in PROPAINTER_WEIGHTS:
        dest = MODELS / "propainter" / name
        if dest.exists():
            print(f"  {name} 已存在，跳过")
            continue
        _download(PROPAINTER_WEIGHTS_URL + name, dest)


def setup_minimax() -> None:
    from huggingface_hub import snapshot_download

    print("[MiniMax-Remover]")
    _fetch_repo(
        "zibojia/MiniMax-Remover",
        MINIMAX_COMMIT,
        THIRD_PARTY / "MiniMax-Remover",
        keep=("README.md", "transformer_minimax_remover.py", "pipeline_minimax_remover.py"),
    )
    snapshot_download(
        "zibojia/minimax-remover",
        allow_patterns=["vae/*", "transformer/*", "scheduler/*"],
        local_dir=MODELS / "minimax-remover",
    )


def setup_sam2() -> None:
    from huggingface_hub import snapshot_download

    print("[SAM 2.1]")
    snapshot_download(
        "facebook/sam2.1-hiera-large",
        allow_patterns=["*.json", "model.safetensors"],
        local_dir=MODELS / "sam2.1-hiera-large",
    )


def setup_lama() -> None:
    import hashlib

    print("[LaMa]")
    dest = MODELS / "lama" / "big-lama.pt"
    if dest.exists():
        print("  big-lama.pt 已存在，跳过")
        return
    _download(LAMA_URL, dest)
    digest = hashlib.md5(dest.read_bytes()).hexdigest()
    if digest != LAMA_MD5:
        dest.unlink()
        raise SystemExit(f"  big-lama.pt 校验失败（{digest}），已删除，请重试。")


def setup_florence() -> None:
    from huggingface_hub import snapshot_download

    print("[Florence-2]")
    snapshot_download(
        "florence-community/Florence-2-large",
        revision=FLORENCE_REVISION,
        allow_patterns=["*.json", "*.txt", "model.safetensors"],
        local_dir=MODELS / "florence-2-large",
    )


PARTS = {"propainter": setup_propainter, "minimax": setup_minimax, "sam2": setup_sam2, "lama": setup_lama,
         "florence": setup_florence}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parts", nargs="*", metavar="PART", help=f"要下载的部分：{', '.join(PARTS)}；默认全部")
    args = parser.parse_args(argv)
    unknown = [p for p in args.parts if p not in PARTS]
    if unknown:
        parser.error(f"未知部分：{', '.join(unknown)}")
    for name in args.parts or PARTS:
        PARTS[name]()
    print("完成。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
