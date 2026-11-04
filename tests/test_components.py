"""Importing component packages: verified, all-or-nothing, recognised by manifest."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from watermark_cleaner import components, paths


def _pack(path: Path, package: str, files: dict, **extra) -> Path:
    entries = [{"path": p, "size": len(d), "sha256": hashlib.sha256(d).hexdigest()} for p, d in files.items()]
    manifest = {"format": 1, "package": package, "name": package, "version": "1", "min_app_version": "1.3.0",
                "license": {"commercial": False}, "files": entries, **extra}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        z.writestr("manifest.json", json.dumps(manifest))
        z.writestr("说明.txt", "note")
        for p, d in files.items():
            z.writestr(p, d)
    return path


PROPAINTER = {"third_party/ProPainter/model/propainter.py": b"code",
              "models/propainter/ProPainter.pth": b"weights" * 100}
MINIMAX = {"models/minimax-remover/vae/w.bin": b"vae", "models/minimax-remover/transformer/w.bin": b"tf"}
FETCH = [{"kind": "code", "repo": "zibojia/MiniMax-Remover", "commit": "abc", "files": ["pipeline_minimax_remover.py"],
          "install_to": "third_party/MiniMax-Remover"}]


@pytest.fixture
def root(tmp_path, monkeypatch):
    home = tmp_path / "app"
    home.mkdir()
    monkeypatch.setattr(paths, "PROJECT_ROOT", home)
    monkeypatch.delenv("WMC_EDITION", raising=False)
    return home


def _fake_fetch(item, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for name in item["files"]:
        (target_dir / name).write_text("fetched")
    (target_dir / ".commit").write_text(item["commit"])


def test_installs_package_and_records_it(root, tmp_path):
    pkg = _pack(tmp_path / "renamed.zip", "propainter", PROPAINTER,
                sources=[{"kind": "code", "commit": "e870"}])
    seen = []
    result = components.import_packages(pkg, lambda stage, value: seen.append(value))
    assert [i["package"] for i in result.installed] == ["propainter"]
    assert (root / "models/propainter/ProPainter.pth").read_bytes() == PROPAINTER["models/propainter/ProPainter.pth"]
    assert (root / "third_party/ProPainter/.commit").read_text() == "e870"
    assert json.loads((root / "models/.packages.json").read_text(encoding="utf-8"))["propainter"]["version"] == "1"
    assert not (root / ".import-tmp").exists()
    assert seen and seen[-1] <= 1.0


def test_replaces_old_files_completely(root, tmp_path):
    stale = root / "models/propainter/stale.pth"
    stale.parent.mkdir(parents=True)
    stale.write_text("old")
    components.import_packages(_pack(tmp_path / "p.zip", "propainter", PROPAINTER))
    assert not stale.exists()
    assert not list((root / "models").glob("propainter.old-*"))


def test_bad_checksum_leaves_installed_files_alone(root, tmp_path):
    keep = root / "models/propainter/ProPainter.pth"
    keep.parent.mkdir(parents=True)
    keep.write_text("working")
    pkg = tmp_path / "bad.zip"
    _pack(pkg, "propainter", PROPAINTER)
    with zipfile.ZipFile(pkg) as z:
        manifest = json.loads(z.read("manifest.json"))
    manifest["files"][1]["sha256"] = "0" * 64
    with zipfile.ZipFile(pkg, "w") as z:
        z.writestr("manifest.json", json.dumps(manifest))
        for p, d in PROPAINTER.items():
            z.writestr(p, d)
    with pytest.raises(components.PackageError, match="校验失败|checksum"):
        components.import_packages(pkg)
    assert keep.read_text() == "working"
    assert not (root / "third_party/ProPainter").exists()


@pytest.mark.parametrize("bad", ["../evil.py", "models/lama/big-lama.pt", "/abs/x"])
def test_rejects_paths_outside_the_package(root, tmp_path, bad):
    pkg = _pack(tmp_path / "evil.zip", "propainter", {bad: b"x"})
    with pytest.raises(components.PackageError):
        components.import_packages(pkg)
    assert not (tmp_path / "evil.py").exists()


def test_bundle_installs_every_package(root, tmp_path, monkeypatch):
    monkeypatch.setattr(components, "_fetch_code", _fake_fetch)
    folder = tmp_path / "组件包"
    folder.mkdir()
    _pack(folder / "组件包-P.zip", "propainter", PROPAINTER)
    _pack(folder / "组件包-M.zip", "minimax", MINIMAX, fetch=FETCH)
    bundle = tmp_path / "组件包.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("组件包/", "")
        for p in folder.iterdir():
            z.write(p, f"组件包/{p.name}")
    result = components.import_packages(bundle)
    assert sorted(i["package"] for i in result.installed) == ["minimax", "propainter"]
    assert (root / "third_party/MiniMax-Remover/pipeline_minimax_remover.py").read_text() == "fetched"
    assert (root / "models/minimax-remover/vae/w.bin").read_bytes() == b"vae"


def test_offline_code_fetch_still_installs_weights(root, tmp_path, monkeypatch):
    def offline(item, target_dir):
        raise OSError("no network")
    monkeypatch.setattr(components, "_fetch_code", offline)
    result = components.import_packages(_pack(tmp_path / "m.zip", "minimax", MINIMAX, fetch=FETCH))
    assert result.warnings
    assert (root / "models/minimax-remover/transformer/w.bin").exists()
    assert not (root / "third_party/MiniMax-Remover").exists()


def test_not_a_package(root, tmp_path):
    plain = tmp_path / "x.zip"
    with zipfile.ZipFile(plain, "w") as z:
        z.writestr("readme.txt", "hi")
    with pytest.raises(components.PackageError):
        components.import_packages(plain)
    (tmp_path / "y.zip").write_text("not a zip")
    with pytest.raises(components.PackageError):
        components.import_packages(tmp_path / "y.zip")


def test_newer_app_required(root, tmp_path):
    pkg = _pack(tmp_path / "p.zip", "propainter", PROPAINTER, min_app_version="99.0")
    with pytest.raises(components.PackageError, match="99.0"):
        components.import_packages(pkg)


def test_commercial_edition_imports_packages_too(root, tmp_path, monkeypatch):
    monkeypatch.setenv("WMC_EDITION", "commercial")
    result = components.import_packages(_pack(tmp_path / "p.zip", "propainter", PROPAINTER))
    assert [i["package"] for i in result.installed] == ["propainter"]
    assert (root / "models/propainter/ProPainter.pth").exists()


def test_cancel_stops_before_anything_is_replaced(root, tmp_path):
    with pytest.raises(components.PackageError):
        components.import_packages(_pack(tmp_path / "p.zip", "propainter", PROPAINTER), cancelled=lambda: True)
    assert not (root / "models/propainter").exists()


def test_failed_swap_restores_everything(root, tmp_path, monkeypatch):
    old = root / "models/propainter/ProPainter.pth"
    old.parent.mkdir(parents=True)
    old.write_text("working")
    real_rename = Path.rename

    def flaky(self, target):
        if Path(target).name == "propainter" and ".import-tmp" in str(self):
            raise OSError("in use")
        return real_rename(self, target)
    monkeypatch.setattr(Path, "rename", flaky)
    with pytest.raises(components.PackageError):
        components.import_packages(_pack(tmp_path / "p.zip", "propainter", PROPAINTER))
    assert old.read_text() == "working"
    assert not (root / "third_party/ProPainter").exists()   # swapped in first, then rolled back
