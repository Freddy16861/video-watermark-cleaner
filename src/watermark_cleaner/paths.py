"""Where third-party code and model weights live.

Defaults to `<project>/third_party` and `<project>/models` (filled by
`scripts/setup_models.py`). Set WMC_HOME to point at another project root.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("WMC_HOME") or Path(__file__).resolve().parents[2])
THIRD_PARTY_DIR = PROJECT_ROOT / "third_party"
MODELS_DIR = PROJECT_ROOT / "models"

PROPAINTER_CODE = THIRD_PARTY_DIR / "ProPainter"
PROPAINTER_WEIGHTS = MODELS_DIR / "propainter"
MINIMAX_CODE = THIRD_PARTY_DIR / "MiniMax-Remover"
MINIMAX_WEIGHTS = MODELS_DIR / "minimax-remover"
SAM2_WEIGHTS = MODELS_DIR / "sam2.1-hiera-large"
LAMA_WEIGHTS = MODELS_DIR / "lama"
FLORENCE_WEIGHTS = MODELS_DIR / "florence-2-large"

# Per-user state that outlives reinstalls (the license).
USER_DATA_DIR = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "Fremover"
LICENSE_FILE = USER_DATA_DIR / "license.dat"


def edition() -> str:
    """"commercial" in a packaged commercial build, else "personal". The build script writes
    `_edition.py` (EDITION = "commercial") before packaging; it is not in the repository,
    so running from source is always the personal edition. WMC_EDITION=commercial turns
    the commercial behaviour on for testing; nothing turns it off."""
    try:
        from ._edition import EDITION  # type: ignore[import-not-found]
    except ImportError:
        EDITION = "personal"
    if os.environ.get("WMC_EDITION") == "commercial":
        return "commercial"
    return "commercial" if EDITION == "commercial" else "personal"


def add_to_sys_path(path: Path) -> None:
    entry = str(path)
    if entry not in sys.path:
        sys.path.insert(0, entry)
