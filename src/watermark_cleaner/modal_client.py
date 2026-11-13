"""Authenticated access to the deployed GPU worker."""

from __future__ import annotations

import os
from importlib.util import find_spec
from time import monotonic

from .i18n import tr


def configured() -> bool:
    return bool(os.environ.get("WMC_MODAL_APP"))


def unavailable_reason() -> str | None:
    if not configured():
        return tr("请先部署 Modal，并设置 WMC_MODAL_APP")
    if find_spec("modal") is None:
        return tr("未安装 Modal SDK")
    return None


def worker():
    import modal

    return modal.Cls.from_name(os.environ["WMC_MODAL_APP"], "GpuWorker")()


def run(method, *args, cancelled=None):
    from modal.exception import TimeoutError as ModalTimeout

    if cancelled and cancelled():
        raise RuntimeError("cancelled")
    call = method.spawn(*args)
    deadline = monotonic() + 420
    while monotonic() < deadline and not (cancelled and cancelled()):
        try:
            return call.get(timeout=1)
        except (TimeoutError, ModalTimeout):
            pass
    call.cancel()
    if cancelled and cancelled():
        raise RuntimeError("cancelled")
    raise TimeoutError("Modal did not return a result within 7 minutes")
