from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from PIL import Image

from .masking import StaticMaskBundle, build_static_mask, resolve_inpaint_flag

BackendName = Literal["opencv", "lama"]


class InpaintBackend:
    """Base class for inpainting backends."""

    name: BackendName = "opencv"

    def process_frame(
        self,
        frame: np.ndarray,
        mask_bundle: StaticMaskBundle,
        radius: float,
        method: str,
    ) -> np.ndarray:
        raise NotImplementedError


class OpenCVBackend(InpaintBackend):
    name: BackendName = "opencv"

    def process_frame(
        self,
        frame: np.ndarray,
        mask_bundle: StaticMaskBundle,
        radius: float,
        method: str,
    ) -> np.ndarray:
        hard = mask_bundle.hard_mask
        soft = mask_bundle.soft_mask
        inpaint_flag = resolve_inpaint_flag(method)
        cleaned = cv2.inpaint(frame, hard, radius, inpaint_flag)

        if np.array_equal(hard, soft):
            return np.where(hard[..., None] == 0, frame, cleaned)

        alpha = (soft.astype(np.float32) / 255.0)[..., None]
        blended = frame.astype(np.float32) * (1.0 - alpha) + cleaned.astype(np.float32) * alpha
        return blended.astype(frame.dtype)


class LamaBackend(InpaintBackend):
    name: BackendName = "lama"
    _shared_model = None
    _model_variant: str | None = None

    def __init__(self) -> None:
        simple_lama = None
        lama_inpainting = None
        try:  # Newer versions expose SimpleLama
            from simple_lama_inpainting import SimpleLama  # type: ignore

            simple_lama = SimpleLama
        except ImportError:
            pass

        if simple_lama is None:
            try:
                from simple_lama_inpainting import LamaInpainting  # type: ignore

                lama_inpainting = LamaInpainting
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise RuntimeError(
                    "simple-lama-inpainting is not installed. Install it via "
                    "`pip install simple-lama-inpainting` to enable the LaMa backend."
                ) from exc

        if simple_lama is not None:
            if LamaBackend._shared_model is None or LamaBackend._model_variant != "simple":
                LamaBackend._shared_model = simple_lama()
                LamaBackend._model_variant = "simple"
            self._model = LamaBackend._shared_model
            self._variant = "simple"
        else:
            if LamaBackend._shared_model is None or LamaBackend._model_variant != "legacy":
                LamaBackend._shared_model = lama_inpainting()  # type: ignore[call-arg]
                LamaBackend._model_variant = "legacy"
            self._model = LamaBackend._shared_model
            self._variant = "legacy"

    def process_frame(
        self,
        frame: np.ndarray,
        mask_bundle: StaticMaskBundle,
        radius: float,
        method: str,
    ) -> np.ndarray:
        hard = mask_bundle.hard_mask
        mask = np.where(hard > 0, 255, 0).astype(np.uint8)

        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if self._variant == "simple":
            result = self._model(image_rgb, mask)
            if isinstance(result, Image.Image):
                result_rgb = np.array(result)
            else:
                result_rgb = np.asarray(result)
        else:  # legacy API returns numpy array in RGB order
            result_rgb = self._model(image_rgb, mask)

        result_bgr = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)

        # Blend softly using soft mask if available.
        soft = mask_bundle.soft_mask
        if np.array_equal(soft, hard):
            return result_bgr

        alpha = (soft.astype(np.float32) / 255.0)[..., None]
        blended = frame.astype(np.float32) * (1.0 - alpha) + result_bgr.astype(np.float32) * alpha
        return blended.astype(frame.dtype)


@dataclass
class BackendFactory:
    """Factory to create backends and mask bundles."""

    backend_name: BackendName
    dilate: int
    feather: int

    def create_backend(self) -> InpaintBackend:
        if self.backend_name == "opencv":
            return OpenCVBackend()
        if self.backend_name == "lama":
            return LamaBackend()
        raise ValueError(f"Unsupported backend: {self.backend_name}")

    def build_mask(self, mask: np.ndarray) -> StaticMaskBundle:
        return build_static_mask(mask, self.dilate, self.feather)


def ensure_backend(name: str) -> BackendName:
    lowered = name.lower()
    if lowered not in {"opencv", "lama"}:
        raise ValueError(f"Unknown backend '{name}'. Supported: opencv, lama.")
    return lowered  # type: ignore[return-value]
