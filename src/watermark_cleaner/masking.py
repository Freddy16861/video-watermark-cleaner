from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass


@dataclass
class StaticMaskBundle:
    soft_mask: np.ndarray
    hard_mask: np.ndarray


def build_static_mask(mask: np.ndarray, dilate_iterations: int, feather: int) -> StaticMaskBundle:
    """Expand and feather a static mask for inpainting."""
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    base = np.clip(mask, 0, 255).astype(np.uint8)

    if dilate_iterations > 0:
        kernel_size = 2 * dilate_iterations + 1
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        base = cv2.dilate(base, kernel, iterations=1)

    hard = np.where(base > 0, 255, 0).astype(np.uint8)

    if feather > 0:
        kernel_size = max(1, 2 * feather + 1)
        soft = cv2.GaussianBlur(hard.astype(np.float32), (kernel_size, kernel_size), 0)
        soft = np.clip(soft, 0, 255).astype(np.uint8)
    else:
        soft = hard

    return StaticMaskBundle(soft_mask=soft, hard_mask=hard)


def resolve_inpaint_flag(method: str) -> int:
    method = method.lower()
    if method == "telea":
        return cv2.INPAINT_TELEA
    if method in {"ns", "navier-stokes", "navier"}:
        return cv2.INPAINT_NS
    raise ValueError(f"Unsupported inpaint method: {method}")


def inpaint_with_static_mask(
    frame: np.ndarray,
    mask_bundle: StaticMaskBundle,
    radius: float,
    method: str,
) -> np.ndarray:
    inpaint_flag = resolve_inpaint_flag(method)
    hard = mask_bundle.hard_mask
    soft = mask_bundle.soft_mask

    cleaned = cv2.inpaint(frame, hard, radius, inpaint_flag)
    if np.array_equal(soft, hard):
        return np.where(hard[..., None] == 0, frame, cleaned)

    alpha = (soft.astype(np.float32) / 255.0)[..., None]
    blended = frame.astype(np.float32) * (1.0 - alpha) + cleaned.astype(np.float32) * alpha
    return blended.astype(frame.dtype)
