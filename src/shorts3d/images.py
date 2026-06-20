from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def cover_image(path: Path, width: int, height: int, overscan: float = 1.0) -> np.ndarray:
    """Load an image and make a centered portrait crop at the requested size."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    target_w = round(width * overscan)
    target_h = round(height * overscan)
    source_h, source_w = image.shape[:2]
    scale = max(target_w / source_w, target_h / source_h)
    resized = cv2.resize(
        image,
        (round(source_w * scale), round(source_h * scale)),
        interpolation=cv2.INTER_LANCZOS4,
    )
    resized_h, resized_w = resized.shape[:2]
    left = (resized_w - target_w) // 2
    top = (resized_h - target_h) // 2
    return np.ascontiguousarray(resized[top : top + target_h, left : left + target_w])

