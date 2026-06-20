from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np


class ParticleField:
    def __init__(self, width: int, height: int, seed: int, count: int = 58):
        rng = np.random.default_rng(seed)
        self.width = width
        self.height = height
        self.x = rng.uniform(0, width, count)
        self.y = rng.uniform(0, height, count)
        self.radius = rng.uniform(0.7, 2.8, count)
        self.speed = rng.uniform(9.0, 42.0, count)
        self.alpha = rng.uniform(0.12, 0.42, count)

    def draw(self, frame: np.ndarray, seconds: float) -> np.ndarray:
        overlay = frame.copy()
        for x, y, radius, speed, alpha in zip(
            self.x, self.y, self.radius, self.speed, self.alpha
        ):
            py = int((y - seconds * speed) % self.height)
            px = int(x + 8.0 * np.sin(seconds * 0.7 + y)) % self.width
            color = int(170 + alpha * 160)
            cv2.circle(overlay, (px, py), max(1, round(radius)), (color, color, color), -1)
        return cv2.addWeighted(overlay, 0.32, frame, 0.68, 0)


@lru_cache(maxsize=8)
def _vignette_mask(width: int, height: int, vignette: float) -> np.ndarray:
    kernel_x = cv2.getGaussianKernel(width, width * 0.58)
    kernel_y = cv2.getGaussianKernel(height, height * 0.62)
    mask = kernel_y @ kernel_x.T
    mask = mask / mask.max()
    return ((1.0 - vignette) + vignette * mask).astype(np.float32)


def finish_frame(
    frame: np.ndarray,
    grain: float,
    vignette: float,
    rng: np.random.Generator,
) -> np.ndarray:
    height, width = frame.shape[:2]
    if vignette > 0:
        mask = _vignette_mask(width, height, float(vignette))
        frame = frame.astype(np.float32) * mask[..., None]
    if grain > 0:
        noise = rng.normal(0.0, 255.0 * grain, (height, width, 1))
        frame = frame.astype(np.float32) + noise
    return np.clip(frame, 0, 255).astype(np.uint8)
