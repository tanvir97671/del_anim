from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np


def smoothstep(value: float) -> float:
    value = float(np.clip(value, 0.0, 1.0))
    return value * value * (3.0 - 2.0 * value)


def ease_out_cubic(value: float) -> float:
    value = float(np.clip(value, 0.0, 1.0))
    return 1.0 - (1.0 - value) ** 3


@dataclass
class ScenePlate:
    rgb: np.ndarray
    depth: np.ndarray
    motion: dict
    seed: int


class CameraRenderer:
    def __init__(self, width: int, height: int, strength: float = 1.0):
        self.width = width
        self.height = height
        self.strength = strength
        y, x = np.mgrid[0:height, 0:width].astype(np.float32)
        self.x = x
        self.y = y

    def frame(self, plate: ScenePlate, progress: float) -> np.ndarray:
        progress = ease_out_cubic(progress)
        source_h, source_w = plate.rgb.shape[:2]
        cx = self.width / 2.0
        cy = self.height / 2.0
        source_cx = source_w / 2.0
        source_cy = source_h / 2.0

        center_left = round((source_w - self.width) / 2)
        center_top = round((source_h - self.height) / 2)
        depth = plate.depth[
            center_top : center_top + self.height,
            center_left : center_left + self.width,
        ]
        depth_weight = 0.22 + 0.78 * depth
        motion = plate.motion
        shift_x = float(motion.get("x", 0.0)) * self.width * progress * depth_weight
        shift_y = float(motion.get("y", 0.0)) * self.height * progress * depth_weight
        zoom = float(motion.get("zoom", 0.0)) * progress * self.strength
        scale = np.maximum(0.82, 1.0 + zoom * depth_weight)

        map_x = source_cx + (self.x - cx - shift_x) / scale
        map_y = source_cy + (self.y - cy - shift_y) / scale
        frame = cv2.remap(
            plate.rgb,
            map_x.astype(np.float32),
            map_y.astype(np.float32),
            interpolation=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        return frame


def transition_frame(
    current: np.ndarray,
    following: np.ndarray,
    amount: float,
    kind: str,
) -> np.ndarray:
    amount = smoothstep(amount)
    height, width = current.shape[:2]

    if kind in {"push_down", "flood", "submerge"}:
        offset = round(height * amount)
        a = np.roll(current, offset, axis=0)
        b = np.roll(following, offset - height, axis=0)
        mask = np.zeros((height, 1, 1), dtype=np.float32)
        mask[:offset] = 1.0
        mixed = a * (1.0 - mask) + b * mask
    elif kind in {"crystal_wipe", "silhouette"}:
        boundary = width * amount
        x = np.arange(width, dtype=np.float32)[None, :, None]
        mask = np.clip((boundary - x + width * 0.08) / (width * 0.16), 0.0, 1.0)
        mixed = current * (1.0 - mask) + following * mask
    else:
        mixed = current * (1.0 - amount) + following * amount

    if kind in {"bloom", "flare", "macro", "match_cut"}:
        flash = np.sin(np.pi * amount) ** 4
        mixed = mixed + 95.0 * flash
    elif kind in {"heat_haze", "liquid", "condensation"}:
        blur = max(1, (round(17 * np.sin(np.pi * amount)) | 1))
        mixed = cv2.GaussianBlur(mixed.astype(np.uint8), (blur, blur), 0)
    elif kind == "time_blur":
        blurred = cv2.GaussianBlur(mixed.astype(np.uint8), (31, 5), 0)
        mixed = mixed * 0.45 + blurred * 0.55

    return np.clip(mixed, 0, 255).astype(np.uint8)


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


def finish_frame(frame: np.ndarray, grain: float, vignette: float, rng: np.random.Generator) -> np.ndarray:
    height, width = frame.shape[:2]
    if vignette > 0:
        mask = _vignette_mask(width, height, float(vignette))
        frame = frame.astype(np.float32) * mask[..., None]
    if grain > 0:
        noise = rng.normal(0.0, 255.0 * grain, (height, width, 1))
        frame = frame.astype(np.float32) + noise
    return np.clip(frame, 0, 255).astype(np.uint8)
