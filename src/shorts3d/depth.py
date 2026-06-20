from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def cover_image(path: Path, width: int, height: int, overscan: float = 1.14) -> np.ndarray:
    """Load an image and make a centered overscanned portrait crop."""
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
    h, w = resized.shape[:2]
    left = (w - target_w) // 2
    top = (h - target_h) // 2
    return np.ascontiguousarray(resized[top : top + target_h, left : left + target_w])


class DepthEstimator:
    def __init__(self, model_name: str, cache_dir: Path):
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._processor = None
        self._model = None
        self._device = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self._device.type == "cuda" else torch.float32
        self._processor = AutoImageProcessor.from_pretrained(self.model_name)
        self._model = AutoModelForDepthEstimation.from_pretrained(
            self.model_name,
            torch_dtype=dtype,
        ).to(self._device)
        self._model.eval()

    def estimate(self, rgb: np.ndarray, cache_key: str, blur: int = 9) -> np.ndarray:
        cache_path = self.cache_dir / f"{cache_key}.npy"
        if cache_path.exists():
            cached = np.load(cache_path).astype(np.float32)
            if cached.shape == rgb.shape[:2]:
                return cached

        self._load()
        import torch

        pil_image = Image.fromarray(rgb)
        inputs = self._processor(images=pil_image, return_tensors="pt")
        model_dtype = next(self._model.parameters()).dtype
        inputs = {
            key: value.to(
                device=self._device,
                dtype=model_dtype if value.is_floating_point() else value.dtype,
            )
            for key, value in inputs.items()
        }
        with torch.inference_mode():
            outputs = self._model(**inputs)
            depth = torch.nn.functional.interpolate(
                outputs.predicted_depth.unsqueeze(1).float(),
                size=rgb.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()
        depth_np = depth.detach().cpu().numpy()
        low, high = np.percentile(depth_np, (2.0, 98.0))
        depth_np = np.clip((depth_np - low) / max(high - low, 1e-6), 0.0, 1.0)
        blur = max(1, int(blur) | 1)
        depth_np = cv2.GaussianBlur(depth_np, (blur, blur), 0)
        np.save(cache_path, depth_np.astype(np.float16))
        return depth_np.astype(np.float32)
