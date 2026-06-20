from __future__ import annotations

import gc
import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .images import cover_image
from .media import image_path, probe_duration, require_binary


class ContinuousBridgeGenerator:
    """Generate endpoint-conditioned LTX bridges between sequential keyframes."""

    def __init__(self, config: dict):
        self.config = config
        self.settings = config["diffusion"]
        self.root = Path(config["_root"])
        self.cache_dir = self.root / "cache" / "diffusion_bridges"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.pipe = None

    def _load(self) -> None:
        if self.pipe is not None:
            return
        import torch
        from diffusers import LTXConditionPipeline

        if not torch.cuda.is_available():
            raise RuntimeError("LTX bridge diffusion requires the attached NVIDIA L4")
        print(f"Loading endpoint-conditioned model: {self.settings['model']}")
        self.pipe = LTXConditionPipeline.from_pretrained(
            self.settings["model"],
            torch_dtype=torch.bfloat16,
        )
        if bool(self.settings.get("use_cpu_offload", False)):
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe.to("cuda")

    def close(self) -> None:
        if self.pipe is not None:
            del self.pipe
            self.pipe = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def generate_all(self) -> list[Path]:
        clips: list[Path] = []
        scenes = self.config["scenes"]
        try:
            for index, scene in enumerate(scenes):
                next_scene = scenes[(index + 1) % len(scenes)]
                clips.append(self.generate_bridge(index + 1, scene, next_scene))
        finally:
            self.close()
        return clips

    def generate_bridge(self, index: int, scene: dict, next_scene: dict) -> Path:
        start_path = image_path(self.root, scene["image"])
        end_path = image_path(self.root, next_scene["image"])
        clip = self._clip_path(index, start_path, end_path, scene)
        if self._valid_clip(clip):
            print(f"Bridge {index:02d}/15: reuse {clip.name}")
            return clip

        self._load()
        import torch
        from diffusers.pipelines.ltx.pipeline_ltx_condition import LTXVideoCondition

        width = int(self.settings["width"])
        height = int(self.settings["height"])
        start_rgb = cover_image(start_path, width, height, overscan=1.0)
        end_rgb = cover_image(end_path, width, height, overscan=1.0)
        start_image = Image.fromarray(start_rgb)
        end_image = Image.fromarray(end_rgb)
        num_frames = int(self.settings["num_frames"])
        strength = float(self.settings.get("endpoint_strength", 1.0))
        conditions = [
            LTXVideoCondition(image=start_image, frame_index=0, strength=strength),
            LTXVideoCondition(image=end_image, frame_index=num_frames - 1, strength=strength),
        ]
        seed = int(self.config["project"]["seed"]) + index * 1009
        generator = torch.Generator(device="cpu").manual_seed(seed)
        print(
            f"Bridge {index:02d}/15: {start_path.name} -> {end_path.name}, "
            f"steps={self.settings['num_inference_steps']}"
        )
        with torch.inference_mode():
            result = self.pipe(
                conditions=conditions,
                prompt=scene["video_prompt"],
                negative_prompt=self.settings["negative_prompt"],
                height=height,
                width=width,
                num_frames=num_frames,
                frame_rate=int(self.settings.get("model_frame_rate", 30)),
                num_inference_steps=int(self.settings["num_inference_steps"]),
                guidance_scale=float(self.settings["guidance_scale"]),
                image_cond_noise_scale=float(self.settings["image_cond_noise_scale"]),
                generator=generator,
            )
        frames = [np.asarray(frame.convert("RGB")) for frame in result.frames[0]]
        frames = self._lock_endpoints(frames, start_rgb, end_rgb)
        self._encode_clip(frames, clip)
        del frames, result
        torch.cuda.empty_cache()
        return clip

    @staticmethod
    def _lock_endpoints(
        frames: list[np.ndarray],
        start: np.ndarray,
        end: np.ndarray,
        feather: int = 4,
    ) -> list[np.ndarray]:
        """Force identical shared endpoints while feathering away diffusion drift."""
        if len(frames) < feather * 2:
            raise ValueError("Bridge contains too few frames for endpoint locking")
        output = [np.ascontiguousarray(frame) for frame in frames]
        for offset in range(feather):
            anchor_weight = 1.0 - offset / feather
            output[offset] = cv2.addWeighted(
                start, anchor_weight, output[offset], 1.0 - anchor_weight, 0.0
            )
            reverse = len(output) - 1 - offset
            output[reverse] = cv2.addWeighted(
                end, anchor_weight, output[reverse], 1.0 - anchor_weight, 0.0
            )
        output[0] = start.copy()
        output[-1] = end.copy()
        return output

    def _clip_path(self, index: int, start: Path, end: Path, scene: dict) -> Path:
        payload = {
            "start": [start.name, start.stat().st_size, start.stat().st_mtime_ns],
            "end": [end.name, end.stat().st_size, end.stat().st_mtime_ns],
            "model": self.settings["model"],
            "settings": self.settings,
            "prompt": scene["video_prompt"],
            "seed": int(self.config["project"]["seed"]) + index * 1009,
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()[:12]
        return self.cache_dir / f"{index:02d}_{digest}.mp4"

    @staticmethod
    def _valid_clip(path: Path) -> bool:
        if not path.exists() or path.stat().st_size == 0:
            return False
        try:
            return abs(probe_duration(path) - 2.0) <= 0.15
        except (OSError, RuntimeError, ValueError):
            return False

    def _encode_clip(self, frames: list[np.ndarray], output: Path) -> None:
        ffmpeg = require_binary("ffmpeg")
        width = int(self.settings["width"])
        height = int(self.settings["height"])
        fps = float(self.settings["source_fps"])
        command = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{fps:g}",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "10",
            "-g",
            "1",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output),
        ]
        process = subprocess.Popen(command, stdin=subprocess.PIPE)
        if process.stdin is None:
            raise RuntimeError("Could not open FFmpeg bridge clip pipe")
        try:
            for frame in frames:
                process.stdin.write(np.ascontiguousarray(frame).tobytes())
        finally:
            process.stdin.close()
        if process.wait():
            raise RuntimeError(f"Could not encode bridge clip: {output}")
