from __future__ import annotations

import gc
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from .depth import cover_image
from .media import image_path, probe_duration, require_binary


class StableVideoGenerator:
    """Generate short portrait clips with Stable Video Diffusion XT."""

    def __init__(self, config: dict):
        self.config = config
        self.settings = config["diffusion"]
        self.root = Path(config["_root"])
        self.cache_dir = self.root / "cache" / "diffusion"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.pipe = None
        self.device = "cuda"

    def _load(self) -> None:
        if self.pipe is not None:
            return
        import torch
        from diffusers import StableVideoDiffusionPipeline

        if not torch.cuda.is_available():
            raise RuntimeError("Stable Video Diffusion requires the attached NVIDIA L4")
        print(f"Loading diffusion model: {self.settings['model']}")
        try:
            self.pipe = StableVideoDiffusionPipeline.from_pretrained(
                self.settings["model"],
                torch_dtype=torch.float16,
                variant="fp16",
            )
        except OSError:
            self.pipe = StableVideoDiffusionPipeline.from_pretrained(
                self.settings["model"],
                torch_dtype=torch.float16,
            )
        self.pipe.unet.enable_forward_chunking()
        if bool(self.settings.get("use_cpu_offload", False)):
            self.pipe.enable_model_cpu_offload()
            self.device = "cpu"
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
        try:
            for index, scene in enumerate(self.config["scenes"], start=1):
                clips.append(self.generate_scene(index, scene))
        finally:
            self.close()
        return clips

    def generate_scene(self, index: int, scene: dict) -> Path:
        source = image_path(self.root, scene["image"])
        clip = self._clip_path(index, source, scene)
        if self._valid_clip(clip):
            print(f"Diffusion {index:02d}/15: reuse {clip.name}")
            return clip

        self._load()
        import torch

        width = int(self.settings["width"])
        height = int(self.settings["height"])
        rgb = cover_image(source, width, height, overscan=1.0)
        conditioning = Image.fromarray(rgb)
        scene_settings = scene.get("diffusion", {})
        seed = int(self.config["project"]["seed"]) + index * 1009
        generator_device = "cpu" if self.device == "cpu" else "cuda"
        generator = torch.Generator(device=generator_device).manual_seed(seed)
        print(
            f"Diffusion {index:02d}/15: motion={scene_settings.get('motion_bucket_id', 150)}, "
            f"steps={self.settings['num_inference_steps']}"
        )
        with torch.inference_mode():
            result = self.pipe(
                image=conditioning,
                height=height,
                width=width,
                num_frames=int(self.settings["num_frames"]),
                num_inference_steps=int(self.settings["num_inference_steps"]),
                min_guidance_scale=float(self.settings["min_guidance_scale"]),
                max_guidance_scale=float(self.settings["max_guidance_scale"]),
                fps=int(self.settings.get("conditioning_fps", 7)),
                motion_bucket_id=int(scene_settings.get("motion_bucket_id", 150)),
                noise_aug_strength=float(scene_settings.get("noise_aug_strength", 0.035)),
                decode_chunk_size=int(self.settings["decode_chunk_size"]),
                generator=generator,
            )
        frames = [np.asarray(frame.convert("RGB")) for frame in result.frames[0]]
        self._encode_clip(frames, clip)
        del frames, result
        torch.cuda.empty_cache()
        return clip

    def _clip_path(self, index: int, source: Path, scene: dict) -> Path:
        payload = {
            "source": source.name,
            "mtime": source.stat().st_mtime_ns,
            "size": source.stat().st_size,
            "model": self.settings["model"],
            "settings": self.settings,
            "scene": scene.get("diffusion", {}),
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
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output),
        ]
        process = subprocess.Popen(command, stdin=subprocess.PIPE)
        if process.stdin is None:
            raise RuntimeError("Could not open FFmpeg diffusion clip pipe")
        try:
            for frame in frames:
                process.stdin.write(np.ascontiguousarray(frame).tobytes())
        finally:
            process.stdin.close()
        if process.wait():
            raise RuntimeError(f"Could not encode diffusion clip: {output}")
