from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Timeline:
    fps: int
    width: int
    height: int
    scene_seconds: float
    scene_count: int

    @property
    def frames_per_scene(self) -> int:
        return round(self.fps * self.scene_seconds)

    @property
    def total_frames(self) -> int:
        return self.frames_per_scene * self.scene_count

    @property
    def duration(self) -> float:
        return self.total_frames / self.fps


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    validate_config(data)
    data["_root"] = str(config_path.resolve().parent)
    return data


def get_timeline(config: dict[str, Any]) -> Timeline:
    project = config["project"]
    return Timeline(
        fps=int(project["fps"]),
        width=int(project["width"]),
        height=int(project["height"]),
        scene_seconds=float(project["scene_seconds"]),
        scene_count=len(config["scenes"]),
    )


def validate_config(config: dict[str, Any]) -> None:
    if not isinstance(config, dict):
        raise ValueError("Config must be a YAML mapping")
    for section in ("project", "render", "audio", "captions", "scenes"):
        if section not in config:
            raise ValueError(f"Missing config section: {section}")
    if len(config["scenes"]) != 15:
        raise ValueError("This production template requires exactly 15 scenes")
    p = config["project"]
    if (int(p["width"]), int(p["height"])) != (1080, 1920):
        raise ValueError("Final canvas must be 1080x1920")
    timeline = get_timeline(config)
    if abs(timeline.duration - 30.0) > 1 / timeline.fps:
        raise ValueError(f"Timeline must be 30 seconds, got {timeline.duration:.3f}")
    if config["render"].get("backend") != "diffusion_ltx_bridge":
        raise ValueError("render.backend must be diffusion_ltx_bridge")
    diffusion_backend = str(config["render"].get("backend", "")).startswith("diffusion_")
    if diffusion_backend:
        if "diffusion" not in config:
            raise ValueError("The selected diffusion backend requires a diffusion section")
        diffusion = config["diffusion"]
        if int(diffusion["width"]) % 8 or int(diffusion["height"]) % 8:
            raise ValueError("Diffusion width and height must be divisible by 8")
        clip_seconds = int(diffusion["num_frames"]) / float(diffusion["source_fps"])
        if abs(clip_seconds - timeline.scene_seconds) > 0.01:
            raise ValueError(
                f"Diffusion clips must be {timeline.scene_seconds:.2f}s, got {clip_seconds:.2f}s"
            )
        if config["render"].get("backend") == "diffusion_ltx_bridge":
            if (int(diffusion["num_frames"]) - 1) % 8:
                raise ValueError("LTX num_frames must equal 8n+1")
    required = {"image", "narration", "caption", "highlight"}
    for number, scene in enumerate(config["scenes"], start=1):
        missing = required - scene.keys()
        if missing:
            raise ValueError(f"Scene {number:02d} is missing: {sorted(missing)}")
        if config["render"].get("backend") == "diffusion_ltx_bridge":
            if not str(scene.get("video_prompt", "")).strip():
                raise ValueError(f"Scene {number:02d} requires a video_prompt")
