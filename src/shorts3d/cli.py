from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from .audio import create_ambience, synthesize_narration
from .config import get_timeline, load_config
from .media import ffmpeg_has_encoder, probe_duration, require_binary
from .pipeline import (
    assemble_final,
    render_silent_video,
    silent_video_ready,
    validate_assets,
)


def paths(config: dict) -> dict[str, Path]:
    root = Path(config["_root"])
    return {
        "narration": root / "assets" / "audio" / "narration.wav",
        "ambience": root / "assets" / "audio" / "ambience.wav",
        "silent": root / "output" / "silent.mp4",
        "final": root / "output" / "cave_of_crystals_short.mp4",
    }


def media_ready(path: Path, expected_duration: float = 30.0) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        return abs(probe_duration(path) - expected_duration) <= 0.15
    except (OSError, RuntimeError, ValueError):
        return False


def run_validate(config: dict) -> None:
    timeline = get_timeline(config)
    print(
        f"Timeline: {timeline.width}x{timeline.height}, {timeline.fps} fps, "
        f"{timeline.total_frames} frames, {timeline.duration:.2f} seconds"
    )
    for message in validate_assets(config):
        print(message)


def run_doctor(config: dict) -> None:
    import cv2
    import diffusers
    import numpy as np
    import torch
    import transformers

    try:
        require_binary("ffmpeg")
        require_binary("ffprobe")
    except RuntimeError as error:
        raise RuntimeError(
            "FFmpeg tools are missing. In Lightning run: "
            "`sudo apt-get update -qq && sudo apt-get install -y --no-install-recommends ffmpeg`"
        ) from error
    if sys.version_info < (3, 13) and int(np.__version__.split(".")[0]) >= 2:
        raise RuntimeError(
            "NumPy 2.x is incompatible with Lightning's preinstalled Python 3.12 "
            "scientific stack. Reinstall from the updated requirements."
        )
    try:
        if config["render"].get("backend") == "diffusion_svd":
            from diffusers import StableVideoDiffusionPipeline  # noqa: F401
        else:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation  # noqa: F401
    except (ImportError, RuntimeError, ValueError) as error:
        raise RuntimeError(
            "The video model stack is inconsistent. Run `bash scripts/lightning.sh`, "
            "then rerun `shorts3d doctor`."
        ) from error
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; attach the NVIDIA L4 before rendering")
    print(f"Executable:   {sys.executable}")
    print(f"Python:       {sys.version.split()[0]}")
    print(f"NumPy:        {np.__version__}")
    print(f"OpenCV:       {cv2.__version__}")
    print(f"Diffusers:    {diffusers.__version__}")
    print(f"Transformers: {transformers.__version__}")
    print(f"PyTorch:      {torch.__version__}")
    print(f"GPU:          {torch.cuda.get_device_name(0)}")
    print(f"NVENC:        {'yes' if ffmpeg_has_encoder('h264_nvenc') else 'no (CPU fallback)'}")
    run_validate(config)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render a diffusion-animated 30-second science short")
    parser.add_argument(
        "command",
        choices=(
            "doctor",
            "validate",
            "narrate",
            "sound",
            "render",
            "assemble",
            "resume",
            "all",
        ),
    )
    parser.add_argument("--config", default="project.yaml")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    media = paths(config)

    if args.command == "validate":
        run_validate(config)
        return
    if args.command == "doctor":
        run_doctor(config)
        return
    if args.command == "all":
        run_doctor(config)
    if args.command == "resume":
        run_doctor(config)
        if not media_ready(media["narration"]):
            asyncio.run(synthesize_narration(config, media["narration"]))
        else:
            print(f"Reuse: {media['narration']}")
        if not media_ready(media["ambience"]):
            create_ambience(config, media["ambience"])
        else:
            print(f"Reuse: {media['ambience']}")
        if not media_ready(media["silent"]) or not silent_video_ready(config, media["silent"]):
            render_silent_video(config, media["silent"])
        else:
            print(f"Reuse: {media['silent']}")
        assemble_final(
            config,
            media["silent"],
            media["narration"],
            media["ambience"],
            media["final"],
        )
        print(f"Finished: {media['final']}")
        return
    if args.command in {"narrate", "all"}:
        asyncio.run(synthesize_narration(config, media["narration"]))
    if args.command in {"sound", "all"}:
        create_ambience(config, media["ambience"])
    if args.command in {"render", "all"}:
        run_validate(config)
        render_silent_video(config, media["silent"])
    if args.command in {"assemble", "all"}:
        missing = [str(path) for key, path in media.items() if key != "final" and not path.exists()]
        if missing:
            raise FileNotFoundError(f"Missing prerequisite media: {', '.join(missing)}")
        assemble_final(
            config,
            media["silent"],
            media["narration"],
            media["ambience"],
            media["final"],
        )
        print(f"Finished: {media['final']}")


if __name__ == "__main__":
    main()
