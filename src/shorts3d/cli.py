from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from .audio import create_ambience, synthesize_narration
from .config import get_timeline, load_config
from .pipeline import assemble_final, render_silent_video, validate_assets


def paths(config: dict) -> dict[str, Path]:
    root = Path(config["_root"])
    return {
        "narration": root / "assets" / "audio" / "narration.wav",
        "ambience": root / "assets" / "audio" / "ambience.wav",
        "silent": root / "output" / "silent.mp4",
        "final": root / "output" / "cave_of_crystals_short.mp4",
    }


def run_validate(config: dict) -> None:
    timeline = get_timeline(config)
    print(
        f"Timeline: {timeline.width}x{timeline.height}, {timeline.fps} fps, "
        f"{timeline.total_frames} frames, {timeline.duration:.2f} seconds"
    )
    for message in validate_assets(config):
        print(message)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render a depth-aware 30-second science short")
    parser.add_argument(
        "command",
        choices=("validate", "narrate", "sound", "render", "assemble", "all"),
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
