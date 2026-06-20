from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def require_binary(name: str) -> str:
    binary = shutil.which(name)
    if not binary:
        raise RuntimeError(f"Required binary '{name}' was not found on PATH")
    return binary


def run(command: list[str], *, quiet: bool = False) -> None:
    kwargs = {"check": True}
    if quiet:
        kwargs.update(stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    subprocess.run(command, **kwargs)


def ffmpeg_has_encoder(encoder: str) -> bool:
    ffmpeg = require_binary("ffmpeg")
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-encoders"],
        check=True,
        capture_output=True,
        text=True,
    )
    return encoder in result.stdout


def image_path(root: Path, filename: str) -> Path:
    requested = root / "assets" / "images" / filename
    if requested.exists():
        return requested
    stem = requested.stem
    alternatives = [
        root / "assets" / "images" / f"{stem}{suffix}"
        for suffix in (".png", ".jpg", ".jpeg", ".webp")
    ]
    for candidate in alternatives:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Missing scene image: {requested}")


def probe_duration(path: Path) -> float:
    ffprobe = require_binary("ffprobe")
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return float(result.stdout.strip())
