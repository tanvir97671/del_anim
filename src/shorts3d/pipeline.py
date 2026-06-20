from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .captions import CaptionRenderer
from .config import get_timeline
from .media import ffmpeg_has_encoder, image_path, require_binary, run
from .motion import (
    ParticleField,
    finish_frame,
)


def validate_assets(config: dict) -> list[str]:
    root = Path(config["_root"])
    messages: list[str] = []
    for index, scene in enumerate(config["scenes"], start=1):
        path = image_path(root, scene["image"])
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Unreadable image: {path}")
        height, width = image.shape[:2]
        if height <= width:
            raise ValueError(f"Scene {index:02d} is not portrait: {width}x{height}")
        status = "OK" if height >= 1920 and width >= 1080 else "will upscale"
        messages.append(f"{index:02d}  {path.name:<12} {width}x{height}  {status}")
    return messages


def _render_signature(config: dict) -> str:
    root = Path(config["_root"])
    images = []
    for scene in config["scenes"]:
        path = image_path(root, scene["image"])
        images.append(
            {"name": path.name, "size": path.stat().st_size, "mtime": path.stat().st_mtime_ns}
        )
    payload = {
        "project": config["project"],
        "render": config["render"],
        "diffusion": config.get("diffusion"),
        "captions": config["captions"],
        "scenes": config["scenes"],
        "images": images,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


def silent_video_ready(config: dict, path: Path) -> bool:
    metadata = path.with_suffix(".meta.json")
    if not path.exists() or not metadata.exists():
        return False
    try:
        saved = json.loads(metadata.read_text(encoding="utf-8"))
        return saved.get("signature") == _render_signature(config)
    except (OSError, ValueError, json.JSONDecodeError):
        return False


def render_silent_video(config: dict, output: Path) -> Path:
    result = _render_diffusion_silent_video(config, output)
    output.with_suffix(".meta.json").write_text(
        json.dumps({"signature": _render_signature(config)}, indent=2),
        encoding="utf-8",
    )
    return result


def _read_clip(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Could not open diffusion clip: {path}")
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    if len(frames) < 2:
        raise ValueError(f"Diffusion clip has too few frames: {path}")
    return frames


def _sample_clip(frames: list[np.ndarray], progress: float) -> np.ndarray:
    position = float(np.clip(progress, 0.0, 1.0)) * (len(frames) - 1)
    left = int(position)
    right = min(left + 1, len(frames) - 1)
    amount = position - left
    if left == right or amount <= 1e-6:
        return frames[left].copy()
    return cv2.addWeighted(frames[left], 1.0 - amount, frames[right], amount, 0.0)


def _validate_bridge_chain(clips: list[list[np.ndarray]], threshold: float = 8.0) -> None:
    for index, clip in enumerate(clips):
        following = clips[(index + 1) % len(clips)]
        error = float(
            np.mean(
                np.abs(clip[-1].astype(np.float32) - following[0].astype(np.float32))
            )
        )
        print(f"Boundary {index + 1:02d}: mean pixel error={error:.2f}")
        if error > threshold:
            raise ValueError(
                f"Bridge {index + 1:02d} does not share its endpoint with the next bridge"
            )


def _render_diffusion_silent_video(config: dict, output: Path) -> Path:
    from .diffusion import ContinuousBridgeGenerator

    ffmpeg = require_binary("ffmpeg")
    timeline = get_timeline(config)
    render_config = config["render"]
    clip_paths = ContinuousBridgeGenerator(config).generate_all()
    clips = [_read_clip(path) for path in clip_paths]
    _validate_bridge_chain(clips)
    captioner = CaptionRenderer(config["captions"], timeline.width, timeline.height)
    particle_fields = [
        ParticleField(
            timeline.width,
            timeline.height,
            int(config["project"]["seed"]) + index,
            count=36,
        )
        for index in range(len(clips))
    ]
    requested_encoder = str(render_config["encoder"])
    encoder = requested_encoder if ffmpeg_has_encoder(requested_encoder) else "libx264"
    if encoder != requested_encoder:
        print(f"Encoder {requested_encoder} unavailable; falling back to libx264")

    output.parent.mkdir(parents=True, exist_ok=True)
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
        f"{timeline.width}x{timeline.height}",
        "-r",
        str(timeline.fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        encoder,
    ]
    if encoder == "h264_nvenc":
        command += [
            "-preset",
            "p6",
            "-tune",
            "hq",
            "-rc",
            "vbr",
            "-cq",
            "18",
            "-b:v",
            str(render_config["video_bitrate"]),
            "-maxrate",
            "24M",
            "-bufsize",
            "32M",
        ]
    else:
        command += ["-preset", "medium", "-crf", "18"]
    command += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    if process.stdin is None:
        raise RuntimeError("Could not open FFmpeg diffusion finishing pipe")

    rng = np.random.default_rng(int(config["project"]["seed"]))
    try:
        for scene_index, (scene, clip) in enumerate(zip(config["scenes"], clips)):
            print(f"Finish diffusion {scene_index + 1:02d}/15")
            for local_frame in range(timeline.frames_per_scene):
                # The following bridge owns the shared endpoint, avoiding a one-frame hold.
                progress = local_frame / timeline.frames_per_scene
                frame = _sample_clip(clip, progress)
                frame = cv2.resize(
                    frame,
                    (timeline.width, timeline.height),
                    interpolation=cv2.INTER_LANCZOS4,
                )
                if bool(render_config.get("particles", True)):
                    absolute_seconds = (
                        scene_index * timeline.scene_seconds + local_frame / timeline.fps
                    )
                    frame = particle_fields[scene_index].draw(frame, absolute_seconds)
                frame = captioner.draw(
                    frame,
                    scene["caption"],
                    scene["highlight"],
                    progress,
                )
                frame = finish_frame(
                    frame,
                    float(render_config["grain"]),
                    float(render_config["vignette"]),
                    rng,
                )
                process.stdin.write(np.ascontiguousarray(frame).tobytes())
    finally:
        process.stdin.close()
    if process.wait():
        raise RuntimeError("FFmpeg failed while finishing the diffusion video")
    return output


def assemble_final(config: dict, silent_video: Path, narration: Path, ambience: Path, output: Path) -> Path:
    ffmpeg = require_binary("ffmpeg")
    timeline = get_timeline(config)
    audio_config = config["audio"]
    output.parent.mkdir(parents=True, exist_ok=True)
    audio_filter = (
        f"[1:a]volume={float(audio_config['narration_gain_db']):.2f}dB[n];"
        f"[2:a]volume={float(audio_config['ambience_gain_db']):.2f}dB[a];"
        "[n][a]amix=inputs=2:duration=longest:normalize=0,"
        f"loudnorm=I={int(audio_config['target_lufs'])}:TP=-1.0:LRA=7[m]"
    )
    run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(silent_video),
            "-i",
            str(narration),
            "-i",
            str(ambience),
            "-filter_complex",
            audio_filter,
            "-map",
            "0:v:0",
            "-map",
            "[m]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-t",
            f"{timeline.duration:.3f}",
            "-movflags",
            "+faststart",
            str(output),
        ]
    )
    return output
