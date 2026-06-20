from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .captions import CaptionRenderer
from .config import get_timeline
from .depth import DepthEstimator, cover_image
from .media import ffmpeg_has_encoder, image_path, require_binary, run
from .motion import (
    CameraRenderer,
    ParticleField,
    ScenePlate,
    finish_frame,
    transition_frame,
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


def _load_plates(config: dict) -> list[ScenePlate]:
    root = Path(config["_root"])
    timeline = get_timeline(config)
    render_config = config["render"]
    estimator = DepthEstimator(render_config["depth_model"], root / "cache" / "depth")
    plates: list[ScenePlate] = []
    for index, scene in enumerate(config["scenes"], start=1):
        print(f"Depth {index:02d}/15: {scene['image']}")
        path = image_path(root, scene["image"])
        rgb = cover_image(path, timeline.width, timeline.height)
        cache_key = f"{index:02d}_{path.stat().st_mtime_ns}_{rgb.shape[1]}x{rgb.shape[0]}"
        depth = estimator.estimate(rgb, cache_key, int(render_config["depth_blur"]))
        plates.append(
            ScenePlate(
                rgb=rgb,
                depth=depth,
                motion=scene["motion"],
                seed=int(config["project"]["seed"]) + index,
            )
        )
    return plates


def render_silent_video(config: dict, output: Path) -> Path:
    if config["render"].get("backend") == "diffusion_svd":
        result = _render_diffusion_silent_video(config, output)
    else:
        result = _render_depth_silent_video(config, output)
    output.with_suffix(".meta.json").write_text(
        json.dumps({"signature": _render_signature(config)}, indent=2),
        encoding="utf-8",
    )
    return result


def _render_depth_silent_video(config: dict, output: Path) -> Path:
    ffmpeg = require_binary("ffmpeg")
    timeline = get_timeline(config)
    render_config = config["render"]
    plates = _load_plates(config)
    camera = CameraRenderer(
        timeline.width,
        timeline.height,
        float(render_config["motion_strength"]),
    )
    captioner = CaptionRenderer(config["captions"], timeline.width, timeline.height)
    particle_fields = [
        ParticleField(timeline.width, timeline.height, plate.seed) for plate in plates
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
        raise RuntimeError("Could not open FFmpeg input pipe")
    transition_frames = round(
        float(config["project"]["transition_seconds"]) * timeline.fps
    )
    rng = np.random.default_rng(int(config["project"]["seed"]))
    try:
        for scene_index, (scene, plate) in enumerate(zip(config["scenes"], plates)):
            print(f"Render {scene_index + 1:02d}/15")
            for local_frame in range(timeline.frames_per_scene):
                progress = local_frame / max(timeline.frames_per_scene - 1, 1)
                frame = camera.frame(plate, progress)
                transition_start = timeline.frames_per_scene - transition_frames
                if scene_index < len(plates) - 1 and local_frame >= transition_start:
                    amount = (local_frame - transition_start + 1) / transition_frames
                    following = camera.frame(plates[scene_index + 1], amount * 0.12)
                    frame = transition_frame(frame, following, amount, scene["transition"])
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
    return_code = process.wait()
    if return_code:
        raise RuntimeError(f"FFmpeg exited with status {return_code}")
    return output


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


def _render_diffusion_silent_video(config: dict, output: Path) -> Path:
    from .diffusion import StableVideoGenerator

    ffmpeg = require_binary("ffmpeg")
    timeline = get_timeline(config)
    render_config = config["render"]
    clip_paths = StableVideoGenerator(config).generate_all()
    clips = [_read_clip(path) for path in clip_paths]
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

    transition_frames = round(
        float(config["project"]["transition_seconds"]) * timeline.fps
    )
    rng = np.random.default_rng(int(config["project"]["seed"]))
    try:
        for scene_index, (scene, clip) in enumerate(zip(config["scenes"], clips)):
            print(f"Finish diffusion {scene_index + 1:02d}/15")
            for local_frame in range(timeline.frames_per_scene):
                progress = local_frame / max(timeline.frames_per_scene - 1, 1)
                frame = _sample_clip(clip, progress)
                frame = cv2.resize(
                    frame,
                    (timeline.width, timeline.height),
                    interpolation=cv2.INTER_LANCZOS4,
                )
                transition_start = timeline.frames_per_scene - transition_frames
                if scene_index < len(clips) - 1 and local_frame >= transition_start:
                    amount = (local_frame - transition_start + 1) / transition_frames
                    following = _sample_clip(clips[scene_index + 1], amount * 0.10)
                    following = cv2.resize(
                        following,
                        (timeline.width, timeline.height),
                        interpolation=cv2.INTER_LANCZOS4,
                    )
                    frame = transition_frame(frame, following, amount, scene["transition"])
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
