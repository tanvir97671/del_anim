from __future__ import annotations

import asyncio
import wave
from pathlib import Path

import edge_tts
import numpy as np

from .config import get_timeline
from .media import probe_duration, require_binary, run


def _write_pcm16_wav(output: Path, sample_rate: int, samples: np.ndarray) -> None:
    channels = 1 if samples.ndim == 1 else samples.shape[1]
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(output), "wb") as destination:
        destination.setnchannels(channels)
        destination.setsampwidth(2)
        destination.setframerate(sample_rate)
        destination.writeframes(pcm.tobytes())


def _atempo_chain(speed: float) -> str:
    speed = max(0.25, speed)
    filters: list[str] = []
    while speed > 2.0:
        filters.append("atempo=2.0")
        speed /= 2.0
    while speed < 0.5:
        filters.append("atempo=0.5")
        speed /= 0.5
    filters.append(f"atempo={speed:.6f}")
    return ",".join(filters)


async def synthesize_narration(config: dict, output: Path) -> Path:
    ffmpeg = require_binary("ffmpeg")
    timeline = get_timeline(config)
    root = Path(config["_root"])
    work = root / "cache" / "narration"
    work.mkdir(parents=True, exist_ok=True)
    audio_config = config["audio"]
    speech_budget = timeline.scene_seconds - 0.12
    segments: list[Path] = []

    for index, scene in enumerate(config["scenes"], start=1):
        raw = work / f"{index:02d}_raw.mp3"
        fitted = work / f"{index:02d}.wav"
        print(f"Narration {index:02d}/15: {scene['narration']}")
        communicate = edge_tts.Communicate(
            text=scene["narration"],
            voice=audio_config["voice"],
            rate=audio_config["rate"],
            pitch=audio_config["pitch"],
        )
        await communicate.save(str(raw))
        source_duration = probe_duration(raw)
        speed = source_duration / speech_budget
        filters = (
            f"{_atempo_chain(speed)},"
            f"apad=pad_dur={timeline.scene_seconds:.3f},"
            f"atrim=duration={timeline.scene_seconds:.3f},"
            "asetpts=N/SR/TB"
        )
        run(
            [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(raw),
                "-af",
                filters,
                "-ar",
                "48000",
                "-ac",
                "1",
                str(fitted),
            ]
        )
        segments.append(fitted)

    output.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output), "wb") as destination:
        destination.setnchannels(1)
        destination.setsampwidth(2)
        destination.setframerate(48_000)
        for segment in segments:
            with wave.open(str(segment), "rb") as source:
                if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, 48_000):
                    raise RuntimeError(f"Unexpected WAV format: {segment}")
                destination.writeframes(source.readframes(source.getnframes()))
    write_srt(config, root / "output" / "captions.srt")
    return output


def write_srt(config: dict, output: Path) -> None:
    timeline = get_timeline(config)

    def stamp(seconds: float) -> str:
        milliseconds = round(seconds * 1000)
        hours, milliseconds = divmod(milliseconds, 3_600_000)
        minutes, milliseconds = divmod(milliseconds, 60_000)
        secs, milliseconds = divmod(milliseconds, 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"

    blocks = []
    for index, scene in enumerate(config["scenes"], start=1):
        start = (index - 1) * timeline.scene_seconds
        end = index * timeline.scene_seconds - 0.12
        blocks.append(
            f"{index}\n{stamp(start)} --> {stamp(end)}\n{scene['caption']}\n"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(blocks), encoding="utf-8")


def create_ambience(config: dict, output: Path) -> Path:
    timeline = get_timeline(config)
    sample_rate = 48_000
    samples = round(timeline.duration * sample_rate)
    time = np.arange(samples, dtype=np.float64) / sample_rate
    rng = np.random.default_rng(int(config["project"]["seed"]))

    drone = (
        0.14 * np.sin(2 * np.pi * 43.0 * time)
        + 0.08 * np.sin(2 * np.pi * 64.5 * time + 0.4)
        + 0.035 * np.sin(2 * np.pi * (112.0 + 7.0 * np.sin(time * 0.17)) * time)
    )
    noise = rng.normal(0.0, 1.0, samples)
    spectrum = np.fft.rfft(noise)
    frequencies = np.fft.rfftfreq(samples, d=1.0 / sample_rate)
    spectrum /= np.sqrt(np.maximum(frequencies, 0.25))
    texture = np.fft.irfft(spectrum, n=samples)
    texture /= max(np.max(np.abs(texture)), 1e-6)
    bed = drone + 0.065 * texture

    for boundary in np.arange(2.0, timeline.duration, timeline.scene_seconds):
        start = max(0, round((boundary - 0.24) * sample_rate))
        end = min(samples, round((boundary + 0.18) * sample_rate))
        local = np.arange(end - start) / sample_rate
        envelope = np.sin(np.linspace(0, np.pi, end - start)) ** 2
        whoosh = rng.normal(0.0, 1.0, end - start)
        whoosh = np.diff(whoosh, prepend=whoosh[0])
        whoosh /= max(np.max(np.abs(whoosh)), 1e-6)
        impact = np.sin(2 * np.pi * (84.0 * np.exp(-local * 5.5)) * local)
        bed[start:end] += envelope * (0.12 * whoosh + 0.10 * impact)

    # A restrained high chime on the reveal and final unresolved beat.
    for start_seconds in (4.05, 20.05, 28.1):
        start = round(start_seconds * sample_rate)
        length = min(round(1.4 * sample_rate), samples - start)
        local = np.arange(length) / sample_rate
        chime = np.sin(2 * np.pi * 740.0 * local) * np.exp(-local * 3.5)
        bed[start : start + length] += 0.075 * chime

    fade = round(0.35 * sample_rate)
    bed[:fade] *= np.linspace(0, 1, fade)
    bed[-fade:] *= np.linspace(1, 0, fade)
    peak = max(np.max(np.abs(bed)), 1e-6)
    bed = np.clip(bed / peak * 0.88, -1.0, 1.0)
    stereo = np.column_stack((bed, np.roll(bed, 31)))
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_pcm16_wav(output, sample_rate, stereo)
    return output
