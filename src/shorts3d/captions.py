from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont


def resolve_font(configured: str) -> str:
    if configured and Path(configured).exists():
        return configured
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return candidate
    try:
        result = subprocess.run(
            ["fc-match", "-f", "%{file}", "DejaVu Sans:style=Bold"],
            check=True,
            capture_output=True,
            text=True,
        )
        if result.stdout.strip():
            return result.stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass
    raise RuntimeError("No bold TrueType font found; set captions.font in project.yaml")


class CaptionRenderer:
    def __init__(self, config: dict, canvas_width: int, canvas_height: int):
        self.enabled = bool(config.get("enabled", True))
        self.canvas_width = canvas_width
        self.canvas_height = canvas_height
        self.max_width = int(config["max_width"])
        self.bottom_margin = int(config["bottom_margin"])
        self.font_path = resolve_font(str(config.get("font", "")))
        self.font_size = int(config["font_size"])
        self.text_color = ImageColor.getrgb(config["text_color"])
        self.highlight_color = ImageColor.getrgb(config["highlight_color"])
        self.stroke_color = ImageColor.getrgb(config["stroke_color"])
        self.stroke_width = int(config["stroke_width"])

    def draw(self, frame: np.ndarray, text: str, highlight: str, progress: float) -> np.ndarray:
        if not self.enabled or progress < 0.06 or progress > 0.88:
            return frame
        pop = min(1.0, (progress - 0.06) / 0.10)
        font_size = max(16, round(self.font_size * (0.88 + 0.12 * pop)))
        font = ImageFont.truetype(self.font_path, font_size)
        image = Image.fromarray(frame)
        draw = ImageDraw.Draw(image)
        lines = self._wrap(draw, text, font)
        line_height = round(font_size * 1.14)
        block_height = line_height * len(lines)
        start_y = self.canvas_height - self.bottom_margin - block_height
        highlight_words = set(highlight.upper().split())

        for line_index, words in enumerate(lines):
            widths = [draw.textlength(word, font=font) for word in words]
            space = draw.textlength(" ", font=font)
            total = sum(widths) + space * (len(words) - 1)
            x = (self.canvas_width - total) / 2
            y = start_y + line_index * line_height
            for word, word_width in zip(words, widths):
                color = self.highlight_color if word.strip(".,!?/").upper() in highlight_words else self.text_color
                draw.text(
                    (x, y),
                    word,
                    font=font,
                    fill=color,
                    stroke_width=self.stroke_width,
                    stroke_fill=self.stroke_color,
                )
                x += word_width + space
        return np.asarray(image)

    def _wrap(self, draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> list[list[str]]:
        words = text.split()
        lines: list[list[str]] = [[]]
        for word in words:
            trial = " ".join(lines[-1] + [word])
            if lines[-1] and draw.textlength(trial, font=font) > self.max_width:
                lines.append([word])
            else:
                lines[-1].append(word)
        return lines
