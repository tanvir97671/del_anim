import tomllib
from pathlib import Path

import numpy as np

from shorts3d.cli import media_ready
from shorts3d.config import get_timeline, load_config
from shorts3d.diffusion import ContinuousBridgeGenerator
from shorts3d.pipeline import _sample_clip, _validate_bridge_chain


ROOT = Path(__file__).resolve().parents[1]


def test_timeline_is_exactly_thirty_seconds() -> None:
    config = load_config(ROOT / "project.yaml")
    timeline = get_timeline(config)
    assert timeline.total_frames == 900
    assert timeline.duration == 30.0
    assert (timeline.width, timeline.height) == (1080, 1920)
    assert config["render"]["backend"] == "diffusion_ltx_bridge"
    assert config["diffusion"]["num_frames"] / config["diffusion"]["source_fps"] == 2.0


def test_story_has_fifteen_unique_images() -> None:
    config = load_config(ROOT / "project.yaml")
    images = [scene["image"] for scene in config["scenes"]]
    assert len(images) == 15
    assert len(set(images)) == 15


def test_bridge_locks_shared_keyframe_pixels() -> None:
    start = np.zeros((8, 8, 3), dtype=np.uint8)
    end = np.full((8, 8, 3), 200, dtype=np.uint8)
    generated = [np.full((8, 8, 3), 100, dtype=np.uint8) for _ in range(9)]
    locked = ContinuousBridgeGenerator._lock_endpoints(generated, start, end)
    np.testing.assert_array_equal(locked[0], start)
    np.testing.assert_array_equal(locked[-1], end)


def test_lightning_dependencies_do_not_select_numpy_two() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = pyproject["project"]["dependencies"]
    assert "diffusers==0.35.2" in dependencies
    assert "sentencepiece>=0.2,<1" in dependencies
    assert "numpy==1.26.4; python_version < '3.13'" in dependencies
    assert "opencv-python-headless==4.10.0.84" in dependencies
    assert "urllib3>=1.26,<=2.5.0" in dependencies
    assert not any(dependency.startswith("scipy") for dependency in dependencies)


def test_missing_media_is_not_resumable() -> None:
    assert not media_ready(ROOT / "definitely-missing-test-media.mp4")


def test_diffusion_temporal_sampling_preserves_endpoints() -> None:
    first = np.zeros((4, 4, 3), dtype=np.uint8)
    last = np.full((4, 4, 3), 200, dtype=np.uint8)
    np.testing.assert_array_equal(_sample_clip([first, last], 0.0), first)
    np.testing.assert_array_equal(_sample_clip([first, last], 1.0), last)
    np.testing.assert_array_equal(_sample_clip([first, last], 0.5), np.full_like(first, 100))


def test_bridge_chain_accepts_shared_endpoints() -> None:
    black = np.zeros((4, 4, 3), dtype=np.uint8)
    white = np.full((4, 4, 3), 255, dtype=np.uint8)
    _validate_bridge_chain([[black, white], [white, black]], threshold=0.0)
