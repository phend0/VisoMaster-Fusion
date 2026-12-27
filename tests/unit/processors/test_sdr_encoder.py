"""Recording must work with whichever HEVC encoder the machine has."""

import json
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from app.processors.utils import platform_support
from app.processors.video_utils import video_encoding


@pytest.fixture
def pick_encoder(monkeypatch):
    def pick(*, macos, apple_silicon=False, cuda=False, listing=""):
        monkeypatch.setattr(platform_support, "IS_MACOS", macos)
        monkeypatch.setattr(
            platform_support, "has_neural_engine", lambda: apple_silicon
        )
        monkeypatch.setattr(platform_support, "has_cuda", lambda: cuda)
        monkeypatch.setattr(
            platform_support.subprocess,
            "run",
            lambda *a, **k: SimpleNamespace(stdout=listing),
        )
        return platform_support.sdr_hevc_encoder.__wrapped__()

    return pick


def test_encoder_choice(pick_encoder):
    vt = " V....D hevc_videotoolbox VideoToolbox H.265 Encoder"
    assert pick_encoder(macos=False, cuda=True) == "hevc_nvenc"
    assert pick_encoder(macos=False) == "libx265"
    assert pick_encoder(macos=True, listing=vt) == "libx265"
    assert pick_encoder(macos=True, apple_silicon=True) == "libx265"
    assert (
        pick_encoder(macos=True, apple_silicon=True, listing=vt) == "hevc_videotoolbox"
    )


def test_videotoolbox_quality_scale_is_inverted_and_bounded(monkeypatch):
    monkeypatch.setattr(
        platform_support, "sdr_hevc_encoder", lambda: "hevc_videotoolbox"
    )

    def quality(value):
        args = video_encoding.sdr_video_args({}, value)
        return int(args[args.index("-q:v") + 1])

    assert 100 >= quality(0) > quality(18) > quality(51) >= 1


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_recording_produces_a_playable_file(tmp_path):
    """Runs the real encoder this machine selects."""
    if platform_support.sdr_hevc_encoder() == "hevc_nvenc":
        pytest.skip("needs an NVENC capable GPU, not just CUDA")
    output = tmp_path / "out.mp4"
    encoder = video_encoding.FFmpegEncoder()
    assert encoder.start_process(str(output), 320, 240, 30.0, {})
    for i in range(10):
        assert encoder.write_frame(np.full((240, 320, 3), i * 20, np.uint8))
    encoder.close_process()

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json"]
        + [str(output)],
        capture_output=True,
        text=True,
        check=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    assert stream["codec_name"] == "hevc"
    assert stream["codec_tag_string"] == "hvc1"
    assert "10" in stream["pix_fmt"]
    assert int(stream["nb_read_frames"]) == 10
