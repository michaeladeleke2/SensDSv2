"""
The Test tab's "Previous radar chirp (0.2 ms)": the radar settings, the speed
range that goes with them, and the Collect bookkeeping (core/radar.py).
"""

import json
import os

import numpy as np
import pytest

from core import radar as R


@pytest.fixture(autouse=True)
def _current_chirp():
    R.set_radar_chirp("current")
    yield
    R.set_radar_chirp("current")


def _fields(cfg):
    return {
        "frame_repetition_time_s": cfg.frame_repetition_time_s,
        "chirp_repetition_time_s": cfg.chirp_repetition_time_s,
        "num_chirps": cfg.num_chirps,
        "start_frequency_Hz": cfg.chirp.start_frequency_Hz,
        "end_frequency_Hz": cfg.chirp.end_frequency_Hz,
        "sample_rate_Hz": cfg.chirp.sample_rate_Hz,
        "num_samples": cfg.chirp.num_samples,
        "rx_mask": cfg.chirp.rx_mask,
        "tx_mask": cfg.chirp.tx_mask,
        "tx_power_level": cfg.chirp.tx_power_level,
        "lp_cutoff_Hz": cfg.chirp.lp_cutoff_Hz,
        "hp_cutoff_Hz": cfg.chirp.hp_cutoff_Hz,
        "if_gain_dB": cfg.chirp.if_gain_dB,
    }


def test_previous_config_is_the_one_before_the_change_note():
    pytest.importorskip("ifxradarsdk")
    cur = _fields(R.build_config())
    prev = _fields(R.build_config("previous"))
    # core/radar.py as it was before 418a1ae (the change note)
    assert prev["chirp_repetition_time_s"] == pytest.approx(0.0002)
    assert prev["sample_rate_Hz"] == pytest.approx(2e6)
    assert prev["hp_cutoff_Hz"] == 80000
    assert cur["chirp_repetition_time_s"] == pytest.approx(0.0003)
    assert cur["sample_rate_Hz"] == pytest.approx(1e6)
    assert cur["hp_cutoff_Hz"] == 20000
    differ = {k for k in cur if cur[k] != prev[k]}
    assert differ == {"chirp_repetition_time_s", "sample_rate_Hz", "hp_cutoff_Hz",
                      "frame_repetition_time_s"}
    # A frame lasts its chirps: num_chirps x chirp (checked on the radar: 26.07
    # and 39.08 frames per second, the SDK accepts both exactly)
    assert cur["frame_repetition_time_s"] == pytest.approx(0.0384)
    assert prev["frame_repetition_time_s"] == pytest.approx(0.0256)


def test_frame_time_and_frames_per_sample():
    assert R.frame_time_for(0.0003) == 0.0384
    assert R.frame_time_for(0.0002) == 0.0256
    assert R.current_frame_s() == 0.0384
    R.set_radar_chirp("previous")
    assert R.current_frame_s() == 0.0256
    assert R.frames_for(3.0) == 52                  # does not change with the chirp


def test_max_speed_for_chirp():
    assert R.max_speed_for(0.0003) == pytest.approx(4.112380411522634)
    assert R.max_speed_for(0.0002) == pytest.approx(6.168570617283951)
    assert R.max_speed_for(None) == pytest.approx(4.112380411522634)
    assert R.current_max_speed() == pytest.approx(4.112380411522634)


def test_set_radar_chirp_tells_listeners_once():
    seen = []
    R.on_radar_chirp_change(seen.append)
    try:
        R.set_radar_chirp("previous")
        R.set_radar_chirp("previous")
        assert seen == ["previous"]
        assert R.radar_chirp() == "previous"
        assert R.running_chirp_s() == pytest.approx(0.0002)
        assert R.current_max_speed() == pytest.approx(6.168570617283951)
        R.set_radar_chirp("current")
        assert seen == ["previous", "current"]
    finally:
        R._listeners.remove(seen.append)


def test_collect_records_and_checks_the_chirp(tmp_path):
    from core.processing import METHOD_INFINEON
    from ui.collect_tab import capture_mismatch, write_capture_info
    folder = str(tmp_path)
    open(os.path.join(folder, "sample_001.npy"), "wb").close()
    write_capture_info(folder, METHOD_INFINEON, True)
    with open(os.path.join(folder, "capture_info.json")) as f:
        info = json.load(f)
    assert info["chirp_repetition_time_s"] == pytest.approx(0.0003)
    assert info["frame_repetition_time_s"] == 0.0384
    from core.physical_features import frame_for_folder
    assert frame_for_folder(folder) == 0.0384
    os.remove(os.path.join(folder, "capture_info.json"))
    assert frame_for_folder(folder) == 0.1          # recorded before the rule
    write_capture_info(folder, METHOD_INFINEON, True)
    assert capture_mismatch(folder, METHOD_INFINEON, True) == ""
    R.set_radar_chirp("previous")
    msg = capture_mismatch(folder, METHOD_INFINEON, True)
    assert "0.3 ms chirp" in msg and "0.2 ms chirp now" in msg


def test_previous_picture_needs_no_stretch_on_the_previous_chirp():
    from PIL import Image  # noqa: F401
    from core.previous_picture import previous_image, speed_ratio
    from ui.test_tab import _frames_to_pil
    rng = np.random.default_rng(0)
    frames = [(rng.standard_normal((3, 128, 256)) * 0.01).astype(np.float32)
              for _ in range(20)]
    stack = np.stack(frames)
    assert speed_ratio(0.0002) == 1
    a = np.asarray(_frames_to_pil(frames, True, 20, 0.0002))
    b = np.asarray(previous_image(stack, 1))
    assert np.array_equal(a, b)
    c = np.asarray(_frames_to_pil(frames, True, 20, 0.0003))
    assert np.array_equal(c, np.asarray(previous_image(stack, 1.5)))
