import numpy as np
import pytest

from vitalvision.methods import METHODS
from vitalvision.signal import bpm_from_pulse

FS_HZ = 30.0


def _synthetic_rgb(true_bpm: float, duration_s: float = 20.0) -> np.ndarray:
    """A plausible pulsatile RGB trace: green most sensitive, blue least, plus noise."""
    t = np.arange(0, duration_s, 1.0 / FS_HZ)
    pulse = np.sin(2 * np.pi * (true_bpm / 60.0) * t)
    rng = np.random.default_rng(0)
    r = 150 + 1.0 * pulse + 0.3 * rng.standard_normal(len(t))
    g = 120 + 2.0 * pulse + 0.3 * rng.standard_normal(len(t))
    b = 100 + 0.5 * pulse + 0.3 * rng.standard_normal(len(t))
    return np.column_stack([r, g, b])


@pytest.mark.parametrize("method_name", list(METHODS))
@pytest.mark.parametrize("true_bpm", [60.0, 90.0, 130.0])
def test_each_method_recovers_known_bpm(method_name, true_bpm):
    pulse = METHODS[method_name](_synthetic_rgb(true_bpm), FS_HZ)

    assert bpm_from_pulse(pulse, FS_HZ) == pytest.approx(true_bpm, abs=2.0)


@pytest.mark.parametrize("method_name", list(METHODS))
def test_each_method_honours_a_custom_band(method_name):
    pulse = METHODS[method_name](_synthetic_rgb(48.0, duration_s=30.0), FS_HZ, 42.0, 180.0)

    assert bpm_from_pulse(pulse, FS_HZ, 42.0, 180.0) == pytest.approx(48.0, abs=2.0)


@pytest.mark.parametrize("method_name", ["chrom", "pos"])
def test_chrominance_methods_cancel_common_mode_illumination_flicker(method_name):
    # A brightness change that scales all three channels equally is not a pulse.
    # CHROM and POS work on channel ratios, so they should ignore it where
    # the green channel alone cannot.
    t = np.arange(0, 20.0, 1.0 / FS_HZ)
    rng = np.random.default_rng(0)
    flicker = 1.0 + 0.02 * np.sin(2 * np.pi * (110.0 / 60.0) * t)  # strong, at 110 BPM
    pulse = np.sin(2 * np.pi * (70.0 / 60.0) * t)  # weak, at 70 BPM
    rgb = np.column_stack(
        [
            (150 + 0.3 * pulse) * flicker + 0.05 * rng.standard_normal(len(t)),
            (120 + 0.6 * pulse) * flicker + 0.05 * rng.standard_normal(len(t)),
            (100 + 0.1 * pulse) * flicker + 0.05 * rng.standard_normal(len(t)),
        ]
    )

    green_bpm = bpm_from_pulse(METHODS["green"](rgb, FS_HZ), FS_HZ)
    method_bpm = bpm_from_pulse(METHODS[method_name](rgb, FS_HZ), FS_HZ)

    assert green_bpm == pytest.approx(110.0, abs=2.0)
    assert method_bpm == pytest.approx(70.0, abs=2.0)
