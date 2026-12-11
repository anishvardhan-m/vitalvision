import numpy as np
import pytest

from vitalvision.signal import (
    BAND_LOW_BPM,
    bandpass_filter,
    bpm_from_pulse,
    detrend,
    resample_uniform,
    snr_db,
)

FS_HZ = 30.0


def _sine(bpm: float, duration_s: float, amplitude: float = 1.0, noise: float = 0.05, seed=0):
    t = np.arange(0, duration_s, 1.0 / FS_HZ)
    rng = np.random.default_rng(seed)
    return amplitude * np.sin(2 * np.pi * bpm / 60.0 * t) + noise * rng.standard_normal(len(t))


def test_resample_uniform_produces_evenly_spaced_grid():
    timestamps = np.array([0.0, 0.31, 0.62, 1.0, 1.5])
    values = np.array([1.0, 2.0, 1.0, 2.0, 1.0])

    resampled = resample_uniform(timestamps, values, hz=10.0)

    assert len(resampled) == pytest.approx(15, abs=1)
    assert resampled.min() >= values.min() - 1e-6
    assert resampled.max() <= values.max() + 1e-6


def test_detrend_removes_linear_drift():
    t = np.linspace(0, 10, 300)
    drifting = 5.0 * t + np.sin(2 * np.pi * 1.2 * t)

    slope = np.polyfit(t, detrend(drifting), 1)[0]

    assert abs(slope) < 0.05


@pytest.mark.parametrize("true_bpm", [60.0, 72.0, 110.0, 140.0])
def test_bandpass_and_fft_recover_known_bpm(true_bpm):
    filtered = bandpass_filter(_sine(true_bpm, 20.0), FS_HZ)

    assert bpm_from_pulse(filtered, FS_HZ) == pytest.approx(true_bpm, abs=1.0)


def test_zero_padding_locates_peak_between_raw_fft_bins():
    # A 10 s window at 30 Hz has raw bins every 6 BPM (72, 78, ...); 75 falls between them.
    filtered = bandpass_filter(_sine(75.0, 10.0, noise=0.0), FS_HZ)

    assert bpm_from_pulse(filtered, FS_HZ) == pytest.approx(75.0, abs=1.0)


def test_default_band_cannot_report_rates_below_its_floor():
    pulse = _sine(48.0, 30.0)

    narrow = bpm_from_pulse(bandpass_filter(pulse, FS_HZ), FS_HZ)
    wide = bpm_from_pulse(bandpass_filter(pulse, FS_HZ, 42.0, 180.0), FS_HZ, 42.0, 180.0)

    assert narrow >= BAND_LOW_BPM
    assert wide == pytest.approx(48.0, abs=1.0)


def test_bpm_from_pulse_returns_none_when_no_bin_falls_in_band():
    # Too few samples at too low a rate: every FFT bin lands below the band.
    assert bpm_from_pulse(np.array([1.0, -1.0, 1.0, -1.0]), fs_hz=0.5) is None


def test_snr_is_high_for_a_clean_pulse_and_low_for_noise():
    clean = bandpass_filter(_sine(72.0, 20.0, noise=0.01), FS_HZ)
    rng = np.random.default_rng(1)
    noise_only = bandpass_filter(rng.standard_normal(600), FS_HZ)

    assert snr_db(clean, 72.0, FS_HZ) > 10.0
    assert snr_db(noise_only, 72.0, FS_HZ) < 0.0


def test_snr_drops_when_measured_at_the_wrong_rate():
    pulse = bandpass_filter(_sine(72.0, 20.0, noise=0.2), FS_HZ)

    assert snr_db(pulse, 72.0, FS_HZ) > snr_db(pulse, 110.0, FS_HZ)


def test_snr_increases_with_pulse_strength():
    weak = bandpass_filter(_sine(80.0, 20.0, amplitude=0.1, noise=0.5), FS_HZ)
    strong = bandpass_filter(_sine(80.0, 20.0, amplitude=1.0, noise=0.5), FS_HZ)

    assert snr_db(strong, 80.0, FS_HZ) > snr_db(weak, 80.0, FS_HZ)
