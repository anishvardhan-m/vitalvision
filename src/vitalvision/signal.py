"""Resampling, filtering, FFT-based BPM estimation and signal quality for rPPG."""

from __future__ import annotations

import numpy as np
from scipy import signal as sp_signal

RESAMPLE_HZ = 30.0

# The band is a prior on who is being measured, not a property of the signal.
# 42-180 covers almost everyone but lets slow 1/f drift (lighting, motion) win
# the FFT peak just above the low edge when the pulse is weak. 55-150 fixed
# that on real recordings (resting rates 76-88) but cannot report rates below
# 55, e.g. athletes. See scripts/band_sensitivity.py and KNOWN_LIMITATIONS.md.
BAND_LOW_BPM = 55.0
BAND_HIGH_BPM = 150.0
FILTER_ORDER = 3

# Zero-padding interpolates the spectrum so the peak is located to ~0.4 BPM
# instead of the raw bin width (6 BPM for a 10 s window at 30 Hz). It does not
# add resolving power between two close peaks.
MIN_FFT_LEN = 4096

SNR_HALF_WIDTH_BPM = 6.0  # +/- 0.1 Hz around the fundamental and 2nd harmonic


def resample_uniform(
    timestamps_s: np.ndarray, values: np.ndarray, hz: float = RESAMPLE_HZ
) -> np.ndarray:
    """Linearly interpolate an irregularly-sampled signal onto a uniform time grid."""
    uniform_t = np.arange(timestamps_s[0], timestamps_s[-1], 1.0 / hz)
    return np.interp(uniform_t, timestamps_s, values)


def detrend(values: np.ndarray) -> np.ndarray:
    """Remove the linear trend (slow lighting drift) from a signal."""
    return sp_signal.detrend(values, type="linear")


def bandpass_filter(
    values: np.ndarray,
    fs_hz: float = RESAMPLE_HZ,
    low_bpm: float = BAND_LOW_BPM,
    high_bpm: float = BAND_HIGH_BPM,
) -> np.ndarray:
    """Zero-phase Butterworth band-pass filter over the heart-rate band."""
    nyquist = fs_hz / 2.0
    low = (low_bpm / 60.0) / nyquist
    high = (high_bpm / 60.0) / nyquist
    b, a = sp_signal.butter(FILTER_ORDER, [low, high], btype="band")
    return sp_signal.filtfilt(b, a, values)


def power_spectrum(pulse: np.ndarray, fs_hz: float = RESAMPLE_HZ) -> tuple[np.ndarray, np.ndarray]:
    """Return (bpm_axis, power) of a Hann-windowed, zero-padded pulse signal."""
    windowed = pulse * np.hanning(len(pulse))
    n_fft = max(MIN_FFT_LEN, len(windowed))
    power = np.abs(np.fft.rfft(windowed, n_fft)) ** 2
    bpm_axis = np.fft.rfftfreq(n_fft, d=1.0 / fs_hz) * 60.0
    return bpm_axis, power


def bpm_from_pulse(
    pulse: np.ndarray,
    fs_hz: float = RESAMPLE_HZ,
    low_bpm: float = BAND_LOW_BPM,
    high_bpm: float = BAND_HIGH_BPM,
) -> float | None:
    """Return the dominant frequency of a (band-passed) pulse signal, as BPM.

    Returns None if no frequency bin falls inside the heart-rate band.
    """
    bpm_axis, power = power_spectrum(pulse, fs_hz)
    band = (bpm_axis >= low_bpm) & (bpm_axis <= high_bpm)
    if not np.any(band):
        return None
    return float(bpm_axis[band][np.argmax(power[band])])


def snr_db(
    pulse: np.ndarray,
    hr_bpm: float,
    fs_hz: float = RESAMPLE_HZ,
    low_bpm: float = BAND_LOW_BPM,
    high_bpm: float = BAND_HIGH_BPM,
) -> float:
    """Signal-to-noise ratio of a pulse signal around a heart rate (de Haan & Jeanne, 2013).

    Power within +/- SNR_HALF_WIDTH_BPM of hr_bpm and of its 2nd harmonic (when
    that falls inside the band), over the remaining in-band power, in dB. Pass
    the ground-truth rate for the standard evaluation metric, or the estimated
    rate for a self-referenced quality score (how much the chosen peak
    dominates, not whether it is right).
    """
    bpm_axis, power = power_spectrum(pulse, fs_hz)
    band = (bpm_axis >= low_bpm) & (bpm_axis <= high_bpm)
    near_fundamental = np.abs(bpm_axis - hr_bpm) <= SNR_HALF_WIDTH_BPM
    near_harmonic = np.abs(bpm_axis - 2 * hr_bpm) <= SNR_HALF_WIDTH_BPM
    signal_mask = band & (near_fundamental | near_harmonic)
    noise_mask = band & ~signal_mask
    signal_power = power[signal_mask].sum()
    noise_power = power[noise_mask].sum()
    if signal_power == 0.0 or noise_power == 0.0:
        return float("-inf") if signal_power == 0.0 else float("inf")
    return float(10.0 * np.log10(signal_power / noise_power))
