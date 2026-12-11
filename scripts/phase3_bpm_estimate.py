"""Phase 3: offline BPM estimation from a Phase 2 signal CSV.

Usage:  python scripts/phase3_bpm_estimate.py data/raw/signal_<id>.csv [--plot] [--band LOW HIGH]

Pipeline: resample the (possibly irregular) frame timestamps to a uniform
rate, detrend, band-pass filter to the heart-rate band, then take the
dominant frequency of the zero-padded FFT as the BPM.
"""

import argparse
from pathlib import Path

import numpy as np

from vitalvision.io import load_signal
from vitalvision.signal import (
    BAND_HIGH_BPM,
    BAND_LOW_BPM,
    RESAMPLE_HZ,
    bandpass_filter,
    bpm_from_pulse,
    detrend,
    power_spectrum,
    resample_uniform,
    snr_db,
)


def plot_pipeline(
    raw: np.ndarray, filtered: np.ndarray, bpm: float, low_bpm: float, high_bpm: float
) -> None:
    """Show the raw vs. filtered signal and its spectrum, with the BPM peak marked."""
    import matplotlib.pyplot as plt

    bpm_axis, power = power_spectrum(filtered, RESAMPLE_HZ)

    fig, (ax_signal, ax_spectrum) = plt.subplots(2, 1, figsize=(9, 6))
    ax_signal.plot(raw, label="raw (detrended) green channel", alpha=0.5)
    ax_signal.plot(filtered, label="band-passed", linewidth=2)
    ax_signal.set_xlabel("sample")
    ax_signal.legend()

    ax_spectrum.plot(bpm_axis, power)
    ax_spectrum.axvspan(low_bpm, high_bpm, color="grey", alpha=0.1, label="search band")
    ax_spectrum.axvline(bpm, color="red", linestyle="--", label=f"peak = {bpm:.1f} BPM")
    ax_spectrum.set_xlim(0, high_bpm + 60)
    ax_spectrum.set_xlabel("BPM")
    ax_spectrum.set_ylabel("power")
    ax_spectrum.legend()

    fig.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, help="Phase 2 signal CSV")
    parser.add_argument("--plot", action="store_true", help="show the signal/spectrum plot")
    parser.add_argument(
        "--band",
        type=float,
        nargs=2,
        metavar=("LOW", "HIGH"),
        default=(BAND_LOW_BPM, BAND_HIGH_BPM),
        help="heart-rate search band in BPM (default: %(default)s)",
    )
    args = parser.parse_args()
    low_bpm, high_bpm = args.band

    df = load_signal(args.csv_path)
    timestamps_s = df["timestamp_s"].to_numpy()
    green = df["mean_g"].to_numpy()

    uniform_green = resample_uniform(timestamps_s, green, RESAMPLE_HZ)
    detrended = detrend(uniform_green)
    filtered = bandpass_filter(detrended, RESAMPLE_HZ, low_bpm, high_bpm)
    bpm = bpm_from_pulse(filtered, RESAMPLE_HZ, low_bpm, high_bpm)

    print(f"Duration:      {timestamps_s[-1] - timestamps_s[0]:.1f} s")
    print(f"Resampled to:  {RESAMPLE_HZ:.0f} Hz ({len(uniform_green)} samples)")
    print(f"Search band:   {low_bpm:.0f}-{high_bpm:.0f} BPM")
    if bpm is None:
        print("Estimated BPM: could not detect a peak")
        return
    snr = snr_db(filtered, bpm, RESAMPLE_HZ, low_bpm, high_bpm)
    print(f"Estimated BPM: {bpm:.1f}  (peak SNR {snr:.1f} dB)")

    if args.plot:
        plot_pipeline(detrended, filtered, bpm, low_bpm, high_bpm)


if __name__ == "__main__":
    main()
