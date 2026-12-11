"""Synthetic study: how the heart-rate search band trades accuracy against coverage.

Usage:  python scripts/band_sensitivity.py [--seeds 30]

Each synthetic clip is 40 s at 30 Hz: a weak pulse (with a 2nd harmonic, like
a real PPG waveform), a random-walk drift standing in for slow lighting and
motion changes, and white sensor noise. The drift is applied to the green
channel and estimated with the green method, i.e. the worst case where
nothing cancels it. Reports mean absolute error and the share of clips
within 5 BPM, per band, per true heart rate and drift strength.
"""

import argparse

import numpy as np

from vitalvision.methods import green
from vitalvision.signal import RESAMPLE_HZ, bpm_from_pulse

DURATION_S = 40.0
PULSE_AMPLITUDE = 0.25  # grey levels; real forehead ROI pulses are a fraction of a level
HARMONIC_AMPLITUDE = 0.08
NOISE_STD = 0.2
BANDS = {"42-180": (42.0, 180.0), "55-150": (55.0, 150.0)}
TRUE_BPMS = (48, 62, 76, 88, 110)
DRIFT_STEPS = (0.15, 0.3, 0.5)


def synthetic_clip(true_bpm: float, drift_step: float, seed: int) -> np.ndarray:
    """Return an (N, 3) RGB trace whose green channel carries pulse + drift + noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, DURATION_S, 1.0 / RESAMPLE_HZ)
    f = true_bpm / 60.0
    pulse = PULSE_AMPLITUDE * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    pulse += HARMONIC_AMPLITUDE * np.sin(2 * np.pi * 2 * f * t)
    drift = np.cumsum(rng.standard_normal(len(t))) * drift_step
    g = 120 + pulse + drift + NOISE_STD * rng.standard_normal(len(t))
    return np.column_stack([np.full_like(g, 150.0), g, np.full_like(g, 100.0)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=30, help="clips per cell")
    args = parser.parse_args()

    print(f"mean abs error (BPM) / % within 5 BPM, {args.seeds} clips per cell\n")
    print(f"{'drift':>6} {'true':>5}  " + "  ".join(f"{name:>14}" for name in BANDS))
    for drift_step in DRIFT_STEPS:
        for true_bpm in TRUE_BPMS:
            cells = []
            for low, high in BANDS.values():
                errors = []
                for seed in range(args.seeds):
                    rgb = synthetic_clip(true_bpm, drift_step, seed)
                    bpm = bpm_from_pulse(green(rgb, RESAMPLE_HZ, low, high), RESAMPLE_HZ, low, high)
                    errors.append(abs(bpm - true_bpm))
                errors = np.array(errors)
                cells.append(f"{errors.mean():6.1f} / {np.mean(errors <= 5) * 100:3.0f}%")
            print(f"{drift_step:>6} {true_bpm:>5}  " + "  ".join(f"{c:>14}" for c in cells))
        print()


if __name__ == "__main__":
    main()
