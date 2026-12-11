"""Phase 5: compare Green / CHROM / POS rPPG methods against ground truth.

Single clip:
    python scripts/phase5_evaluate.py data/raw/signal_<id>.csv
    python scripts/phase5_evaluate.py data/raw/signal_<id>.csv --ground-truth data/raw/gt_<id>.csv

Every clip that has a ground truth (signal_<id>.csv paired with gt_<id>.csv):
    python scripts/phase5_evaluate.py --all [--data-dir data/raw] [--out-dir results]

A signal CSV is a Phase 2 recording (timestamp_s, mean_r, mean_g, mean_b). A
ground-truth CSV is a pulse-oximeter or manual-count log (timestamp_s, bpm);
its mean BPM over the clip is the reference. SNR is reported against the
ground-truth rate (de Haan & Jeanne, 2013). "ensemble" is the mean of the
three methods' estimates.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from vitalvision.evaluate import summarize
from vitalvision.io import load_ground_truth, load_signal
from vitalvision.methods import METHODS
from vitalvision.signal import (
    BAND_HIGH_BPM,
    BAND_LOW_BPM,
    RESAMPLE_HZ,
    bpm_from_pulse,
    resample_uniform,
    snr_db,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
ENSEMBLE = "ensemble"


def analyze_clip(
    df: pd.DataFrame, low_bpm: float, high_bpm: float
) -> dict[str, tuple[float, np.ndarray]]:
    """Run every method on one recording; return {method: (bpm, pulse)}."""
    timestamps_s = df["timestamp_s"].to_numpy()
    raw_rgb = df[["mean_r", "mean_g", "mean_b"]].to_numpy()
    uniform_rgb = np.column_stack(
        [resample_uniform(timestamps_s, raw_rgb[:, i], RESAMPLE_HZ) for i in range(3)]
    )
    results = {}
    for name, method in METHODS.items():
        pulse = method(uniform_rgb, RESAMPLE_HZ, low_bpm, high_bpm)
        bpm = bpm_from_pulse(pulse, RESAMPLE_HZ, low_bpm, high_bpm)
        results[name] = (np.nan if bpm is None else bpm, pulse)
    return results


def plot_methods(results: dict[str, tuple[float, np.ndarray]]) -> None:
    """Show each method's filtered pulse signal, labelled with its BPM estimate."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(results), 1, figsize=(9, 2.5 * len(results)), sharex=True)
    for ax, (name, (bpm, pulse)) in zip(axes, results.items()):
        ax.plot(pulse)
        ax.set_ylabel(name)
        ax.set_title(f"{name}: {bpm:.1f} BPM")
    axes[-1].set_xlabel("sample")
    fig.tight_layout()
    plt.show()


def evaluate_one(args: argparse.Namespace) -> None:
    low_bpm, high_bpm = args.band
    results = analyze_clip(load_signal(args.csv_path), low_bpm, high_bpm)
    reference_bpm = load_ground_truth(args.ground_truth) if args.ground_truth else None

    header = f"{'method':<9} {'BPM':>7}"
    if reference_bpm is not None:
        header += f" {'error':>7} {'SNR dB':>7}"
    print(header)
    for name, (bpm, pulse) in results.items():
        line = f"{name:<9} {bpm:>7.1f}"
        if reference_bpm is not None:
            snr = snr_db(pulse, reference_bpm, RESAMPLE_HZ, low_bpm, high_bpm)
            line += f" {bpm - reference_bpm:>+7.1f} {snr:>7.1f}"
        print(line)

    ensemble_bpm = float(np.nanmean([bpm for bpm, _ in results.values()]))
    line = f"{ENSEMBLE:<9} {ensemble_bpm:>7.1f}"
    if reference_bpm is not None:
        line += f" {ensemble_bpm - reference_bpm:>+7.1f}"
    print(line)

    if reference_bpm is not None:
        print(f"\nground truth: {reference_bpm:.1f} BPM   band: {low_bpm:.0f}-{high_bpm:.0f} BPM")
    if args.plot:
        plot_methods(results)


def evaluate_all(args: argparse.Namespace) -> None:
    low_bpm, high_bpm = args.band
    rows = []
    for signal_path in sorted(args.data_dir.glob("signal_*.csv")):
        clip_id = signal_path.stem.removeprefix("signal_")
        gt_path = args.data_dir / f"gt_{clip_id}.csv"
        if not gt_path.exists():
            print(f"skipping {signal_path.name}: no {gt_path.name}")
            continue
        df = load_signal(signal_path)
        reference_bpm = load_ground_truth(gt_path)
        results = analyze_clip(df, low_bpm, high_bpm)
        row = {
            "clip_id": clip_id,
            "duration_s": round(df["timestamp_s"].iloc[-1] - df["timestamp_s"].iloc[0], 1),
            "gt_bpm": reference_bpm,
        }
        for name, (bpm, pulse) in results.items():
            row[f"{name}_bpm"] = round(bpm, 1)
            row[f"{name}_snr_db"] = round(
                snr_db(pulse, reference_bpm, RESAMPLE_HZ, low_bpm, high_bpm), 2
            )
        row[f"{ENSEMBLE}_bpm"] = round(float(np.nanmean([b for b, _ in results.values()])), 1)
        rows.append(row)

    if not rows:
        sys.exit(f"No signal_<id>.csv with a matching gt_<id>.csv found in {args.data_dir}")

    clips = pd.DataFrame(rows)
    names = [*METHODS, ENSEMBLE]
    print(f"\n{len(clips)} clips   band: {low_bpm:.0f}-{high_bpm:.0f} BPM\n")
    per_clip = clips[["clip_id", "gt_bpm", *[f"{n}_bpm" for n in names]]]
    print(per_clip.to_string(index=False))

    summary = []
    for name in names:
        estimates = clips[f"{name}_bpm"].to_numpy()
        stats = summarize(estimates, clips["gt_bpm"].to_numpy())
        snr_col = f"{name}_snr_db"
        stats["mean_snr_db"] = clips[snr_col].mean() if snr_col in clips else np.nan
        summary.append({"method": name, **{k: round(v, 2) for k, v in stats.items()}})
    summary_df = pd.DataFrame(summary)
    print("\n" + summary_df.to_string(index=False))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    clips.to_csv(args.out_dir / "evaluation_clips.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    summary_df.assign(band_low_bpm=low_bpm, band_high_bpm=high_bpm).to_csv(
        args.out_dir / "evaluation_summary.csv", index=False
    )
    print(f"\nWrote {args.out_dir / 'evaluation_clips.csv'} and evaluation_summary.csv")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("csv_path", type=Path, nargs="?", help="Phase 2 signal CSV")
    parser.add_argument("--ground-truth", type=Path, default=None, help="ground-truth CSV")
    parser.add_argument("--plot", action="store_true", help="show each method's pulse signal")
    parser.add_argument("--all", action="store_true", help="evaluate every clip with a gt file")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "raw")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument(
        "--band",
        type=float,
        nargs=2,
        metavar=("LOW", "HIGH"),
        default=(BAND_LOW_BPM, BAND_HIGH_BPM),
        help="heart-rate search band in BPM (default: %(default)s)",
    )
    args = parser.parse_args()

    if args.all:
        evaluate_all(args)
    elif args.csv_path is not None:
        evaluate_one(args)
    else:
        parser.error("give a signal CSV, or --all")


if __name__ == "__main__":
    main()
