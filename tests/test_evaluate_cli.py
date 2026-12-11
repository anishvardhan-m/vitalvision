import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "phase5_evaluate.py"


def _write_recording(data_dir: Path, clip_id: str, true_bpm: float, with_gt: bool = True):
    rng = np.random.default_rng(zlib.crc32(clip_id.encode()))
    t = np.cumsum(rng.uniform(0.028, 0.038, 900))  # ~30 s of jittery webcam frames
    pulse = np.sin(2 * np.pi * (true_bpm / 60.0) * t)
    pd.DataFrame(
        {
            "timestamp_s": t,
            "mean_r": 150 + 0.5 * pulse + 0.2 * rng.standard_normal(len(t)),
            "mean_g": 120 + 1.0 * pulse + 0.2 * rng.standard_normal(len(t)),
            "mean_b": 100 + 0.25 * pulse + 0.2 * rng.standard_normal(len(t)),
        }
    ).to_csv(data_dir / f"signal_{clip_id}.csv", index=False)
    if with_gt:
        pd.DataFrame({"timestamp_s": [0.0], "bpm": [true_bpm]}).to_csv(
            data_dir / f"gt_{clip_id}.csv", index=False
        )


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args], capture_output=True, text=True, check=True
    )


def test_batch_mode_pairs_clips_with_ground_truth_and_writes_results(tmp_path):
    data_dir, out_dir = tmp_path / "raw", tmp_path / "results"
    data_dir.mkdir()
    _write_recording(data_dir, "100", 68.0)
    _write_recording(data_dir, "200", 84.0)
    _write_recording(data_dir, "300", 75.0, with_gt=False)

    result = _run("--all", "--data-dir", str(data_dir), "--out-dir", str(out_dir))

    assert "skipping signal_300.csv" in result.stdout
    clips = pd.read_csv(out_dir / "evaluation_clips.csv")
    summary = pd.read_csv(out_dir / "evaluation_summary.csv")
    assert sorted(clips["clip_id"].astype(str)) == ["100", "200"]
    assert set(summary["method"]) == {"green", "chrom", "pos", "ensemble"}
    for method in ("green", "chrom", "pos"):
        assert (clips[f"{method}_bpm"] - clips["gt_bpm"]).abs().max() < 2.0
    assert (summary["mae"] < 2.0).all()


def test_single_clip_mode_reports_error_against_ground_truth(tmp_path):
    _write_recording(tmp_path, "abc", 72.0)

    result = _run(str(tmp_path / "signal_abc.csv"), "--ground-truth", str(tmp_path / "gt_abc.csv"))

    assert "ground truth: 72.0 BPM" in result.stdout
    for method in ("green", "chrom", "pos", "ensemble"):
        assert method in result.stdout


def test_custom_band_is_applied(tmp_path):
    _write_recording(tmp_path, "slow", 48.0)

    default = _run(str(tmp_path / "signal_slow.csv"))
    wide = _run(str(tmp_path / "signal_slow.csv"), "--band", "42", "180")

    pos_default = float(
        next(ln for ln in default.stdout.splitlines() if ln.startswith("pos")).split()[1]
    )
    pos_wide = float(next(ln for ln in wide.stdout.splitlines() if ln.startswith("pos")).split()[1])
    assert pos_default >= 55.0
    assert pos_wide == pytest.approx(48.0, abs=2.0)
