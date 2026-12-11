"""Error metrics for comparing BPM estimates against ground truth."""

from __future__ import annotations

import numpy as np


def mae(estimates: np.ndarray | float, reference: np.ndarray | float) -> float:
    """Mean absolute error between estimated and reference BPM."""
    return float(np.mean(np.abs(np.asarray(estimates) - np.asarray(reference))))


def rmse(estimates: np.ndarray | float, reference: np.ndarray | float) -> float:
    """Root-mean-square error between estimated and reference BPM."""
    return float(np.sqrt(np.mean((np.asarray(estimates) - np.asarray(reference)) ** 2)))


def mean_error(estimates: np.ndarray | float, reference: np.ndarray | float) -> float:
    """Signed mean error (bias): positive means the method over-reads on average."""
    return float(np.mean(np.asarray(estimates) - np.asarray(reference)))


def within(
    estimates: np.ndarray | float, reference: np.ndarray | float, tolerance_bpm: float = 5.0
) -> float:
    """Fraction of estimates within tolerance_bpm of the reference."""
    errors = np.abs(np.asarray(estimates) - np.asarray(reference))
    return float(np.mean(errors <= tolerance_bpm))


def summarize(estimates: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    """The standard rPPG reporting set: MAE, RMSE, bias and share within 5 BPM."""
    return {
        "mae": mae(estimates, reference),
        "rmse": rmse(estimates, reference),
        "bias": mean_error(estimates, reference),
        "within_5": within(estimates, reference, 5.0),
    }
