"""Co-authored with Claude Opus 5.5"""

import numpy as np


def recall(found: np.ndarray, truth: np.ndarray) -> float:
    """Share of the true positions that were found (location only, values ignored)."""
    return float(np.isin(truth, found).mean()) if len(truth) else float("nan")


def relative_errors(found: np.ndarray, values: np.ndarray, truth: np.ndarray, true_dense: np.ndarray) -> np.ndarray:
    """|estimate - true| / |true| on the found positions that are true positions."""
    hit = np.isin(found, truth)
    true = true_dense[found[hit]]
    return np.abs(values[hit] - true) / np.abs(true)


def frame_snr(true_dense: np.ndarray, found: np.ndarray, values: np.ndarray) -> float:
    """10 log10(||c||^2 / ||c - c_hat||^2) in dB, with c_hat zero outside the found positions."""
    estimate = np.zeros_like(true_dense)
    estimate[found] = values
    error = np.sum((true_dense - estimate) ** 2)
    if error == 0:
        return float("inf")
    return float(10 * np.log10(np.sum(true_dense ** 2) / error))


def captured_energy(dense: np.ndarray, positions: np.ndarray) -> float:
    total = np.sum(dense ** 2)
    return float(np.sum(dense[positions] ** 2) / total) if total > 0 else float("nan")


def coefficients_for_energy(dense: np.ndarray, fraction: float = 0.99) -> int:
    """Smallest number of largest-magnitude coefficients holding the given share of the energy."""
    energy = np.sort(dense ** 2)[::-1]
    total = energy.sum()
    if total == 0:
        return 0
    return int(np.searchsorted(np.cumsum(energy), fraction * total) + 1)


def active_frames(dense: np.ndarray, floor_db: float) -> np.ndarray:
    """Indices of the frames (rows) whose energy is above floor_db relative to the mean frame energy."""
    energy = np.sum(dense ** 2, axis=1)
    return np.flatnonzero(energy > np.mean(energy) * 10 ** (floor_db / 10))


def mean(values) -> float:
    """Mean that gives NaN for no values instead of a warning (a silent signal has no active frames)."""
    return float(np.mean(values)) if len(values) else float("nan")


def median(values) -> float:
    return float(np.median(values)) if len(values) else float("nan")
