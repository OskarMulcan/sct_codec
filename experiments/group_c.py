"""Co-authored with Claude Opus 5.5"""

from functools import cache

import numpy as np

from src import metrics
from src.codec.algorithm import algorithm_helpers
from src.codec.algorithm.sct import SCT
from src.codec.spectrum import Spectrum
from experiments import config, measures, signals


def measured_frames(dense: np.ndarray, length: int, n: int) -> np.ndarray:
    """Interior frames that are not silent."""
    interior = np.array(signals.interior_frames(length, n))
    return np.intersect1d(measures.active_frames(dense, config.SILENCE_DB), interior)


@cache
def _sorted_energy(clip: str) -> np.ndarray:
    """Per active frame, the MDCT coefficient energies from largest to smallest."""
    x, _ = signals.clip(clip)
    dense = algorithm_helpers.dct_iv(algorithm_helpers.folded_frames(x, config.N))
    dense = dense[measured_frames(dense, len(x), config.N)]
    return -np.sort(-dense ** 2, axis=1)


def c1_mdct_energy(point: dict) -> dict:
    """How much of each frame's energy the m largest MDCT coefficients hold, and the SNR of keeping only them."""
    energy = _sorted_energy(point["clip"])
    total = energy.sum(axis=1)
    kept = energy[:, :point["m"]].sum(axis=1)
    share = kept / total
    error = (total - kept).sum()
    return {
        "active_frames": len(energy),
        "captured_energy": float(np.mean(share)),
        # share of frames where the top m hold 95% (99%) of the energy; at m = 8 the 95% one is the "tonal" share
        "frames_95": float(np.mean(share >= 0.95)),
        "frames_99": float(np.mean(share >= 0.99)),
        # coefficient-domain SNR over the measured frames; by check A5 its error energy equals the time-domain one
        "snr_db": float(10 * np.log10(total.sum() / error)) if error > 0 else float("inf"),
    }


def sct_vs_mdct(x: np.ndarray, m: int) -> dict:
    """SCT with m coefficients against MDCT-top-m, per measured frame and over the whole signal."""
    n = config.N
    dense = algorithm_helpers.dct_iv(algorithm_helpers.folded_frames(x, n))
    outputs = SCT(n, m=m, **config.SCT_PARAMS).transform_frames(x)
    tops = [algorithm_helpers.largest_m_positions(row, m) for row in dense]

    recalls, captured, snr_gaps, errors = [], [], [], []
    for i in measured_frames(dense, len(x), n):
        found, top, row = outputs[i].spectrum, tops[i], dense[i]
        recalls.append(measures.recall(found.indices, top))
        captured.append(measures.captured_energy(row, found.indices) / measures.captured_energy(row, top))
        snr_gaps.append(measures.frame_snr(row, top, row[top]) - measures.frame_snr(row, found.indices, found.values))
        errors.extend(measures.relative_errors(found.indices, found.values, top, row))

    # outside the interior frames both outputs keep the exact MDCT, so the time-domain SNRs measure the same frames
    interior = set(signals.interior_frames(len(x), n))
    exact = [Spectrum.from_dense(row) for row in dense]
    sct_out = algorithm_helpers.imdct([output.spectrum if i in interior else exact[i] for i, output in enumerate(outputs)], n, len(x))
    mdct_top_m_out = algorithm_helpers.imdct([Spectrum(top, row[top], n) if i in interior else exact[i] for i, (top, row) in enumerate(zip(tops, dense))], n, len(x))
    return {
        "active_frames": len(recalls),
        "recall": measures.mean(recalls),
        "recall_p10": float(np.percentile(recalls, 10)) if recalls else float("nan"),
        "captured_ratio": measures.mean(captured),
        "frame_snr_gap_db": measures.median(snr_gaps),
        "median_rel_error": measures.median(errors),
        "candidates": float(np.mean([output.candidate_count for output in outputs])),
        "sct_snr_db": metrics.snr(x, sct_out),
        "mdct_top_m_snr_db": metrics.snr(x, mdct_top_m_out),
        # for silence, where SNR means nothing: the output should be zero too
        "sct_output_energy": float(np.sum(sct_out ** 2)),
    }


def c2_sct_vs_mdct(point: dict) -> dict:
    x, _ = signals.clip(point["clip"])
    return sct_vs_mdct(x, point["m"])


def c3_stress(point: dict) -> dict:
    """C2's measures on signals that are not sparse at all (clicks, noise) and on silence."""
    x = signals.stress_signal(point["signal"], config.STRESS_SECONDS, config.SAMPLE_RATE)
    return sct_vs_mdct(x, point["m"])


EXPERIMENTS = {"C1": c1_mdct_energy, "C2": c2_sct_vs_mdct, "C3": c3_stress}
