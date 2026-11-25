"""Co-authored with Claude Opus 5.5"""

import time

import numpy as np

from src import opcount
from src.codec.algorithm import algorithm_helpers
from src.codec.algorithm.mdct import MDCT
from src.codec.algorithm.sct import SCT, minimal_window_length
from experiments import config, measures, signals


def streams(experiment: str, seed: int) -> tuple[np.random.Generator, np.random.Generator]:
    signal, sct = np.random.SeedSequence([config.EXPERIMENT_IDS[experiment], seed]).spawn(2)
    return np.random.default_rng(signal), np.random.default_rng(sct)


def _sct(point: dict, **overrides) -> SCT:
    """SCT with config.SCT_PARAMS, overridden by the grid point's own settings and then by overrides.

    The point's "seed" selects the input frames, not SCT's random stream, so it is not passed on.
    """
    params = {name: point.get(name, default) for name, default in config.SCT_PARAMS.items() if name != "seed"}
    return SCT(point["n"], m=point["m"], **{**params, **overrides})


def _synthetic(experiment: str, point: dict) -> tuple[dict, list, float]:
    signal_rng, sct_rng = streams(experiment, point["seed"])
    frames = config.FRAMES_PER_SEED
    sct = _sct(point)
    inputs = [signals.sparse_frame(point["n"], point["m"], signal_rng, point.get("snr_db")) for _ in range(frames)]
    started = time.perf_counter()
    with opcount.counting() as ops:
        outputs = [sct.transform_frame(folded, sct_rng) for _, _, folded in inputs]
    seconds = (time.perf_counter() - started) / frames

    recalls, errors, snrs = [], [], []
    for (c, support, _), output in zip(inputs, outputs):
        found = output.spectrum
        recalls.append(measures.recall(found.indices, support))
        errors.extend(measures.relative_errors(found.indices, found.values, support, c))
        snrs.append(measures.frame_snr(c, found.indices, found.values))
    row = {
        "window_length": minimal_window_length(point["buckets"], point["attenuation"]),
        "recall": float(np.mean(recalls)),
        "recall_min": float(np.min(recalls)),
        "median_rel_error": measures.median(errors),
        "frame_snr": float(np.mean(snrs)),
        "candidates": float(np.mean([output.candidate_count for output in outputs])),
        "flops": ops.flops() / frames,
        "reads": ops.total("reads") / frames,
        "compare": ops.total("compare") / frames,
    }
    return row, inputs, seconds


def b1_capacity(point: dict) -> dict:
    row, _, _ = _synthetic("B1", point)
    return row


def b2_noise(point: dict) -> dict:
    row, inputs, _ = _synthetic("B2", point)
    top_m_recalls, top_m_snrs = [], []
    for c, support, folded in inputs:
        exact = algorithm_helpers.dct_iv(folded)
        top = algorithm_helpers.largest_m_positions(exact, point["m"])
        top_m_recalls.append(measures.recall(top, support))
        top_m_snrs.append(measures.frame_snr(c, top, exact[top]))
    return {**row, "mdct_top_m_recall": float(np.mean(top_m_recalls)), "mdct_top_m_frame_snr": float(np.mean(top_m_snrs))}


def b3_ablation(point: dict) -> dict:
    row, _, _ = _synthetic("B3", point)
    return row


def b4_cost(point: dict) -> dict:
    row, inputs, sct_seconds = _synthetic("B4", point)
    reference = opcount.fast_dct_iv(point["n"])
    folded = [frame for _, _, frame in inputs]
    # best of 5 passes over the same frames; a single DCT-IV call is too short to time on its own
    dct_seconds = min(_time_per_frame(folded) for _ in range(5))
    return {
        **row,
        "ref_flops": reference["mul"] + reference["add"],
        # the fast DCT-IV reads each of the N folded samples once
        "ref_reads": point["n"],
        # window (2N mul) and fold (N add), paid by both transforms
        "window_fold_flops": 3 * point["n"],
        "cost_ratio": cost_ratio(row["flops"], row["reads"], reference["mul"] + reference["add"], point["n"]),
        "sct_ms": sct_seconds * 1e3,
        "dct_ms": dct_seconds * 1e3,
    }


def cost_ratio(sct_flops: float, sct_reads: float, dct_flops: float, n: int) -> float:
    """H2 metric: (operations + sample reads) of SCT over the same for the fast DCT-IV, both with window and fold (3N).

    Comparisons (top-m selection, voting) are left out on both sides.
    """
    window_fold = 3 * n
    return (sct_flops + sct_reads + window_fold) / (dct_flops + n + window_fold)


def _time_per_frame(folded: list[np.ndarray]) -> float:
    started = time.perf_counter()
    for frame in folded:
        algorithm_helpers.dct_iv(frame)
    return (time.perf_counter() - started) / len(folded)


def b5_off_grid(point: dict) -> dict:
    """A tone between MDCT bins: coefficients for 99% energy, and whether SCT's m picks cover them.

    Recall is measured against the positions holding 99% of the frame energy, not the MDCT top-m: when a
    tone needs 2 coefficients, the other top-m picks are numerical noise and matching them means nothing.
    Per-frame SNRs are clipped at config.SNR_CEILING_DB for the same reason. Only interior frames are measured.
    """
    signal_rng, sct_rng = streams("B5", point["seed"])
    n, m = point["n"], point["m"]
    # frames + 1 blocks give exactly `frames` interior frames (signals.interior_frames)
    x = signals.off_grid_tone(n, point["offset"], (point["frames"] + 1) * n, signal_rng, config.SAMPLE_RATE, point["k0"])
    exact = MDCT(n).transform(x)
    sct = _sct(point, seed=int(sct_rng.integers(2 ** 32)))
    found = sct.transform_frames(x)

    n99, recalls, captured, sct_snrs, top_m_snrs, candidates = [], [], [], [], [], []
    for i in signals.interior_frames(len(x), n):
        dense = exact[i].to_dense()
        needed = measures.coefficients_for_energy(dense, 0.99)
        top = algorithm_helpers.largest_m_positions(dense, m)
        spectrum = found[i].spectrum
        n99.append(needed)
        recalls.append(measures.recall(spectrum.indices, algorithm_helpers.largest_m_positions(dense, needed)))
        captured.append(measures.captured_energy(dense, spectrum.indices) / measures.captured_energy(dense, top))
        sct_snrs.append(min(measures.frame_snr(dense, spectrum.indices, spectrum.values), config.SNR_CEILING_DB))
        top_m_snrs.append(min(measures.frame_snr(dense, top, dense[top]), config.SNR_CEILING_DB))
        candidates.append(found[i].candidate_count)
    return {
        "frequency_hz": signals.tone_frequency(n, point["offset"], point["k0"], config.SAMPLE_RATE),
        "frames_measured": len(n99),
        "n99": float(np.mean(n99)),
        "recall_99": float(np.mean(recalls)),
        "captured_ratio": float(np.mean(captured)),
        "sct_snr_db": float(np.median(sct_snrs)),
        "mdct_top_m_snr_db": float(np.median(top_m_snrs)),
        "candidates": float(np.mean(candidates)),
    }


EXPERIMENTS = {"B1": b1_capacity, "B2": b2_noise, "B3": b3_ablation, "B4": b4_cost, "B5": b5_off_grid}
