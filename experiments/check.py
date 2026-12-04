"""Co-authored with Claude Opus 5.5

    Checks the newest result CSV of each experiment and writes the key numbers.
    python -m experiments.check            every experiment with results
    python -m experiments.check B          one group (A, B, C, D) or one experiment such as B3
    python -m experiments.check -v         print passed checks too

Four kinds of checks:
    structure     rows against config.GRIDS, empty or non-finite cells, value ranges
    definitions   invariants that follow from their definitions (window length, reads, rho, saturation...)
    agreement     experiments that measure the same thing (default SCT point in B1-B4, C1/C2 against D1)
    previous run  cells that changed since the previous CSV of the same experiment, timing columns aside

FAIL: a result contradicts its definition. WARN: a difference expected to be small, worth a look.
The key numbers go to results/check/liczby_<timestamp of the newest CSV>.md, averaged over seeds the same
way as the figures (style.summary: mean, 10th and 90th percentile). Exit code 1 if any check fails.
"""
import argparse
import math
import sys
from collections import defaultdict

import numpy as np

from experiments import config, results_io, signals
from experiments.figures.style import clip_label, summary
from src import opcount
from src.codec.algorithm.sct import minimal_window_length

EXPERIMENTS = ["A", "B1", "B2", "B3", "B4", "B5", "C1", "C2", "C3", "D1", "D1a", "D2", "D3"]
# wall-clock columns differ between runs by design
TIMING_COLUMNS = {"sct_ms", "dct_ms", "analysis_s", "gain_s", "writing_s", "encode_s", "analysis_share"}
SHARE_COLUMNS = [
    "recall", "recall_min", "recall_p10", "recall_99", "mdct_top_m_recall",
    "captured_energy", "frames_95", "frames_99", "captured_ratio", "analysis_share",
]
H3_MARGIN_DB = 0.25
SPARSE_CONFIGS = [name for name in config.CODEC_CONFIGS if name != "MDCT"]


class Report:
    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.counts = defaultdict(int)

    def check(self, experiment: str, name: str, ok: bool, detail: str = "", warn: bool = False) -> None:
        status = "PASS" if ok else ("WARN" if warn else "FAIL")
        self.counts[status] += 1
        if status != "PASS" or self.verbose:
            print(f"{status}  {experiment:<6} {name}" + (f": {detail}" if detail else ""))

    def info(self, experiment: str, text: str) -> None:
        print(f"INFO  {experiment:<6} {text}")


def number(value: float | None, digits: int = 2) -> str:
    """Polish decimal comma, as in the thesis."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    if math.isinf(value):
        return "∞"
    return f"{value:.{digits}f}".replace(".", ",")


def table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def mean(rows: list[dict], column: str) -> float:
    return float(np.mean([row[column] for row in rows]))


def where(rows: list[dict], **values) -> list[dict]:
    return [row for row in rows if all(row[key] == value for key, value in values.items())]


def key(value):
    # grid values and parsed CSV values compared without float noise
    return round(value, 6) if isinstance(value, float) else value


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


# ---------------------------------------------------------------- structure


def check_structure(report: Report, experiment: str, rows: list[dict]) -> None:
    grid = config.GRIDS.get(experiment)
    if grid is not None:
        columns = list(grid[0])
        expected = sorted((tuple(key(point[c]) for c in columns) for point in grid), key=repr)
        found = sorted((tuple(key(row.get(c)) for c in columns) for row in rows), key=repr)
        report.check(experiment, "rows match config.GRIDS", expected == found, f"{len(found)} rows, grid has {len(expected)}")

    # silence has no top-m set, so its recall and SNR are undefined by design
    allowed = [row for row in rows if row.get("signal") == "silence"]
    broken = [
        (column, value) for row in rows if row not in allowed
        for column, value in row.items() if value is None and column != "snr_db" or is_number(value) and not math.isfinite(value)
    ]
    report.check(experiment, "no empty or non-finite cells", not broken, f"{len(broken)} cells, e.g. {broken[:3]}" if broken else "")

    for column in SHARE_COLUMNS:
        values = [row[column] for row in rows if column in row and is_number(row[column]) and math.isfinite(row[column])]
        if values:
            report.check(experiment, f"{column} in [0, 1]", min(values) >= 0 and max(values) <= 1 + 1e-9, f"{min(values):.4g} .. {max(values):.4g}")
    for column in ["candidates"]:
        values = [row[column] for row in rows if column in row]
        if values:
            limit = [row.get("n", config.N) for row in rows]
            report.check(experiment, "candidates <= N", all(v <= n for v, n in zip(values, limit)))


def check_a(report: Report, rows: list[dict]) -> None:
    failed = [row["test"] for row in rows if row["outcome"] != "passed"]
    report.check("A", f"{len(rows)} implementation checks passed", not failed, ", ".join(failed[:5]))
    over = [row["test"] for row in rows if is_number(row["value"]) and is_number(row["threshold"]) and row["value"] > row["threshold"]]
    report.check("A", "every value within its threshold", not over, ", ".join(over[:5]))


# ---------------------------------------------------------------- definitions


def check_synthetic(report: Report, experiment: str, rows: list[dict]) -> None:
    """B1-B4: window length and reads follow from B, A and the number of rounds (chapter 3, tab:sct-cost)."""
    wrong = [row for row in rows if row["window_length"] != minimal_window_length(row["buckets"], row["attenuation"])]
    report.check(experiment, "window_length = minimal_window_length(B, A)", not wrong, f"{len(wrong)} rows" if wrong else "")
    rounds = [row.get("rounds", config.ROUNDS) + row.get("estimation_rounds", 0) for row in rows]
    wrong = [row for row, r in zip(rows, rounds) if row["reads"] != r * row["window_length"]]
    report.check(experiment, "reads = (L + new estimation rounds) * w", not wrong, f"{len(wrong)} rows" if wrong else "")

    if experiment == "B1":
        full = [row for row in rows if 2 * row["d"] * row["m"] == row["buckets"]]
        wrong = [row for row in full if row["candidates"] != row["n"]]
        report.check(experiment, "2dm = B gives all N positions as candidates", not wrong, f"{len(full)} rows, {len(wrong)} wrong")

    if experiment == "B2":
        worse = [row for row in rows if row["frame_snr"] > row["mdct_top_m_frame_snr"] + 0.01]
        report.check(experiment, "SCT frame SNR not above MDCT-top-8", not worse, f"{len(worse)} rows", warn=True)

    if experiment == "B4":
        def dct_iv(n: int) -> float:
            stages = math.log2(n / 2)
            return n * stages + 4 * n + 1.5 * n * stages + 2 * n

        report.check(experiment, "ref_flops = fast DCT-IV model (5.4)", all(row["ref_flops"] == dct_iv(row["n"]) for row in rows))
        report.check(experiment, "ref_reads = N, window and fold = 3N", all(row["ref_reads"] == row["n"] and row["window_fold_flops"] == 3 * row["n"] for row in rows))
        ratio = [
            (row["flops"] + row["reads"] + row["window_fold_flops"]) / (row["ref_flops"] + row["ref_reads"] + row["window_fold_flops"])
            for row in rows
        ]
        wrong = [row for row, r in zip(rows, ratio) if not math.isclose(row["cost_ratio"], r, rel_tol=1e-9)]
        report.check(experiment, "cost_ratio recomputed from the columns", not wrong, f"{len(wrong)} rows" if wrong else "")


def check_b5(report: Report, rows: list[dict]) -> None:
    over = [row for row in rows if max(row["sct_snr_db"], row["mdct_top_m_snr_db"]) > config.SNR_CEILING_DB]
    report.check("B5", "SNR at most the 100 dB ceiling", not over)
    worse = [row for row in rows if row["sct_snr_db"] > row["mdct_top_m_snr_db"] + 0.01]
    report.check("B5", "SCT SNR not above MDCT-top-8", not worse, f"{len(worse)} rows", warn=True)
    # runs before the rename call the offset "delta"
    offset = "offset" if "offset" in rows[0] else "delta"
    edges = [row for row in rows if abs(row[offset]) == 0.5]
    if "frames" in rows[0]:
        report.check("B5", "frames_measured = frames (as in B1-B4)", all(row["frames_measured"] == row["frames"] for row in rows))
    report.check("B5", "offset = ±0.5 gives an exactly 2-sparse frame (SNR at the ceiling)", all(row["sct_snr_db"] == config.SNR_CEILING_DB for row in edges), warn=True)


def check_c1(report: Report, rows: list[dict]) -> None:
    for clip in sorted({row["clip"] for row in rows}):
        series = sorted(where(rows, clip=clip), key=lambda row: row["m"])
        grows = all(a["captured_energy"] <= b["captured_energy"] and a["snr_db"] <= b["snr_db"] for a, b in zip(series, series[1:]))
        report.check("C1", f"{clip_label(clip)}: energy and SNR grow with m", grows)
    report.check("C1", "frames_99 <= frames_95", all(row["frames_99"] <= row["frames_95"] for row in rows))


def check_c2(report: Report, rows: list[dict]) -> None:
    full = where(rows, m=32)
    report.check("C2", "m = 32 (2dm = B): 1024 candidates on every clip", all(row["candidates"] == config.N for row in full))
    worse = [row for row in rows if row["sct_snr_db"] > row["mdct_top_m_snr_db"] + 0.01]
    report.check("C2", "SCT SNR not above MDCT-top-m", not worse, f"{len(worse)} rows", warn=True)


def check_c3(report: Report, rows: list[dict]) -> None:
    silence = where(rows, signal="silence")
    report.check("C3", "silence decodes to zero", all(row["sct_output_energy"] == 0 for row in silence))


def check_d1(report: Report, rows: list[dict]) -> None:
    wrong = [row for row in rows if row["saturated"] != (row["bitrate_kbps"] < 0.99 * row["target_kbps"])]
    report.check("D1", "saturated = achieved < 0.99 target", not wrong, f"{len(wrong)} rows" if wrong else "")
    mdct = where(rows, config="MDCT")
    report.check("D1", "MDCT never saturated", not any(row["saturated"] for row in mdct))
    over = [row for row in rows if row["bitrate_kbps"] > 1.01 * row["target_kbps"]]
    report.check("D1", "achieved bitrate at most 1% above target", not over, f"{len(over)} rows, max {max((r['bitrate_kbps'] / r['target_kbps'] for r in over), default=0):.3f}", warn=True)
    for clip in sorted({row["clip"] for row in rows}):
        for name in config.CODEC_CONFIGS:
            series = sorted(where(rows, clip=clip, config=name), key=lambda row: row["target_kbps"])
            drops = [
                f"{a['target_kbps']}→{b['target_kbps']}"
                for a, b in zip(series, series[1:])
                if b["snr_db"] < a["snr_db"] - 0.05 or b["bitrate_kbps"] < a["bitrate_kbps"] * 0.99
            ]
            if drops:
                report.check("D1", f"{clip_label(clip)}, {name}: SNR and bitrate do not fall with target", False, ", ".join(drops), warn=True)


def check_d1a(report: Report, rows: list[dict]) -> None:
    for prefix in ("sct", "top"):
        wrong = [row for row in rows if row[f"{prefix}_saturated"] != (row[f"{prefix}_bitrate_kbps"] < 0.99 * row["target_kbps"])]
        report.check("D1a", f"{prefix}_saturated = achieved < 0.99 target", not wrong, f"{len(wrong)} rows" if wrong else "")
    diff = all(math.isclose(row["snr_diff_db"], row["top_snr_db"] - row["sct_snr_db"], abs_tol=1e-9) for row in rows)
    report.check("D1a", "snr_diff_db = top_snr_db - sct_snr_db", diff)
    # MDCT-top-8 does not draw random numbers, so the seed must not change it
    varying = [
        (row["clip"], row["target_kbps"]) for row in rows
        if len({other["top_snr_db"] for other in where(rows, clip=row["clip"], target_kbps=row["target_kbps"])}) > 1
    ]
    report.check("D1a", "MDCT-top-8 equal for every seed", not varying, f"{len(set(varying))} points" if varying else "")
    gaps = [abs(row["sct_bitrate_kbps"] / row["top_bitrate_kbps"] - 1) for row in d1a_measured(rows)]
    report.check("D1a", "unsaturated points: SCT-8 and MDCT-top-8 bitrates within 1%", max(gaps, default=0) <= 0.01, f"max {max(gaps, default=0):.4f}", warn=True)


def d1a_measured(rows: list[dict]) -> list[dict]:
    """Rows where neither configuration is saturated, the points hypothesis H3 is judged on."""
    return [row for row in rows if not row["sct_saturated"] and not row["top_saturated"]]


def check_d2(report: Report, rows: list[dict]) -> None:
    delays = {codec: sorted({row["delay_samples"] for row in where(rows, codec=codec)}) for codec in config.REFERENCE_CODECS}
    report.check("D2", "delay: MP3 0, AAC 1024 samples", delays.get("mp3") == [0] and delays.get("aac") == [1024], str(delays), warn=True)
    for codec in config.REFERENCE_CODECS:
        shares = [row["bitrate_kbps"] / row["target_kbps"] for row in where(rows, codec=codec)]
        report.info("D2", f"{codec}: achieved / target {min(shares):.3f} .. {max(shares):.3f}")


def check_d3(report: Report, rows: list[dict]) -> None:
    total = all(math.isclose(row["encode_s"], row["analysis_s"] + row["gain_s"] + row["writing_s"], rel_tol=1e-9) for row in rows)
    report.check("D3", "encode_s = sum of the stage medians", total)
    share = all(math.isclose(row["analysis_share"], row["analysis_s"] / row["encode_s"], rel_tol=1e-9) for row in rows)
    report.check("D3", "analysis_share = analysis_s / encode_s", share)
    for clip in sorted({row["clip"] for row in rows}):
        by_config = {row["config"]: row["analysis_share"] for row in where(rows, clip=clip)}
        report.check("D3", f"{clip_label(clip)}: SCT analysis share above MDCT", all(by_config[n] > by_config["MDCT"] for n in by_config if n != "MDCT"), warn=True)


# ---------------------------------------------------------------- agreement


def default_points(results: dict) -> dict[str, list[dict]]:
    """The default SCT point (N = 1024, B = 128, m = 8, d = 2, L = 9, A = 140 dB, 60 dB input) in every B experiment."""
    points = {
        "B1": ("B1", dict(buckets=config.BUCKETS, attenuation=config.ATTENUATION, m=config.M)),
        "B2": ("B2", dict(snr_db=config.SNR_DB)),
        "B3": ("B3", dict(d=config.D, rounds=config.ROUNDS, attenuation=config.ATTENUATION, estimation_rounds=0)),
        "B4": ("B4", dict(series="fixed_B", n=config.N)),
    }
    return {name: where(results[e], **values) for name, (e, values) in points.items() if e in results}

def check_agreement(report: Report, results: dict) -> None:
    points = default_points(results)
    if len(points) > 1:
        # each experiment draws its own frames, so the means differ a little; the frame SNR is a mean in dB,
        # dominated by the few frames with a missed coefficient, and B4 has only 5 seeds, hence the wider margin
        recall = {name: mean(rows, "recall") for name, rows in points.items()}
        snr = {name: mean(rows, "frame_snr") for name, rows in points.items()}
        flops = {name: mean(rows, "flops") for name, rows in points.items()}
        reads = {name: {row["reads"] for row in rows} for name, rows in points.items()}
        spread = lambda values: max(values.values()) - min(values.values())
        report.check("B", "default point: recall within 0.005", spread(recall) <= 0.005, " ".join(f"{k} {v:.4f}" for k, v in recall.items()), warn=True)
        report.check("B", "default point: frame SNR within 2 dB", spread(snr) <= 2, " ".join(f"{k} {v:.2f}" for k, v in snr.items()), warn=True)
        report.check("B", "default point: flops within 1%", spread(flops) <= 0.01 * min(flops.values()), " ".join(f"{k} {v:.0f}" for k, v in flops.items()), warn=True)
        report.check("B", "default point: same reads everywhere", len(set().union(*reads.values())) == 1, str(reads))

    if "C1" in results and "C2" in results:
        for row in results["C2"]:
            c1 = where(results["C1"], clip=row["clip"], m=row["m"])
            if c1:
                gap = row["mdct_top_m_snr_db"] - c1[0]["snr_db"]
                report.check("C", f"{clip_label(row['clip'])}, m = {row['m']}: MDCT-top-m SNR in C2 = C1", abs(gap) <= 0.05, f"{gap:+.3f} dB", warn=True)

    if "D1" in results:
        d1 = results["D1"]
        # in saturation the codec keeps every coefficient the analysis returns, so its SNR tends to the unquantised one
        for source, column, prefix in [("C1", "snr_db", "MDCT-top"), ("C2", "sct_snr_db", "SCT")]:
            if source not in results:
                continue
            for row in results[source]:
                name = f"{prefix}-{row['m']}" if prefix == "SCT" else f"MDCT-top-{row['m']}"
                curve = where(d1, clip=row["clip"], config=name)
                if not curve:
                    continue
                ceiling = max(point["snr_db"] for point in curve)
                gap = ceiling - row[column]
                report.check("C/D", f"{clip_label(row['clip'])}, {name}: D1 ceiling = {source}", abs(gap) <= 0.3, f"{gap:+.2f} dB", warn=True)

    if "D1" in results and "D1a" in results:
        # D1 runs SCT with config.SCT_SEED, so that seed in D1a must give the same encodes
        gaps = []
        for row in where(results["D1a"], seed=config.SCT_SEED):
            for prefix, name in (("sct", config.D1A_CONFIG), ("top", config.D1A_REFERENCE)):
                d1 = where(results["D1"], clip=row["clip"], config=name, target_kbps=row["target_kbps"])
                if d1:
                    gaps.append(abs(row[f"{prefix}_snr_db"] - d1[0]["snr_db"]))
        report.check("D", f"D1a seed {config.SCT_SEED} = D1", bool(gaps) and max(gaps) <= 1e-6, f"max {max(gaps, default=math.nan):.2g} dB over {len(gaps)} values", warn=True)


def b4_stages(n: int, buckets: int, attenuation: float = config.ATTENUATION) -> dict[str, dict[str, float]]:
    """Operation counts of each SCT stage per frame, on the same frames and seeds as B4 (the CSV keeps only totals)."""
    from experiments.group_b import _sct, streams

    point = {"n": n, "m": config.M, "buckets": buckets, "attenuation": attenuation, "snr_db": config.SNR_DB}
    totals, frames = defaultdict(lambda: defaultdict(float)), 0
    for seed in config.B4_SEEDS:
        signal_rng, sct_rng = streams("B4", seed)
        sct = _sct(point)
        inputs = [signals.sparse_frame(n, config.M, signal_rng, config.SNR_DB) for _ in range(config.FRAMES_PER_SEED)]
        with opcount.counting() as ops:
            for _, _, folded in inputs:
                sct.transform_frame(folded, sct_rng)
        for stage, counts in ops.as_dict().items():
            for kind, count in counts.items():
                totals[stage][kind] += count
        frames += len(inputs)
    return {stage: {kind: count / frames for kind, count in counts.items()} for stage, counts in totals.items()}


B4_STAGE_POINTS = [(config.N, config.BUCKETS), (16384, config.BUCKETS)]
# rho at N = 1024 for a lower window attenuation: the default, the same B at 80 dB, and B = 256, which fits in 4N only at 80 dB
ATTENUATION_POINTS = [(config.BUCKETS, config.ATTENUATION), (config.BUCKETS, 80.0), (256, 80.0)]


def check_attenuation(report: Report, rows: list[dict]) -> dict:
    """rho(N) of SCT at m = 8 for other (B, A), counted on the B4 frames; B4 itself runs only the default A."""
    from experiments.group_b import cost_ratio

    dct = opcount.fast_dct_iv(config.N)
    ratios = {}
    for buckets, attenuation in ATTENUATION_POINTS:
        per_stage = b4_stages(config.N, buckets, attenuation)
        flops = sum(c["mul"] + c["add"] for c in per_stage.values())
        reads = sum(c["reads"] for c in per_stage.values())
        ratios[buckets, attenuation] = cost_ratio(flops, reads, dct["mul"] + dct["add"], config.N)
    default = where(rows, series="fixed_B", n=config.N)
    gap = ratios[config.BUCKETS, config.ATTENUATION] - mean(default, "cost_ratio")
    report.check("B4", f"rho at the default (B, A) recounted = CSV", abs(gap) <= 1e-9, f"{gap:+.2g}")
    lower = ratios[config.BUCKETS, 80.0]
    report.check("B4", "H2 still rejected at A = 80 dB (rho > 1)", lower > 1, f"rho = {lower:.2f}", warn=True)
    return ratios


def check_b4_stages(report: Report, rows: list[dict]) -> dict:
    stages = {}
    for n, buckets in B4_STAGE_POINTS:
        stages[n, buckets] = per_stage = b4_stages(n, buckets)
        csv_rows = where(rows, series="fixed_B", n=n)
        flops = sum(c["mul"] + c["add"] for c in per_stage.values())
        reads = sum(c["reads"] for c in per_stage.values())
        ok = math.isclose(flops, mean(csv_rows, "flops"), rel_tol=1e-9) and math.isclose(reads, mean(csv_rows, "reads"), rel_tol=1e-9)
        report.check("B4", f"N = {n}: stage counts add up to the CSV totals", ok, f"{flops:.0f} vs {mean(csv_rows, 'flops'):.0f}")
    return stages


# ---------------------------------------------------------------- previous run


def check_previous(report: Report, experiment: str) -> None:
    files = sorted((results_io.RESULTS / experiment).glob(f"{experiment}_*.csv"))
    if len(files) < 2:
        return
    old, new = results_io.load_rows(files[-2]), results_io.load_rows(files[-1])
    if len(old) != len(new) or (old and list(old[0]) != list(new[0])):
        report.info(experiment, f"rows or columns differ from {files[-2].name}")
        return
    changed = defaultdict(int)
    for a, b in zip(old, new):
        for column in b:
            if column in TIMING_COLUMNS or column == "test":
                continue
            same = a[column] == b[column] or all(is_number(v) and math.isnan(v) for v in (a[column], b[column]))
            if not same:
                changed[column] += 1
    text = "identical" if not changed else ", ".join(f"{c}: {n}" for c, n in changed.items())
    report.info(experiment, f"against {files[-2].name}: {text} (timing columns skipped)")


# ---------------------------------------------------------------- key numbers


def numbers_b(results: dict) -> list[str]:
    out = []
    if "B1" in results:
        rows = results["B1"]
        point = where(rows, buckets=config.BUCKETS, attenuation=config.ATTENUATION, m=config.M)
        recall = [row["recall"] for row in point]
        out.append("## B1 pojemność\n")
        out.append(
            f"Punkt H1: czułość {number(np.mean(recall), 4)} (p10–p90 {number(np.percentile(recall, 10), 4)}–{number(np.percentile(recall, 90), 4)}, "
            f"najsłabsze ziarno {number(min(recall), 3)}, ziaren < 0,99: {sum(r < 0.99 for r in recall)}/{len(recall)}), "
            f"najgorsza ramka {number(min(r['recall_min'] for r in point), 3)}, kandydaci {number(mean(point, 'candidates'), 1)}, "
            f"SNR ramki {number(mean(point, 'frame_snr'), 1)} dB, mediana błędu wzgl. {np.median([r['median_rel_error'] for r in point]):.1e}\n"
        )
        recall = summary(rows, ["buckets", "attenuation", "m"], "recall")
        candidates = summary(rows, ["buckets", "attenuation", "m"], "candidates")
        snr = summary(rows, ["buckets", "attenuation", "m"], "frame_snr")
        out.append(table(["B", "A [dB]", "m", "czułość", "p10", "kandydaci", "SNR ramki [dB]"], [
            [b, number(a, 0), m, number(recall[b, a, m][0], 4), number(recall[b, a, m][1], 4), number(candidates[b, a, m][0], 0), number(snr[b, a, m][0], 1)]
            for b, a, m in sorted(recall)
        ]))
    if "B2" in results:
        rows = [row for row in results["B2"] if row["snr_db"] is not None]
        keys = ["snr_db"]
        columns = ["recall", "mdct_top_m_recall", "frame_snr", "mdct_top_m_frame_snr"]
        stats = {c: summary(rows, keys, c) for c in columns}
        out.append("## B2 szum\n")
        out.append(table(["SNR wej. [dB]", "czułość SCT", "czułość top-8", "SNR SCT [dB]", "SNR top-8 [dB]", "różnica [dB]"], [
            [number(k[0], 0), number(stats["recall"][k][0], 4), number(stats["mdct_top_m_recall"][k][0], 4), number(stats["frame_snr"][k][0], 1),
             number(stats["mdct_top_m_frame_snr"][k][0], 1), number(stats["mdct_top_m_frame_snr"][k][0] - stats["frame_snr"][k][0], 1)]
            for k in sorted(stats["recall"])
        ]))
    if "B3" in results:
        rows = results["B3"]
        keys = ["d", "attenuation", "estimation_rounds", "rounds"]
        stats = {c: summary(rows, keys, c) for c in ["recall", "frame_snr", "flops", "reads"]}
        worst = defaultdict(lambda: 1.0)
        for row in rows:
            k = tuple(row[c] for c in keys)
            worst[k] = min(worst[k], row["recall_min"])
        out.append("## B3 parametry\n\nC = mnożenia + dodawania + odczyty samej SCT (5.4).\n\n")
        out.append(table(["d", "A [dB]", "nowe rundy", "L", "czułość", "najgorsza ramka", "SNR ramki [dB]", "mnoż.+dod.", "odczyty", "C [tys.]"], [
            [k[0], number(k[1], 0), k[2], k[3], number(stats["recall"][k][0], 4), number(worst[k], 3), number(stats["frame_snr"][k][0], 1),
             number(stats["flops"][k][0], 0), number(stats["reads"][k][0], 0), number((stats["flops"][k][0] + stats["reads"][k][0]) / 1000, 1)]
            for k in sorted(stats["recall"])
        ]))
    if "B4" in results:
        rows = results["B4"]
        keys = ["series", "n"]
        stats = {c: summary(rows, keys, c) for c in ["recall", "cost_ratio", "flops", "reads", "sct_ms", "dct_ms"]}
        out.append("## B4 koszt\n")
        out.append(table(["seria", "N", "czułość", "ρ", "mnoż.+dod.", "odczyty", "SCT [ms]", "DCT-IV [ms]", "czas SCT / DCT-IV"], [
            [k[0], k[1], number(stats["recall"][k][0], 3), number(stats["cost_ratio"][k][0], 2), number(stats["flops"][k][0], 0), number(stats["reads"][k][0], 0),
             number(stats["sct_ms"][k][0], 3), number(stats["dct_ms"][k][0], 4), number(stats["sct_ms"][k][0] / stats["dct_ms"][k][0], 0)]
            for k in sorted(stats["recall"])
        ]))
    if "B4_stages" in results:
        names = {
            "sct_hash": "filtrowanie i zwijanie", "sct_fft": "FFT_B", "sct_locate": "wybór kubełków",
            "sct_estimate": "estymacja", "sct_median": "mediana", "select": "selekcja top-m",
        }
        for (n, buckets), per_stage in results["B4_stages"].items():
            total = sum(c["mul"] + c["add"] + c["reads"] for c in per_stage.values())
            out.append(f"\n### B4 etapy SCT, N = {n}, B = {buckets} (C = mnoż. + dod. + odczyty, bez okna i złożenia)\n\n")
            out.append(table(["etap", "mnożenia", "dodawania", "odczyty", "C", "udział w C", "porównania (poza C)"], [
                [names.get(stage, stage), number(c["mul"], 0), number(c["add"], 0), number(c["reads"], 0), number(c["mul"] + c["add"] + c["reads"], 0),
                 number(100 * (c["mul"] + c["add"] + c["reads"]) / total, 1) + "%", number(c["compare"], 0)]
                for stage, c in sorted(per_stage.items(), key=lambda item: -(item[1]["mul"] + item[1]["add"] + item[1]["reads"]))
            ]))
    if "B4_attenuation" in results:
        out.append(f"\n### B4 ρ przy innym tłumieniu okna (N = {config.N}, m = {config.M}; czułość z B1 przy SNR wejścia {number(config.SNR_DB, 0)} dB)\n\n")
        body = []
        for (buckets, attenuation), ratio in results["B4_attenuation"].items():
            recalls = []
            for m in (8, 16, 32):
                chosen = where(results.get("B1", []), buckets=buckets, attenuation=attenuation, m=m)
                recalls.append(number(mean(chosen, "recall"), 4) if chosen else "—")
            body.append([buckets, number(attenuation, 0), minimal_window_length(buckets, attenuation), number(ratio, 2)] + recalls)
        out.append(table(["B", "A [dB]", "w", "ρ(1024)", "czułość m = 8", "m = 16", "m = 32"], body))
    if "B5" in results:
        rows = results["B5"]
        offset = "offset" if "offset" in rows[0] else "delta"
        stats = {c: summary(rows, [offset], c) for c in ["n99", "recall_99", "captured_ratio", "sct_snr_db", "mdct_top_m_snr_db"]}
        out.append("## B5 ton poza siatką\n")
        out.append(table(["ξ", "wsp. do 99%", "czułość", "energia przechw.", "SNR SCT [dB]", "SNR top-8 [dB]"], [
            [number(k[0], 2), number(stats["n99"][k][0], 2), number(stats["recall_99"][k][0], 3), number(stats["captured_ratio"][k][0], 4),
             number(stats["sct_snr_db"][k][0], 1), number(stats["mdct_top_m_snr_db"][k][0], 1)]
            for k in sorted(stats["n99"])
        ]))
    return out


def numbers_c(results: dict) -> list[str]:
    out = []
    if "C1" in results:
        rows = results["C1"]
        out.append("## C1 rzadkość nagrań (m = 8)\n")
        out.append(table(["klip", "energia top-8", "ramki ≥ 95%", "ramki ≥ 99%", "SNR top-8 [dB]", "SNR top-32 [dB]", "ramki"], [
            [clip_label(row["clip"]), number(100 * row["captured_energy"], 1) + "%", number(100 * row["frames_95"], 1) + "%", number(100 * row["frames_99"], 1) + "%",
             number(row["snr_db"], 1), number(where(rows, clip=row["clip"], m=32)[0]["snr_db"], 1), row["active_frames"]]
            for row in sorted(where(rows, m=8), key=lambda row: -row["frames_95"])
        ]))
    for experiment, label in [("C2", "C2 SCT na nagraniach"), ("C3", "C3 sygnały skrajne")]:
        if experiment not in results:
            continue
        name = "clip" if experiment == "C2" else "signal"
        out.append(f"## {label}\n\nRóżnica SNR = SNR MDCT-top-m − SNR SCT (cały sygnał); mediana różnic po ramkach osobno.\n\n")
        out.append(table(["sygnał", "m", "czułość", "p10", "energia przechw.", "SNR SCT [dB]", "SNR top-m [dB]", "różnica [dB]", "mediana po ramkach [dB]", "kandydaci"], [
            [clip_label(row[name]), row["m"], number(row["recall"], 3), number(row["recall_p10"], 3), number(row["captured_ratio"], 4), number(row["sct_snr_db"], 2),
             number(row["mdct_top_m_snr_db"], 2), number(row["mdct_top_m_snr_db"] - row["sct_snr_db"], 2), number(row["frame_snr_gap_db"], 2), number(row["candidates"], 0)]
            for row in sorted(results[experiment], key=lambda row: (row[name], row["m"]))
        ]))
    return out


def numbers_d(results: dict) -> list[str]:
    out = []
    if "D1" in results:
        rows = results["D1"]
        clips = sorted({row["clip"] for row in rows})
        targets = config.TARGETS_KBPS
        out.append("## D1 krzywe R-D: SNR [dB] (osiągnięta przepływność [kbit/s]); * = nasycenie\n")
        for clip in clips:
            out.append(f"\n### {clip_label(clip)}\n\n")
            body = []
            for name in config.CODEC_CONFIGS:
                cells = []
                for target in targets:
                    row = where(rows, clip=clip, config=name, target_kbps=target)[0]
                    cells.append(f"{number(row['snr_db'], 2)} ({number(row['bitrate_kbps'], 1)}){'*' if row['saturated'] else ''}")
                body.append([name] + cells)
            out.append(table(["konfiguracja"] + [str(t) for t in targets], body))

        # H3: a sparse configuration counts as better only if it beats MDCT by more than the margin at the same target
        out.append(f"\n### H3: najlepsza konfiguracja rzadka − MDCT (przy tej samej przepływności docelowej), próg {number(H3_MARGIN_DB)} dB\n\n")
        body, closest = [], {}
        for clip in clips:
            for target in targets:
                mdct = where(rows, clip=clip, config="MDCT", target_kbps=target)[0]["snr_db"]
                for family in ["MDCT-top", "SCT"]:
                    candidates = [row for row in where(rows, clip=clip, target_kbps=target) if row["config"].startswith(family + "-")]
                    best = max(candidates, key=lambda row: row["snr_db"])
                    gap = best["snr_db"] - mdct
                    if family == "SCT" and (family not in closest or gap > closest[family][0]):
                        closest[family] = (gap, clip_label(clip), target, best["config"])
                    if gap > -H3_MARGIN_DB:
                        body.append([clip_label(clip), target, best["config"], number(gap, 2), "wyżej" if gap > H3_MARGIN_DB else "równe"])
        out.append(table(["klip", "cel [kbit/s]", "konfiguracja", "różnica [dB]", "ocena"], body) if body else "brak punktów w progu\n")
        if "SCT" in closest:
            gap, clip, target, name = closest["SCT"]
            out.append(f"\nSCT najbliżej MDCT: {name}, {clip}, {target} kbit/s, {number(gap, 2)} dB\n")
    if "D1a" in results:
        out.extend(numbers_d1a(results["D1a"]))
    if "D2" in results:
        rows = results["D2"]
        out.append("\n## D2 MP3 i AAC: SNR [dB] (osiągnięta przepływność [kbit/s])\n\n")
        body = []
        for clip in sorted({row["clip"] for row in rows}):
            for codec in config.REFERENCE_CODECS:
                cells = [where(rows, clip=clip, codec=codec, target_kbps=t)[0] for t in config.REFERENCE_KBPS]
                body.append([clip_label(clip), codec] + [f"{number(row['snr_db'], 1)} ({number(row['bitrate_kbps'], 1)})" for row in cells])
            if "D1" in results:
                cells = [where(results["D1"], clip=clip, config="MDCT", target_kbps=t)[0] for t in config.REFERENCE_KBPS]
                body.append([clip_label(clip), "MDCT"] + [f"{number(row['snr_db'], 1)} ({number(row['bitrate_kbps'], 1)})" for row in cells])
        out.append(table(["klip", "kodek"] + [str(t) for t in config.REFERENCE_KBPS], body))
    if "D3" in results:
        rows = results["D3"]
        out.append("\n## D3 profil kodowania (32 kbit/s, mediany)\n\n")
        out.append(table(["klip", "konfiguracja", "analiza [s]", "dobór g [s]", "zapis [s]", "kodowanie [s]", "udział analizy"], [
            [clip_label(row["clip"]), row["config"], number(row["analysis_s"], 3), number(row["gain_s"], 3), number(row["writing_s"], 3),
             number(row["encode_s"], 2), number(100 * row["analysis_share"], 2) + "%"]
            for row in sorted(rows, key=lambda row: (row["clip"], row["config"]))
        ]))
    return out


def numbers_d1a(rows: list[dict]) -> list[str]:
    """H3 per SCT seed: the largest SNR difference over the unsaturated points of each clip."""
    measured = d1a_measured(rows)
    clips = sorted({row["clip"] for row in rows})
    seeds = sorted({row["seed"] for row in rows})
    out = [f"\n## D1a H3 przy {len(seeds)} ziarnach SCT: maks. (SNR MDCT-top-8 − SNR SCT-8) [dB] w punktach nienasyconych, próg {number(H3_MARGIN_DB)} dB\n\n"]
    body, passing = [], {}
    for clip in clips:
        chosen = where(measured, clip=clip)
        worst = {seed: max(row["snr_diff_db"] for row in where(chosen, seed=seed)) for seed in seeds}
        # spread between seeds at one target, the resolution of the H3 test
        spread = max(
            np.ptp([row["snr_diff_db"] for row in where(chosen, target_kbps=target)])
            for target in sorted({row["target_kbps"] for row in chosen})
        )
        passing[clip] = sum(value <= H3_MARGIN_DB for value in worst.values())
        targets = ", ".join(str(t) for t in sorted({row["target_kbps"] for row in chosen}))
        body.append([clip_label(clip)] + [number(worst[seed], 3) for seed in seeds] + [f"{passing[clip]}/{len(seeds)}", number(spread, 3), targets])
    out.append(table(["klip"] + [f"ziarno {seed}" for seed in seeds] + ["w progu", "rozstęp w punkcie", "punkty [kbit/s]"], body))
    always = [clip_label(clip) for clip in clips if passing[clip] == len(seeds)]
    never = [clip_label(clip) for clip in clips if passing[clip] == 0]
    mixed = [f"{clip_label(clip)} ({passing[clip]}/{len(seeds)})" for clip in clips if 0 < passing[clip] < len(seeds)]
    out.append(f"\nW progu przy każdym ziarnie: {', '.join(always) or '—'}. Przy żadnym: {', '.join(never) or '—'}. Zależnie od ziarna: {', '.join(mixed) or '—'}.\n")
    out.append(f"Różnica SNR w punktach nienasyconych: {number(min(row['snr_diff_db'] for row in measured), 2)}--{number(max(row['snr_diff_db'] for row in measured), 2)} dB.\n")
    return out


def select(target: str) -> list[str]:
    """Same choice as experiments.run.select; not imported, so the check runs without pytest."""
    if target == "all":
        return EXPERIMENTS
    chosen = [name for name in EXPERIMENTS if name == target or name[0] == target]
    if not chosen:
        raise ValueError(f"unknown target '{target}', expected 'all', A, B, C, D or one of {EXPERIMENTS}")
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the newest result CSVs")
    parser.add_argument("target", nargs="?", default="all", help="'all' (default), A, B, C, D, or an experiment id such as B3")
    parser.add_argument("-v", "--verbose", action="store_true", help="print passed checks too")
    args = parser.parse_args()
    try:
        chosen = select(args.target)
    except ValueError as error:
        parser.error(str(error))

    report, results, paths = Report(args.verbose), {}, {}
    for experiment in chosen:
        try:
            paths[experiment] = results_io.latest(experiment)
        except FileNotFoundError as error:
            print(f"SKIP  {experiment:<6} {error}")
            continue
        results[experiment] = results_io.load_rows(paths[experiment])
        print(f"----  {experiment:<6} {paths[experiment]}")

    for experiment, rows in results.items():
        if experiment == "A":
            check_a(report, rows)
            continue
        check_structure(report, experiment, rows)
        if experiment in ("B1", "B2", "B3", "B4"):
            check_synthetic(report, experiment, rows)
        checks = {"B5": check_b5, "C1": check_c1, "C2": check_c2, "C3": check_c3, "D1": check_d1, "D1a": check_d1a, "D2": check_d2, "D3": check_d3}
        if experiment in checks:
            checks[experiment](report, rows)
        check_previous(report, experiment)
    check_agreement(report, results)
    if "B4" in results:
        results["B4_stages"] = check_b4_stages(report, results["B4"])
        results["B4_attenuation"] = check_attenuation(report, results["B4"])

    stamps = sorted(path.stem.split("_", 1)[1] for path in paths.values())
    if stamps:
        out = results_io.RESULTS / "check" / f"liczby_{stamps[-1]}.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        sources = "\n".join(f"- {e}: `{p.name}`" for e, p in paths.items())
        text = f"# Liczby kluczowe do rozdziału 6\n\nŹródła:\n{sources}\n\nŚrednie po ziarnach jak na rysunkach (style.summary).\n\n"
        text += "\n".join(numbers_b(results) + numbers_c(results) + numbers_d(results))
        out.write_text(text)
        print(f"\nliczby: {out}")

    print(f"\n{report.counts['PASS']} PASS, {report.counts['WARN']} WARN, {report.counts['FAIL']} FAIL")
    sys.exit(1 if report.counts["FAIL"] else 0)


if __name__ == "__main__":
    main()
