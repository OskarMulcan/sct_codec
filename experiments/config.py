"""Co-authored with Claude Opus 5.5"""

from itertools import product
from pathlib import Path

from src.codec.algorithm.sct import minimal_window_length

SAMPLE_RATE = 44100
N = 1024
BUCKETS = 128
M = 8
D = 2
ROUNDS = 9
ATTENUATION = 140.0
ESTIMATION_ROUNDS = 0
SNR_DB = 60.0
SNR_CEILING_DB = 100.0

SEEDS = range(20)
FRAMES_PER_SEED = 50
B4_SEEDS = range(5)

EXPERIMENT_IDS = {"B1": 1, "B2": 2, "B3": 3, "B4": 4, "B5": 5}

AUDIO = Path("audio")
CLIPS = sorted(path.name for path in AUDIO.glob("*.wav"))

# None means the whole file
CLIP_SECONDS = 60.0

SILENCE_DB = -60.0
SCT_SEED = 0

# SCT settings for every experiment (B, C, D); B grid points override some of them
SCT_PARAMS = {
    "buckets": BUCKETS,
    "attenuation": ATTENUATION,
    "d": D,
    "rounds": ROUNDS,
    "estimation_rounds": ESTIMATION_ROUNDS,
    "seed": SCT_SEED,
}

STRESS_SIGNALS = ["clicks", "white_noise", "silence"]
STRESS_SECONDS = 10.0

CODEC_CONFIGS = {
    "MDCT": {"algorithm": "mdct"},
    "MDCT-top-8": {"algorithm": "mdct_top_m", "m": 8},
    "MDCT-top-16": {"algorithm": "mdct_top_m", "m": 16},
    "MDCT-top-32": {"algorithm": "mdct_top_m", "m": 32},
    "SCT-8": {"algorithm": "sct", "m": 8, **SCT_PARAMS},
    "SCT-16": {"algorithm": "sct", "m": 16, **SCT_PARAMS},
    "SCT-32": {"algorithm": "sct", "m": 32, **SCT_PARAMS},
}
TARGETS_KBPS = [2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]
REFERENCE_CODECS = ["mp3", "aac"]
REFERENCE_KBPS = [32, 64, 128]
LISTENING_CONFIGS = ["MDCT", "MDCT-top-16", "SCT-16"]
LISTENING_KBPS = 32
PROFILE_CONFIGS = ["MDCT", "SCT-8", "SCT-16"]
PROFILE_KBPS = 32
PROFILE_REPEATS = 5
# D1a: SCT-8 against MDCT-top-8 with several SCT seeds, at the targets where m = 8 is not yet saturated
D1A_CONFIG = "SCT-8"
D1A_REFERENCE = "MDCT-top-8"
D1A_SEEDS = range(5)
D1A_KBPS = [2, 4, 6, 8, 12, 16]


def _with_seeds(points: list[dict], seeds: range = SEEDS) -> list[dict]:
    return [{**point, "seed": seed} for point in points for seed in seeds]


def _b1_points() -> list[dict]:
    # every B x attenuation pair whose minimal flat window fits in the 4N extension; (256, 140 dB) does not
    arms = [
        (buckets, attenuation)
        for buckets, attenuation in product([64, 128, 256], [80.0, 140.0])
        if minimal_window_length(buckets, attenuation) <= 4 * N
    ]
    ms = [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64]
    return [
        {"n": N, "m": m, "buckets": buckets, "attenuation": attenuation, "d": D, "rounds": ROUNDS, "snr_db": SNR_DB}
        for (buckets, attenuation), m in product(arms, ms)
        if 2 * D * m <= buckets
    ]


def _b2_points() -> list[dict]:
    # None = no noise at all
    levels = [float(snr) for snr in range(0, 61, 5)] + [None]
    return [{"n": N, "m": M, "buckets": BUCKETS, "attenuation": ATTENUATION, "snr_db": snr} for snr in levels]


def _b3_points() -> list[dict]:
    return [
        {"n": N, "m": M, "buckets": BUCKETS, "rounds": rounds, "d": d, "attenuation": attenuation, "estimation_rounds": fresh, "snr_db": SNR_DB}
        for rounds, d, attenuation, fresh in product([3, 5, 7, 9, 13], [1, 2, 3], [60.0, 80.0, 140.0], [0, 9])
    ]


def _b4_points() -> list[dict]:
    fixed = [{"series": "fixed_B", "n": n, "buckets": 128} for n in [1024, 2048, 4096, 8192, 16384]]
    scaled = [{"series": "scaled_B", "n": n, "buckets": n // 8} for n in [512, 1024, 2048, 4096, 8192]]
    return [{**point, "m": M, "attenuation": ATTENUATION, "snr_db": SNR_DB} for point in fixed + scaled]


def _b5_points() -> list[dict]:
    # offset xi in bins: 0 = on the basis frequency of bin k0, +-0.5 = halfway to a neighbour
    offsets = [round(-0.5 + 0.05 * i, 2) for i in range(21)]
    return [
        {"n": N, "m": M, "buckets": BUCKETS, "attenuation": ATTENUATION, "offset": offset, "frames": FRAMES_PER_SEED, "k0": 100}
        for offset in offsets
    ]


def real_clip_grids(clips: list[str]) -> dict[str, list[dict]]:
    return {
        "C1": [{"clip": clip, "m": m} for clip, m in product(clips, [4, 8, 16, 32, 64, 128, 256])],
        "C2": [{"clip": clip, "m": m} for clip, m in product(clips, [8, 16, 32])],
        "D1": [
            {"clip": clip, "config": name, "target_kbps": target}
            for clip, name, target in product(clips, CODEC_CONFIGS, TARGETS_KBPS)
        ],
        "D1a": [
            {"clip": clip, "seed": seed, "target_kbps": target}
            for clip, seed, target in product(clips, D1A_SEEDS, D1A_KBPS)
        ],
        "D2": [
            {"clip": clip, "codec": codec, "target_kbps": target}
            for clip, codec, target in product(clips, REFERENCE_CODECS, REFERENCE_KBPS)
        ],
        "D3": [{"clip": clip, "config": name} for clip, name in product(clips, PROFILE_CONFIGS)],
        "D4": [{"clip": clip, "config": name} for clip, name in product(clips, ["reference"] + LISTENING_CONFIGS)],
    }


GRIDS = {
    "B1": _with_seeds(_b1_points()),
    "B2": _with_seeds(_b2_points()),
    "B3": _with_seeds(_b3_points()),
    "B4": _with_seeds(_b4_points(), B4_SEEDS),
    "B5": _with_seeds(_b5_points()),
    "C3": [{"signal": signal, "m": m} for signal, m in product(STRESS_SIGNALS, [8, 16])],
    **real_clip_grids(CLIPS),
}
