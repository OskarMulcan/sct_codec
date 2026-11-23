"""Co-authored with Claude Opus 5.5"""

from math import ceil, log2

import numpy as np
import pytest

from src import opcount
from src.codec.codec import Codec
from src.codec.codec_config import CodecConfig
from src.codec.algorithm.mdct import MDCT
from src.codec.algorithm.mdct_top_m import MdctTopM
from src.codec.algorithm.sct import SCT
from tests.common import N, SAMPLE_RATE, harmonic

SCT_STAGES = ["sct_hash", "sct_fft", "sct_locate"]


def _mismatch(ops, expected: dict[str, dict[str, int]]) -> int:
    return sum(abs(ops.get(stage, kind) - count) for stage, kinds in expected.items() for kind, count in kinds.items())


def _count(algorithm, x):
    with opcount.counting() as ops:
        spectra = algorithm.transform(x)
    return ops, len(spectra)


@pytest.mark.verification("A6")
def test_mdct_counts_match_formula(measure):
    ops, frames = _count(MDCT(N), np.random.default_rng(0).standard_normal(5 * N))
    fast = opcount.fast_dct_iv(N)
    expected = {
        "window_fold": {"mul": 2 * N * frames, "add": N * frames},
        "dct_iv": {"mul": fast["mul"] * frames, "add": fast["add"] * frames},
    }
    measure("count_mismatch", _mismatch(ops, expected), 0)
    assert ops.stages() == ["dct_iv", "window_fold"]
    for stage, kinds in expected.items():
        for kind, count in kinds.items():
            assert ops.get(stage, kind) == count, (stage, kind)


def test_mdct_counts_do_not_depend_on_the_signal():
    a, _ = _count(MDCT(N), np.zeros(5 * N))
    b, _ = _count(MDCT(N), np.random.default_rng(1).standard_normal(5 * N))
    assert a.as_dict() == b.as_dict()


@pytest.mark.verification("A6")
def test_top_m_is_mdct_plus_selection():
    x = np.random.default_rng(2).standard_normal(5 * N)
    dense, frames = _count(MDCT(N), x)
    top, _ = _count(MdctTopM(N, 8), x)
    assert top.flops() == dense.flops()
    assert top.get("select", "compare") == frames * N


def test_sct_round_stages_scale_with_rounds():
    x = harmonic(0.3)
    three, frames = _count(SCT(N, rounds=3), x)
    nine, _ = _count(SCT(N, rounds=9), x)
    for stage in SCT_STAGES:
        for kind in opcount.KINDS:
            assert nine.get(stage, kind) == 3 * three.get(stage, kind)
    w = len(SCT(N)._filter.offsets)
    assert nine.get("sct_hash", "reads") == 9 * w * frames
    assert nine.get("sct_fft", "mul") == 9 * frames * opcount.fft(128)["mul"]


def test_sct_estimate_follows_candidates():
    sct = SCT(N)
    x = harmonic(0.3)
    ops, _ = _count(sct, x)
    candidates = sum(frame.candidate_count for frame in sct.transform_frames(x))
    assert ops.get("sct_estimate", "mul") == 9 * sct.rounds * candidates
    assert "dct_iv" not in ops.stages()


SCT_SETTINGS = [
    {"n": N},
    {"n": N, "estimation_rounds": 9},
    {"n": 4096, "buckets": 512, "attenuation": 80.0},
]


@pytest.mark.verification("A6")
@pytest.mark.parametrize("settings", SCT_SETTINGS)
def test_sct_counts_match_closed_form(settings, measure):
    sct = SCT(**settings)
    n = sct.n
    x = harmonic(0.3)
    with opcount.counting() as ops:
        frames = sct.transform_frames(x)
    f, b, rounds = len(frames), sct.buckets, sct.rounds
    hashes = rounds + sct.estimation_rounds
    estimation = sct.estimation_rounds or rounds
    w = len(sct._filter.offsets)
    candidates = sum(frame.candidate_count for frame in frames)
    log_b = b.bit_length() - 1
    expected = {
        "window_fold": {"mul": 2 * n * f, "add": n * f},
        "sct_hash": {"mul": hashes * w * f, "add": hashes * (w - b) * f, "reads": hashes * w * f},
        "sct_fft": {"mul": hashes * f * 2 * b * log_b, "add": hashes * f * 3 * b * log_b},
        "sct_locate": {"mul": rounds * f * 2 * b, "add": rounds * f * b, "compare": rounds * f * b},
        "sct_estimate": {"mul": 9 * estimation * candidates, "add": 3 * estimation * candidates},
        "sct_median": {"compare": candidates * estimation * ceil(log2(estimation))},
        "select": {"compare": sum(frame.candidate_count for frame in frames if frame.candidate_count > 1)},
    }
    measure("count_mismatch", _mismatch(ops, expected), 0)
    assert ops.stages() == sorted(expected)
    for stage, kinds in expected.items():
        for kind, count in kinds.items():
            assert ops.get(stage, kind) == count, (stage, kind)


@pytest.mark.verification("A6")
def test_encoding_is_unchanged_by_counting():
    codec = Codec(CodecConfig(algorithm="sct"))
    x = harmonic(0.5)
    plain = codec.encode(x, SAMPLE_RATE, global_gain=-20.0)
    with opcount.counting():
        counted = codec.encode(x, SAMPLE_RATE, global_gain=-20.0)
    assert plain == counted
