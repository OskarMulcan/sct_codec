"""Co-authored with Claude Opus 5.5"""

import numpy as np
import pytest

from src import metrics
from src.codec.codec import Codec
from src.codec.codec_config import CodecConfig
from src.codec.algorithm import algorithm_helpers
from src.codec.algorithm.mdct import MDCT
from src.codec.algorithm.mdct_top_m import MdctTopM
from src.codec.algorithm.sct import SCT, minimal_window_length
from tests.common import N, SAMPLE_RATE, assert_decoder_matches_encoder, dct_iv_matrix, harmonic

FRAME_SIZES = [
    (512, {"m": 4, "buckets": 64}),
    (1024, {}),
    (2048, {})
]


@pytest.fixture(scope="module")
def sct():
    return SCT(N)


@pytest.fixture(scope="module")
def mdct():
    return MDCT(N)


def _sparse_frames(count: int, m: int, seed: int):
    rng = np.random.default_rng(seed)
    basis = dct_iv_matrix(N)
    for _ in range(count):
        coefficients = np.zeros(N)
        support = rng.choice(N, m, replace=False)
        coefficients[support] = rng.uniform(0.5, 2, m) * rng.choice([-1, 1], m)
        yield coefficients, basis @ coefficients + 1e-3 * rng.standard_normal(N)


@pytest.mark.verification("A2")
@pytest.mark.parametrize("n, params", FRAME_SIZES)
def test_symmetric_samples_have_dct_iv_on_odd_bins(n, params, measure):
    folded = np.random.default_rng(0).standard_normal(n)
    spectrum = np.fft.fft(SCT(n, **params)._symmetric_samples(folded, np.arange(4 * n)))
    bins = 2 * np.arange(n) + 1
    expected = 4 * np.exp(1j * np.pi * bins / (4 * n)) * (dct_iv_matrix(n) @ folded) / np.sqrt(2 / n)
    measure("max_abs_error", max(np.abs(spectrum[bins] - expected).max(), np.abs(spectrum[::2]).max()), 1e-9)
    np.testing.assert_allclose(spectrum[bins], expected, rtol=0, atol=1e-9)
    assert np.abs(spectrum[::2]).max() < 1e-9


FILTER_SETTINGS = [
    (buckets, attenuation)
    for buckets in (64, 128, 256)
    for attenuation in (60.0, 80.0, 140.0)
    if minimal_window_length(buckets, attenuation) <= 4 * N
]


@pytest.mark.verification("A7")
@pytest.mark.parametrize("buckets, attenuation", FILTER_SETTINGS)
def test_bucket_filter_meets_its_design(buckets, attenuation, measure):
    sct = SCT(N, m=4, buckets=buckets, attenuation=attenuation)
    n = sct.dft_size
    response = sct._filter.response
    distance = np.abs(np.fft.fftfreq(n, 1 / n))
    delta = 10 ** (-attenuation / 20)
    deviation = max(np.abs(response[distance <= n / (2 * buckets)] - 1).max(), np.abs(response[distance >= n / buckets]).max())
    measure("deviation_over_delta", deviation / delta, 1.0)
    assert deviation <= delta


def test_recall_on_sparse_frames(sct):
    rng = np.random.default_rng(1)
    recalls = []
    for coefficients, folded in _sparse_frames(60, sct.m, seed=1):
        found = sct.transform_frame(folded, rng).spectrum
        recalls.append(np.mean(coefficients[found.indices] != 0))
    assert np.mean(recalls) >= 0.9


def test_estimates_are_accurate(sct):
    rng = np.random.default_rng(2)
    errors = []
    for coefficients, folded in _sparse_frames(60, sct.m, seed=2):
        found = sct.transform_frame(folded, rng).spectrum
        true = coefficients[found.indices]
        hit = true != 0
        errors.extend(np.abs(found.values[hit] - true[hit]) / np.abs(true[hit]))
    assert np.median(errors) < 0.01


def test_recall_on_harmonic_audio(sct, mdct):
    x = harmonic(1.0)
    sparse = sct.transform(x)[2:-2]
    dense = mdct.transform(x)[2:-2]
    recalls = [
        np.isin(s.indices, algorithm_helpers.largest_m_positions(d.values, sct.m)).mean()
        for s, d in zip(sparse, dense)
    ]
    assert np.mean(recalls) >= 0.9


def test_reconstruction_close_to_mdct_top_m(sct, mdct):
    x = harmonic(1.0)
    top_m_snr = metrics.snr(x, mdct.inverse_transform(MdctTopM(N, sct.m).transform(x), len(x)))
    sct_snr = metrics.snr(x, sct.inverse_transform(sct.transform(x), len(x)))
    assert sct_snr > top_m_snr - 1.0


def test_spectra_hold_m_coefficients(sct):
    frames = sct.transform_frames(harmonic(0.2))
    assert all(f.spectrum.n == N and len(f.spectrum.indices) == sct.m for f in frames)
    assert all(f.candidate_count >= sct.m for f in frames)


def test_deterministic_for_a_seed(sct):
    x = harmonic(0.3)
    first, second = sct.transform(x), sct.transform(x)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a.indices, b.indices)
        np.testing.assert_array_equal(a.values, b.values)


def test_silence(sct):
    x = np.zeros(5000)
    assert not sct.inverse_transform(sct.transform(x), len(x)).any()


@pytest.mark.parametrize("kwargs", [{"n": 1000}, {"m": 40}, {"buckets": 100}, {"n": 512}])
def test_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        SCT(**kwargs)


def test_smaller_frames_with_scaled_buckets():
    sct = SCT(512, m=4, buckets=64)
    x = harmonic(0.5)
    assert len(sct.transform(x)) == len(MDCT(512).transform(x))


@pytest.mark.verification("A3")
def test_codec_round_trip_is_bit_exact(measure):
    codec = Codec(CodecConfig(algorithm="sct", algorithm_params={"m": 8}))
    assert_decoder_matches_encoder(codec, harmonic(1.0), -40.0, measure)


@pytest.mark.parametrize("target", [6000, 12000])
def test_codec_rate_control_with_sct(target):
    codec = Codec(CodecConfig(algorithm="sct"))
    x = harmonic(2.0)
    data = codec.encode(x, SAMPLE_RATE, target_bitrate=target)
    assert metrics.bitrate(data, len(x), SAMPLE_RATE) == pytest.approx(target, rel=0.01)


@pytest.mark.verification("A3")
@pytest.mark.parametrize("n, params", FRAME_SIZES)
def test_sct_streams_decode_at_every_frame_size(n, params, measure):
    codec = Codec(CodecConfig(algorithm="sct", n=n, algorithm_params=params))
    assert_decoder_matches_encoder(codec, harmonic(1.0), -40.0, measure)


@pytest.mark.verification("A5")
@pytest.mark.parametrize("n, params", FRAME_SIZES)
def test_coefficient_error_energy_equals_time_error_energy(n, params, measure):
    x = harmonic(1.0) + 0.01 * np.random.default_rng(0).standard_normal(SAMPLE_RATE)
    mdct = MDCT(n)
    exact = mdct.transform(x)
    sparse = SCT(n, **params).transform(x)
    sparse = [exact[0], *sparse[1:-1], exact[-1]]
    coefficient_error = sum(np.sum((a.to_dense() - b.to_dense()) ** 2) for a, b in zip(sparse, exact))
    length = len(exact) * n
    time_error = np.sum((mdct.inverse_transform(sparse, length) - mdct.inverse_transform(exact, length)) ** 2)
    measure("rel_energy_difference", abs(time_error - coefficient_error) / coefficient_error, 1e-12)
    assert coefficient_error > 0
    assert time_error == pytest.approx(coefficient_error, rel=1e-12, abs=0)


def test_sct_uses_the_shared_framing(sct):
    x = harmonic(0.2)
    frames = algorithm_helpers.to_frames(x, N)
    assert len(sct.transform(x)) == len(MDCT(N).transform(x)) == len(frames)


def test_sct_and_mdct_share_one_inverse(sct, mdct):
    x = harmonic(0.2)
    spectra = sct.transform(x)
    np.testing.assert_array_equal(sct.inverse_transform(spectra, len(x)), mdct.inverse_transform(spectra, len(x)))


def test_fresh_estimation_rounds_are_as_accurate():
    sct = SCT(N, estimation_rounds=9)
    rng = np.random.default_rng(2)
    errors = []
    for coefficients, folded in _sparse_frames(30, sct.m, seed=2):
        found = sct.transform_frame(folded, rng).spectrum
        hit = coefficients[found.indices] != 0
        errors.extend(np.abs(found.values[hit] - coefficients[found.indices][hit]) / np.abs(coefficients[found.indices][hit]))
    assert np.median(errors) < 0.01
