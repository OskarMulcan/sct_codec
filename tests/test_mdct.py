"""Co-authored with Claude Opus 5.5"""

import numpy as np
import pytest

from src.codec.spectrum import Spectrum
from src.codec.algorithm import algorithm_helpers
from src.codec.algorithm.mdct import MDCT
from tests.common import N, SAMPLE_RATE, dct_iv_matrix


@pytest.fixture(scope="module")
def mdct():
    return MDCT(N)


@pytest.mark.verification("A1")
@pytest.mark.parametrize("length", [44100, 1024, 2048, 1025, 1, 0])
def test_perfect_reconstruction(mdct, length, measure):
    x = np.random.default_rng(0).uniform(-1, 1, length)
    y = mdct.inverse_transform(mdct.transform(x), length)
    measure("max_abs_error", np.max(np.abs(y - x), initial=0.0), 1e-10)
    assert y.shape == x.shape
    np.testing.assert_allclose(y, x, rtol=0, atol=1e-10)


@pytest.mark.verification("A1")
@pytest.mark.parametrize("n", [512, 2048])
def test_perfect_reconstruction_at_other_frame_sizes(n, measure):
    x = np.random.default_rng(0).uniform(-1, 1, 20 * n + 7)
    mdct = MDCT(n)
    y = mdct.inverse_transform(mdct.transform(x), len(x))
    measure("max_abs_error", np.max(np.abs(y - x)), 1e-10)
    np.testing.assert_allclose(y, x, rtol=0, atol=1e-10)


def test_silence(mdct):
    x = np.zeros(5000)
    assert not mdct.inverse_transform(mdct.transform(x), len(x)).any()


def test_spectra_are_dense_and_energy_preserving(mdct):
    x = np.random.default_rng(1).standard_normal(10 * N)
    spectra = mdct.transform(x)
    assert len(spectra) == 11
    for spectrum in spectra:
        assert spectrum.n == N
        np.testing.assert_array_equal(spectrum.indices, np.arange(N))
    energy = sum(np.sum(spectrum.values ** 2) for spectrum in spectra)
    assert energy == pytest.approx(np.sum(x ** 2), rel=1e-10)


def test_pure_tone_lands_in_its_bin(mdct):
    fs, k = SAMPLE_RATE, 100
    freq = (k + 0.5) * fs / (2 * N)
    x = np.sin(2 * np.pi * freq * np.arange(20 * N) / fs)
    middle = mdct.transform(x)[10].to_dense()
    assert np.argmax(np.abs(middle)) in (k - 1, k, k + 1)


def test_inverse_accepts_sparse_spectra(mdct):
    x = np.random.default_rng(2).standard_normal(4 * N)
    sparse = []
    for spectrum in mdct.transform(x):
        top = algorithm_helpers.largest_m_positions(spectrum.values, 64)
        sparse.append(Spectrum(top, spectrum.values[top], spectrum.n))
    y = mdct.inverse_transform(sparse, len(x))
    assert y.shape == x.shape
    assert np.all(np.isfinite(y))


def test_rejects_stereo(mdct):
    with pytest.raises(ValueError):
        mdct.transform(np.zeros((100, 2)))


def test_window_is_built_once_and_read_only():
    assert algorithm_helpers.window(N) is algorithm_helpers.window(N)
    with pytest.raises(ValueError):
        algorithm_helpers.window(N)[0] = 1.0


@pytest.mark.verification("A1")
@pytest.mark.parametrize("n", [2, 4, 8, 256, 1024, 4096])
def test_fast_dct_iv_matches_the_definition(n, measure):
    x = np.random.default_rng(n).standard_normal((3, n))
    fast, definition = algorithm_helpers.dct_iv(x), x @ dct_iv_matrix(n)
    measure("max_abs_error", np.max(np.abs(fast - definition)), 1e-10)
    np.testing.assert_allclose(fast, definition, rtol=0, atol=1e-10)


@pytest.mark.verification("A1")
@pytest.mark.parametrize("n", [64, 1024])
def test_mdct_matches_the_explicit_formula(n, measure):
    x = np.random.default_rng(n).standard_normal(5 * n)
    t, j = np.arange(2 * n), np.arange(n)
    basis = np.sqrt(2 / n) * np.cos(np.pi / n * np.outer(t + 0.5 + n / 2, j + 0.5))
    frames = algorithm_helpers.to_frames(x, n) * algorithm_helpers.window(n)
    fast = np.array([spectrum.values for spectrum in MDCT(n).transform(x)])
    measure("max_abs_error", np.max(np.abs(fast - frames @ basis)), 1e-10)
    np.testing.assert_allclose(fast, frames @ basis, rtol=0, atol=1e-10)


def test_fast_dct_iv_is_self_inverse_and_keeps_shape():
    x = np.random.default_rng(5).standard_normal((2, 3, 512))
    y = algorithm_helpers.dct_iv(x)
    assert y.shape == x.shape
    np.testing.assert_allclose(algorithm_helpers.dct_iv(y), x, atol=1e-12)
    np.testing.assert_allclose(algorithm_helpers.dct_iv(x[0, 0]), y[0, 0], atol=1e-12)


@pytest.mark.parametrize("n", [1000, 768, 1])
def test_fast_dct_iv_rejects_n_that_is_not_a_power_of_two(n):
    with pytest.raises(ValueError, match="power of two"):
        algorithm_helpers.dct_iv(np.zeros(n))
    with pytest.raises(ValueError, match="power of two"):
        MDCT(n)


@pytest.mark.parametrize("n", [1023, 0])
def test_imdct_rejects_bad_n(n):
    with pytest.raises(ValueError):
        algorithm_helpers.imdct([], n, 0)


def test_imdct_rejects_spectrum_of_wrong_size(mdct):
    with pytest.raises(ValueError, match="expected 512"):
        algorithm_helpers.imdct(mdct.transform(np.zeros(2048)), 512, 2048)
