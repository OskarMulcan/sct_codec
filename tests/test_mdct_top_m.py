"""Co-authored with Claude Opus 5.5"""

import numpy as np
import pytest

from src.codec.codec import Codec
from src.codec.codec_config import CodecConfig
from src.codec.algorithm.mdct import MDCT
from src.codec.algorithm.mdct_top_m import MdctTopM
from src.codec.algorithm.sct import SCT
from tests.common import N, assert_decoder_matches_encoder, harmonic


@pytest.mark.parametrize("m", [1, 8, 64])
def test_keeps_the_m_largest_coefficients(m):
    x = np.random.default_rng(0).standard_normal(4 * N)
    for sparse, dense in zip(MdctTopM(N, m).transform(x), MDCT(N).transform(x)):
        assert sparse.n == N and len(sparse.indices) == m
        assert len(np.unique(sparse.indices)) == m
        np.testing.assert_array_equal(sparse.values, dense.values[sparse.indices])
        dropped = np.delete(np.abs(dense.values), sparse.indices)
        assert np.abs(sparse.values).min() >= dropped.max()


def test_m_equal_to_n_is_the_full_mdct():
    x = np.random.default_rng(1).standard_normal(3 * N)
    top = MdctTopM(N, N)
    np.testing.assert_array_equal(top.inverse_transform(top.transform(x), len(x)), MDCT(N).inverse_transform(MDCT(N).transform(x), len(x)))


def test_ties_are_broken_by_position():
    spectrum = MdctTopM(8, 2)._top_m(MDCT(8).transform(np.zeros(8))[0])
    np.testing.assert_array_equal(np.sort(spectrum.indices), [6, 7])


def test_is_at_least_as_good_as_sct():
    x = harmonic(1.0)
    exact = MDCT(N).transform(x)
    for dense, top, sct in zip(exact, MdctTopM(N, 8).transform(x), SCT(N, m=8).transform(x)):
        top_error = np.sum((dense.to_dense() - top.to_dense()) ** 2)
        sct_error = np.sum((dense.to_dense() - sct.to_dense()) ** 2)
        assert top_error <= sct_error + 1e-12 * np.sum(dense.values ** 2)


@pytest.mark.parametrize("m", [0, N + 1])
def test_rejects_invalid_m(m):
    with pytest.raises(ValueError):
        MdctTopM(N, m)


@pytest.mark.verification("A3")
def test_codec_round_trip_is_bit_exact(measure):
    codec = Codec(CodecConfig(algorithm="mdct_top_m", algorithm_params={"m": 16}))
    assert_decoder_matches_encoder(codec, harmonic(1.0), -40.0, measure)
