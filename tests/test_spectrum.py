"""Co-authored with Claude Opus 5.5"""

import numpy as np
import pytest

from src.codec.spectrum import Spectrum


def test_from_dense_round_trip():
    values = np.array([0.5, -1.0, 2.0])
    spectrum = Spectrum.from_dense(values)
    np.testing.assert_array_equal(spectrum.indices, [0, 1, 2])
    np.testing.assert_array_equal(spectrum.to_dense(), values)


def test_sparse_to_dense():
    spectrum = Spectrum(np.array([2, 5]), np.array([1.5, -3.0]), 8)
    np.testing.assert_array_equal(spectrum.to_dense(), [0, 0, 1.5, 0, 0, -3.0, 0, 0])


@pytest.mark.parametrize("indices, values", [
    ([1, 2], [1.0]),
    ([3, 3], [1.0, 2.0]),
    ([-1], [1.0]),
    ([8], [1.0]),
])
def test_rejects_inconsistent_input(indices, values):
    with pytest.raises(ValueError):
        Spectrum(np.array(indices), np.array(values), 8)
