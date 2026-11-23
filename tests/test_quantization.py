"""Co-authored with Claude Opus 5.5"""

import numpy as np

from src.codec.quantization.power_law_quantizer import PowerLawQuantizer
from src.codec.quantization.quantized_frame import QuantizedFrame
from src.codec.spectrum import Spectrum
from tests.common import N


def test_values_on_the_grid_round_trip_exactly():
    quantizer = PowerLawQuantizer()
    gain = -10.0
    levels = np.arange(-20, 21)
    values = np.sign(levels) * np.abs(levels) ** (4 / 3) * 2 ** (gain / 4)
    frame = quantizer.quantize(Spectrum.from_dense(np.resize(values, N)), gain)
    np.testing.assert_array_equal(frame.values, np.resize(levels, N))
    np.testing.assert_allclose(quantizer.dequantize(frame, gain).to_dense(), np.resize(values, N), rtol=1e-12)


def test_rounding_offset_of_the_mp3_quantizer():
    quantizer = PowerLawQuantizer()
    y = np.array([2.0, 2.59, 2.60, 3.0])
    frame = quantizer.quantize(Spectrum.from_dense(np.resize(y ** (4 / 3), N)), 0.0)
    np.testing.assert_array_equal(frame.values[:4], [2, 2, 3, 3])


def test_four_gain_units_double_the_step():
    quantizer = PowerLawQuantizer()
    frame = QuantizedFrame(np.resize(np.array([0, 1, -3, 7]), N))
    coarse, fine = quantizer.dequantize(frame, 4.0).to_dense(), quantizer.dequantize(frame, 0.0).to_dense()
    np.testing.assert_allclose(coarse, 2 * fine, rtol=1e-12)


def test_one_step_for_every_coefficient():
    quantizer = PowerLawQuantizer()
    values = np.full(N, 3.0)
    frame = quantizer.quantize(Spectrum.from_dense(values), -6.0)
    assert np.all(frame.values == frame.values[0])


def test_silent_frame_quantizes_to_zeros():
    frame = PowerLawQuantizer().quantize(Spectrum.from_dense(np.zeros(N)), 0.0)
    assert not frame.values.any() and frame.is_silent()
