"""Co-authored with Claude Opus 5.5"""

import numpy as np

from src.codec.codec import Codec

N = 1024
SAMPLE_RATE = 44100


def harmonic(seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return sum(0.5 / h * np.sin(2 * np.pi * 220 * h * t + h) for h in range(1, 9))


def dct_iv_matrix(n: int) -> np.ndarray:
    k = np.arange(n) + 0.5
    return np.sqrt(2.0 / n) * np.cos(np.pi / n * np.outer(k, k))


def reconstruct(codec: Codec, samples: np.ndarray, global_gain: float) -> np.ndarray:
    spectra = codec.algorithm.transform(samples)
    dequantized = [codec.quantizer.dequantize(codec.quantizer.quantize(spectrum, global_gain), global_gain) for spectrum in spectra]
    return codec.algorithm.inverse_transform(dequantized, len(samples))


def assert_decoder_matches_encoder(codec: Codec, x: np.ndarray, global_gain: float, measure) -> np.ndarray:
    decoded, sample_rate = Codec.decode(codec.encode(x, SAMPLE_RATE, global_gain=global_gain))
    expected = reconstruct(codec, x, global_gain)
    measure("max_abs_error", np.max(np.abs(decoded - expected), initial=0.0), 0.0)
    assert sample_rate == SAMPLE_RATE
    assert decoded.shape == x.shape
    np.testing.assert_array_equal(decoded, expected)
    return decoded
