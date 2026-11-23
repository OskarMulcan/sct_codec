from functools import cache
from math import ceil

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from src import opcount
from src.codec.spectrum import Spectrum

IMDCT_BLOCK_FRAMES = 256


@cache
def window(n: int) -> np.ndarray:
    _validate_n(n)
    values = np.sin(np.pi / (2 * n) * (np.arange(2 * n) + 0.5))
    values.setflags(write=False)
    return values


@cache
def _dct_iv_twiddles(n: int) -> tuple[np.ndarray, np.ndarray]:
    _validate_n(n)
    t = np.arange(n // 2)
    # the orthonormal scale sqrt(2/N) is folded into the pre-twiddle, so it costs no extra multiplies
    pre = np.sqrt(2.0 / n) * np.exp(-1j * np.pi * (t + 0.25) / n)
    post = np.exp(-1j * np.pi * t / n)
    pre.setflags(write=False)
    post.setflags(write=False)
    return pre, post


def dct_iv(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[-1]
    pre, post = _dct_iv_twiddles(n)
    opcount.record("dct_iv", times=int(np.prod(x.shape[:-1])), **opcount.fast_dct_iv(n))
    y = np.fft.fft((x[..., 0::2] + 1j * x[..., -1::-2]) * pre, axis=-1) * post
    out = np.empty(x.shape)
    out[..., 0::2] = y.real
    out[..., -1::-2] = -y.imag
    return out


def frame_count(sample_count: int, n: int) -> int:
    return ceil(sample_count / n) + 1


def to_frames(signal: np.ndarray, n: int) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim != 1:
        raise ValueError(f"expected a mono 1D signal, got shape {signal.shape}")
    n_blocks = frame_count(len(signal), n) - 1
    padded = np.zeros((n_blocks + 2) * n)
    padded[n:n + len(signal)] = signal
    return sliding_window_view(padded, 2 * n)[::n]


def folded_frames(signal: np.ndarray, n: int) -> np.ndarray:
    """Windowed frames of 2N samples folded to N: the input of the DCT-IV in both the MDCT and SCT."""
    folded = fold(to_frames(signal, n) * window(n))
    opcount.record("window_fold", times=len(folded), mul=2 * n, add=n)
    return folded


def fold(frame: np.ndarray) -> np.ndarray:
    a, b, c, d = np.split(frame, 4, axis=-1)
    return np.concatenate((-c[..., ::-1] - d, a - b[..., ::-1]), axis=-1)


def largest_m_positions(values: np.ndarray, m: int) -> np.ndarray:
    magnitudes = np.abs(values)
    if m >= len(magnitudes):
        return np.arange(len(magnitudes))
    threshold = np.partition(magnitudes, len(magnitudes) - m)[len(magnitudes) - m]
    above = np.flatnonzero(magnitudes > threshold)
    tied = np.flatnonzero(magnitudes == threshold)
    return np.sort(np.concatenate((above, tied[len(tied) - (m - len(above)):])))


def unfold(folded: np.ndarray) -> np.ndarray:
    u1, u2 = np.split(folded, 2, axis=-1)
    return np.concatenate((u2, -u2[..., ::-1], -u1[..., ::-1], -u1), axis=-1)


def imdct(spectra: list[Spectrum], n: int, length: int) -> np.ndarray:
    _validate_n(n)
    for i, spectrum in enumerate(spectra):
        if spectrum.n != n:
            raise ValueError(f"spectrum {i} has {spectrum.n} coefficients, expected {n}")
    out = np.zeros((len(spectra) + 1) * n)
    # blocks of frames bound the memory of the dense coefficient array on long files
    for first in range(0, len(spectra), IMDCT_BLOCK_FRAMES):
        block = spectra[first:first + IMDCT_BLOCK_FRAMES]
        coefficients = np.zeros((len(block), n))
        for row, spectrum in enumerate(block):
            coefficients[row, spectrum.indices] = spectrum.values
        frames = unfold(dct_iv(coefficients)) * window(n)
        start = first * n
        out[start:start + len(block) * n] += frames[:, :n].ravel()
        out[start + n:start + (len(block) + 1) * n] += frames[:, n:].ravel()
    return out[n:n + length]


def _validate_n(n: int) -> None:
    # the fast DCT-IV runs a radix-2 FFT of size N/2
    if n < 2 or n & (n - 1):
        raise ValueError(f"N must be a power of two of at least 2, got {n}")
