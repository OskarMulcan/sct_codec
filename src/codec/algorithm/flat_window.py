from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FlatWindow:

    offsets: np.ndarray
    taps: np.ndarray
    response: np.ndarray

    @classmethod
    def create(cls, n: int, buckets: int, length: int, attenuation: float) -> "FlatWindow":
        if length % 2 == 0 or length > n:
            raise ValueError(f"window length must be odd and at most {n}, got {length}")
        offsets = np.arange(-(length // 2), length // 2 + 1)
        half_copies = 3 * n // (4 * buckets)
        shifts = np.arange(-half_copies, half_copies + 1)
        taps = dolph_chebyshev(length, attenuation) * np.cos(2 * np.pi * np.outer(offsets, shifts) / n).sum(axis=1)
        full = np.zeros(n)
        full[offsets % n] = taps
        response = np.fft.fft(full).real
        return cls(offsets, taps / response[0], response / response[0])


def dolph_chebyshev(length: int, attenuation: float) -> np.ndarray:
    order = length - 1
    beta = np.cosh(np.arccosh(10 ** (attenuation / 20)) / order)
    x = beta * np.cos(np.pi * np.arange(length) / length)
    outside = np.cosh(order * np.arccosh(np.maximum(np.abs(x), 1)))
    inside = np.cos(order * np.arccos(np.clip(x, -1, 1)))
    p = np.where(x > 1, outside, np.where(x < -1, (2 * (length % 2) - 1) * outside, inside))
    if length % 2:
        w = np.real(np.fft.fft(p))
        h = (length + 1) // 2
        w = np.concatenate((w[h - 1:0:-1], w[:h]))
    else:
        w = np.real(np.fft.fft(p * np.exp(1j * np.pi / length * np.arange(length))))
        h = length // 2 + 1
        w = np.concatenate((w[h - 1:0:-1], w[1:h]))
    return w / w.max()
