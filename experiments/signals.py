"""Co-authored with Claude Opus 5.5"""

from functools import cache

import numpy as np
from experiments import config
from src.codec.algorithm import algorithm_helpers
from src.codec.wav_io import read_wav


def sparse_frame(n: int, m: int, rng: np.random.Generator, snr_db: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """m-sparse DCT-IV coefficients c, their support, and the folded frame DCT-IV(c) plus white noise.

    The orthonormal DCT-IV is its own inverse, so the frame is the codec's fast DCT-IV of c. Noise variance is
    ||c||^2 / (n 10^(snr/10)), so snr_db holds in both domains. The noise vector is drawn even when
    snr_db is None, so every noise level consumes the random stream identically and B2's levels see the same frames.
    """
    c = np.zeros(n)
    support = np.sort(rng.choice(n, m, replace=False))
    c[support] = rng.uniform(0.5, 2.0, m) * rng.choice([-1.0, 1.0], m)
    noise = rng.standard_normal(n)
    folded = algorithm_helpers.dct_iv(c)
    if snr_db is not None:
        folded = folded + noise * np.sqrt(np.sum(c ** 2) / (n * 10 ** (snr_db / 10)))
    return c, support, folded


def tone_frequency(n: int, delta: float, k0: int, sample_rate: int) -> float:
    """MDCT bin k is centred on (k + 1/2) fs / 2N; delta = 0 sits on bin k0, delta = +-0.5 halfway to a neighbour."""
    return (k0 + 0.5 + delta) * sample_rate / (2 * n)


def off_grid_tone(n: int, delta: float, seconds: float, rng: np.random.Generator, sample_rate: int, k0: int) -> np.ndarray:
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    phase = rng.uniform(0, 2 * np.pi)
    return 0.5 * np.sin(2 * np.pi * tone_frequency(n, delta, k0, sample_rate) * t + phase)


def interior_frames(length: int, n: int) -> range:
    """Frames that lie wholly inside the signal: frame i covers samples [(i - 1) N, (i + 1) N)."""
    return range(1, max(length // n, 1))


@cache
def clip(name: str) -> tuple[np.ndarray, int]:
    """A clip from audio/, mono, cut to config.CLIP_SECONDS around its middle."""
    samples, sample_rate = read_wav(config.AUDIO / name)
    if config.CLIP_SECONDS is None:
        return samples, sample_rate
    length = min(len(samples), int(config.CLIP_SECONDS * sample_rate))
    start = (len(samples) - length) // 2
    return samples[start:start + length], sample_rate


def stress_signal(name: str, seconds: float, sample_rate: int) -> np.ndarray:
    x = np.zeros(int(seconds * sample_rate))
    if name == "clicks":
        # one impulse every 100 ms
        x[::sample_rate // 10] = 0.5
    elif name == "white_noise":
        x = 0.1 * np.random.default_rng(0).standard_normal(len(x))
    elif name != "silence":
        raise ValueError(f"unknown stress signal '{name}'")
    return x
