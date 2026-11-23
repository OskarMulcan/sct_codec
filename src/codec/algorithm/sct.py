from math import acosh, ceil, pi
from typing import NamedTuple

import numpy as np

from src import opcount
from src.codec.spectrum import Spectrum
from src.codec.algorithm import algorithm_helpers
from src.codec.algorithm.flat_window import FlatWindow
from src.codec.algorithm.algorithm import IAlgorithm


DEFAULT_ATTENUATION_DB = 140.0


def minimal_window_length(buckets: int, attenuation: float) -> int:
    length = 1 + ceil(4 * buckets * acosh(10 ** (attenuation / 20)) / pi)
    return length + 1 - length % 2


class SctFrame(NamedTuple):
    spectrum: Spectrum
    candidate_count: int


class BucketHash(NamedTuple):
    sigma: int
    tau: int
    z_hat: np.ndarray


class SCT(IAlgorithm):

    def __init__(
        self,
        n: int = 1024,
        m: int = 8,
        buckets: int = 128,
        window_length: int | None = None,
        attenuation: float = DEFAULT_ATTENUATION_DB,
        d: int = 2,
        rounds: int = 9,
        seed: int = 0,
        estimation_rounds: int = 0,
    ):
        if n <= 0 or n & (n - 1):
            raise ValueError(f"SCT needs N to be a power of two, got {n}")
        self.n = n
        self.dft_size = 4 * n
        if self.dft_size % buckets:
            raise ValueError(f"buckets must divide 4N = {self.dft_size}, got {buckets}")
        if not 1 <= m <= n or 2 * d * m > buckets:
            raise ValueError(f"m must be between 1 and buckets / (2d) = {buckets // (2 * d)}, got {m}")
        self.m = m
        self.buckets = buckets
        self.d = d
        self.rounds = rounds
        self.estimation_rounds = estimation_rounds
        self.seed = seed
        minimum = minimal_window_length(buckets, attenuation)
        length = window_length or minimum
        if length < minimum:
            raise ValueError(f"window length {length} is below {minimum}, the minimum for B = {buckets} at {attenuation} dB")
        self._filter = FlatWindow.create(self.dft_size, buckets, length, attenuation)
        self._bucket_width = self.dft_size // buckets

    def transform(self, signal: np.ndarray) -> list[Spectrum]:
        return [frame.spectrum for frame in self.transform_frames(signal)]

    def transform_frames(self, signal: np.ndarray) -> list[SctFrame]:
        """Like transform, but keeps each frame's diagnostics (candidate count) next to its spectrum."""
        folded = algorithm_helpers.folded_frames(signal, self.n)
        # one generator per call, drawn frame after frame, so a seed always gives the same spectra
        rng = np.random.default_rng(self.seed)
        return [self.transform_frame(frame, rng) for frame in folded]

    def transform_frame(self, folded: np.ndarray, rng: np.random.Generator) -> SctFrame:
        hashes = [self._hash(folded, *self._random_permutation(rng)) for _ in range(self.rounds)]
        votes = np.zeros(self.n, dtype=np.int64)
        for bucket_hash in hashes:
            votes[self._locate(bucket_hash)] += 1
        candidates = np.flatnonzero(votes >= self.rounds / 2)

        if self.estimation_rounds:
            hashes = [self._hash(folded, *self._random_permutation(rng)) for _ in range(self.estimation_rounds)]
        estimates = np.median([self._estimate(candidates, bucket_hash) for bucket_hash in hashes], axis=0)
        opcount.record("sct_median", times=len(candidates), **opcount.sort(len(hashes)))
        opcount.record("select", **opcount.select(len(candidates)))
        top = algorithm_helpers.largest_m_positions(estimates, self.m)
        return SctFrame(Spectrum(candidates[top], estimates[top], self.n), len(candidates))

    def _random_permutation(self, rng: np.random.Generator) -> tuple[int, int]:
        sigma = 2 * int(rng.integers(self.dft_size // 2)) + 1
        tau = int(rng.integers(self.dft_size))
        return sigma, tau

    def _hash(self, folded: np.ndarray, sigma: int, tau: int) -> BucketHash:
        offsets = self._filter.offsets
        # each of the w window taps reads one sample and multiplies it; folding w values into B buckets takes w - B adds
        opcount.record("sct_hash", reads=len(offsets), mul=len(offsets), add=len(offsets) - self.buckets)
        opcount.record("sct_fft", **opcount.fft(self.buckets))
        filtered = self._filter.taps * self._symmetric_samples(folded, (sigma * offsets + tau) % self.dft_size)
        z_hat = np.fft.fft(np.bincount(offsets % self.buckets, weights=filtered, minlength=self.buckets))
        return BucketHash(sigma, tau, z_hat)

    def _locate(self, bucket_hash: BucketHash) -> np.ndarray:
        dft_sparsity = 2 * self.m
        # squared magnitude of B complex buckets, then a linear-time selection over them
        opcount.record("sct_locate", mul=2 * self.buckets, add=self.buckets, **opcount.select(self.buckets))
        z_hat = bucket_hash.z_hat
        power = z_hat.real ** 2 + z_hat.imag ** 2
        top_buckets = np.argpartition(power, -self.d * dft_sparsity)[-self.d * dft_sparsity:]
        half = self._bucket_width // 2
        in_bucket = np.arange(-half, self._bucket_width - half)
        positions = (top_buckets[:, None] * self._bucket_width + in_bucket).ravel() % self.dft_size
        # sigma is odd and 4N even, so sigma*i is odd exactly when i is; only odd bins carry DCT-IV values
        bins = (pow(bucket_hash.sigma, -1, self.dft_size) * positions[positions % 2 == 1]) % self.dft_size
        return np.unique(self._bins_to_coefficients(bins))

    def _estimate(self, candidates: np.ndarray, bucket_hash: BucketHash) -> np.ndarray:
        # per candidate: complex twiddle (4 mul, 2 add), divide by the real filter response (2 mul),
        # real part of the phase rotation (2 mul, 1 add) and one combined scale factor (1 mul)
        opcount.record("sct_estimate", times=len(candidates), mul=9, add=3)
        sigma, tau, z_hat = bucket_hash
        bins = 2 * candidates + 1
        positions = (sigma * bins) % self.dft_size
        bucket = np.floor(positions / self._bucket_width + 0.5).astype(np.int64)
        offset = positions - bucket * self._bucket_width
        dft = self.dft_size * z_hat[bucket % self.buckets] * np.exp(-2j * np.pi * bins * tau / self.dft_size)
        dft /= self._filter.response[offset % self.dft_size]
        return (np.exp(-1j * np.pi * bins / self.dft_size) * dft).real * np.sqrt(2.0 / self.n) / 4

    def _symmetric_samples(self, folded: np.ndarray, positions: np.ndarray) -> np.ndarray:
        segment, remainder = np.divmod(positions, self.n)
        index = np.where(segment % 2 == 1, self.n - 1 - remainder, remainder)
        sign = np.where((segment == 1) | (segment == 2), -1.0, 1.0)
        return sign * folded[index]

    def _bins_to_coefficients(self, bins: np.ndarray) -> np.ndarray:
        return np.where(bins < 2 * self.n, (bins - 1) // 2, (self.dft_size - 1 - bins) // 2)
