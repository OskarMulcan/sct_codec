import numpy as np

from src import opcount
from src.codec.spectrum import Spectrum
from src.codec.algorithm import algorithm_helpers
from src.codec.algorithm.algorithm import IAlgorithm
from src.codec.algorithm.mdct import MDCT


class MdctTopM(IAlgorithm):

    def __init__(self, n: int = 1024, m: int = 8):
        if not 1 <= m <= n:
            raise ValueError(f"m must be between 1 and N = {n}, got {m}")
        self.n = n
        self.m = m
        self._mdct = MDCT(n)

    def transform(self, signal: np.ndarray) -> list[Spectrum]:
        return [self._top_m(spectrum) for spectrum in self._mdct.transform(signal)]

    def _top_m(self, spectrum: Spectrum) -> Spectrum:
        opcount.record("select", **opcount.select(spectrum.n))
        top = algorithm_helpers.largest_m_positions(spectrum.values, self.m)
        return Spectrum(spectrum.indices[top], spectrum.values[top], spectrum.n)
