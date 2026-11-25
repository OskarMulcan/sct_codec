import numpy as np

from src.codec.spectrum import Spectrum
from src.codec.algorithm import algorithm_helpers
from src.codec.algorithm.algorithm import IAlgorithm


class MDCT(IAlgorithm):

    def __init__(self, n: int = 1024):
        algorithm_helpers.window(n)
        self.n = n

    def transform(self, signal: np.ndarray) -> list[Spectrum]:
        folded = algorithm_helpers.folded_frames(signal, self.n)
        return [Spectrum.from_dense(row) for row in algorithm_helpers.dct_iv(folded)]
