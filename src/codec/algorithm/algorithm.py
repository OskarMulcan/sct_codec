from abc import ABC, abstractmethod
from typing import final

import numpy as np

from src.codec.spectrum import Spectrum
from src.codec.algorithm import algorithm_helpers


class IAlgorithm(ABC):

    n: int

    @abstractmethod
    def transform(self, signal: np.ndarray) -> list[Spectrum]:
        ...

    @final
    def inverse_transform(self, spectra: list[Spectrum], length: int) -> np.ndarray:
        return algorithm_helpers.imdct(spectra, self.n, length)
