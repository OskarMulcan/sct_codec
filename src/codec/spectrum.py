from dataclasses import InitVar, dataclass

import numpy as np


@dataclass(frozen=True)
class Spectrum:

    indices: np.ndarray
    values: np.ndarray
    n: int
    check: InitVar[bool] = True

    def __post_init__(self, check: bool):
        if not check:
            return
        if np.shape(self.indices) != np.shape(self.values) or np.ndim(self.indices) != 1:
            raise ValueError(f"indices {np.shape(self.indices)} and values {np.shape(self.values)} must be 1D of equal length")
        if len(self.indices) and (np.min(self.indices) < 0 or np.max(self.indices) >= self.n):
            raise ValueError(f"indices must lie in [0, {self.n})")
        if len(np.unique(self.indices)) != len(self.indices):
            raise ValueError("indices must be unique")

    @classmethod
    def from_dense(cls, values: np.ndarray) -> "Spectrum":
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 1:
            raise ValueError(f"expected 1D values, got shape {values.shape}")
        return cls(np.arange(len(values)), values, len(values), check=False)

    def to_dense(self) -> np.ndarray:
        dense = np.zeros(self.n)
        dense[self.indices] = self.values
        return dense
