from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class QuantizedFrame:
    values: np.ndarray

    def is_silent(self) -> bool:
        return not self.values.any()
