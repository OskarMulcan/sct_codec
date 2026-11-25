import numpy as np


def exp_golomb_widths(values: np.ndarray, k: int | np.ndarray) -> np.ndarray:
    u = np.asarray(values, dtype=np.int64) + (np.int64(1) << np.asarray(k, dtype=np.int64))
    return 2 * (np.frexp(u.astype(np.float64))[1].astype(np.int64) - 1) + 1 - k
