import numpy as np

from src.codec.bit_widths import exp_golomb_widths


class BitWriter:
    def __init__(self):
        self._chunks: list[np.ndarray] = []
        self.bit_count = 0

    def write(self, value: int, bits: int) -> None:
        self.write_array(np.array([value]), bits)

    def write_array(self, values: np.ndarray, bits: int) -> None:
        values = np.asarray(values, dtype=np.int64)
        if bits == 0 or values.size == 0:
            return
        if np.any(values < 0) or np.any(values >> bits):
            raise ValueError(f"values do not fit in {bits} unsigned bits")
        shifts = np.arange(bits - 1, -1, -1, dtype=np.int64)
        self._chunks.append(((values[:, None] >> shifts) & 1).astype(np.uint8).ravel())
        self.bit_count += values.size * bits

    def write_varwidth(self, values: np.ndarray, widths: np.ndarray) -> None:
        values = np.asarray(values, dtype=np.int64)
        widths = np.asarray(widths, dtype=np.int64)
        if values.shape != widths.shape:
            raise ValueError("values and widths must have the same shape")
        if values.size == 0:
            return
        if np.any(widths < 0) or np.any(widths > 62):
            raise ValueError("widths must be between 0 and 62 bits")
        if np.any(values < 0) or np.any(values >> widths):
            raise ValueError("values do not fit in their unsigned widths")
        total = int(widths.sum())
        if total == 0:
            return
        owner = np.repeat(np.arange(values.size), widths)
        ends = np.cumsum(widths)
        position = np.arange(total) - np.repeat(ends - widths, widths)
        shift = widths[owner] - 1 - position
        self._chunks.append(((values[owner] >> shift) & 1).astype(np.uint8))
        self.bit_count += total

    def write_exp_golomb(self, values: np.ndarray, k: int) -> None:
        values = np.asarray(values, dtype=np.int64)
        if np.any(values < 0):
            raise ValueError("Exp-Golomb codes non-negative integers only")
        self.write_varwidth(values + (1 << k), exp_golomb_widths(values, k))

    def extend(self, other: "BitWriter") -> None:
        self._chunks.extend(other._chunks)
        self.bit_count += other.bit_count

    def to_bytes(self) -> bytes:
        if not self._chunks:
            return b""
        return np.packbits(np.concatenate(self._chunks)).tobytes()
