import numpy as np

from src.codec.bit_reader import BitReader
from src.codec.bit_writer import BitWriter
from src.codec.bit_widths import exp_golomb_widths
from src.codec.entropy.entropy_coder import IEntropyCoder


class ExpGolombCoder(IEntropyCoder):
    """Run-length coding of a frame: nonzero count K, then zero runs and magnitudes in Exp-Golomb codes, then signs.

    Fields: K (bit length of N bits), order of the runs and order of the magnitudes (ORDER_BITS each),
    K runs of zeros before each nonzero, K magnitudes minus one, K sign bits. Each order is the cheapest for its frame.
    """

    ORDER_BITS = 4
    MAX_ORDER = (1 << ORDER_BITS) - 1

    def __init__(self, n: int):
        super().__init__(n)
        self.nonzero_count_bits = int(n).bit_length()

    def value_bit_count(self, values: np.ndarray) -> int:
        nonzero = np.flatnonzero(values)
        if nonzero.size == 0:
            return self.nonzero_count_bits
        _, run_bits = best_order(_runs(nonzero))
        _, magnitude_bits = best_order(np.abs(values[nonzero]) - 1)
        return self.nonzero_count_bits + 2 * self.ORDER_BITS + run_bits + magnitude_bits + nonzero.size

    def encode_values(self, values: np.ndarray, writer: BitWriter) -> None:
        nonzero = np.flatnonzero(values)
        writer.write(nonzero.size, self.nonzero_count_bits)
        if nonzero.size == 0:
            return
        runs = _runs(nonzero)
        magnitudes = np.abs(values[nonzero]) - 1
        k_run, k_mag = best_k(runs), best_k(magnitudes)
        writer.write(k_run, self.ORDER_BITS)
        writer.write(k_mag, self.ORDER_BITS)
        writer.write_exp_golomb(runs, k_run)
        writer.write_exp_golomb(magnitudes, k_mag)
        writer.write_array(values[nonzero] < 0, 1)

    def decode_values(self, reader: BitReader) -> np.ndarray:
        values = np.zeros(self.n, dtype=np.int64)
        count = reader.read(self.nonzero_count_bits)
        if count == 0:
            return values
        k_run = reader.read(self.ORDER_BITS)
        k_mag = reader.read(self.ORDER_BITS)
        runs = reader.read_exp_golomb(count, k_run)
        magnitudes = reader.read_exp_golomb(count, k_mag) + 1
        nonzero = np.cumsum(runs + 1) - 1
        if nonzero[-1] >= self.n:
            raise ValueError("corrupt frame: zero runs go past the end of the frame")
        signs = 1 - 2 * reader.read_array(count, 1)
        values[nonzero] = magnitudes * signs
        return values


def _runs(nonzero: np.ndarray) -> np.ndarray:
    """Zeros before each nonzero position."""
    return np.diff(nonzero, prepend=-1) - 1


def best_order(values: np.ndarray) -> tuple[int, int]:
    if np.size(values) == 0:
        return 0, 0
    orders = np.arange(ExpGolombCoder.MAX_ORDER + 1)
    totals = exp_golomb_widths(np.asarray(values)[:, None], orders).sum(axis=0)
    k = int(np.argmin(totals))
    return k, int(totals[k])


def best_k(values: np.ndarray) -> int:
    return best_order(values)[0]
