"""Co-authored with Claude Opus 5.5"""

import numpy as np
import pytest

from src.codec.bit_reader import BitReader
from src.codec.bit_writer import BitWriter
from src.codec.bit_widths import exp_golomb_widths
from src.codec.entropy.exp_golomb_coder import ExpGolombCoder, best_k
from src.codec.quantization.quantized_frame import QuantizedFrame
from tests.common import N

CODER = ExpGolombCoder(N)


def _bits(writer: BitWriter) -> str:
    return "".join(map(str, np.unpackbits(np.frombuffer(writer.to_bytes(), dtype=np.uint8))[:writer.bit_count]))


def _code(value: int, k: int) -> str:
    writer = BitWriter()
    writer.write_exp_golomb(np.array([value]), k)
    return _bits(writer)


def _round_trip(coder, frames):
    writer = BitWriter()
    coder.encode(frames, writer)
    decoded = coder.decode(BitReader(writer.to_bytes()), len(frames))
    for original, result in zip(frames, decoded):
        np.testing.assert_array_equal(result.values, original.values)
    return writer


def _frame(values):
    return QuantizedFrame(np.asarray(values, dtype=np.int64))


@pytest.mark.parametrize("k, expected", [
    (0, ["1", "010", "011", "00100", "00101", "00110", "00111", "0001000"]),
    (1, ["10", "11", "0100", "0101", "0110", "0111", "001000", "001001"]),
    (2, ["100", "101", "110", "111", "01000", "01001", "01010", "01011"]),
])
def test_known_codes(k, expected):
    assert [_code(v, k) for v in range(8)] == expected


@pytest.mark.verification("A4")
@pytest.mark.parametrize("k", range(16))
def test_exp_golomb_round_trip_and_length(k, measure):
    rng = np.random.default_rng(k)
    values = rng.geometric(0.05, 500) - 1
    values[[0, -1]] = [10**6, 0]
    writer = BitWriter()
    writer.write(5, 3)
    writer.write_exp_golomb(values, k)
    writer.write(1, 1)
    measure("bit_count_difference", abs(writer.bit_count - 4 - exp_golomb_widths(values, k).sum()), 0)
    assert writer.bit_count == 4 + exp_golomb_widths(values, k).sum()
    reader = BitReader(writer.to_bytes())
    assert reader.read(3) == 5
    np.testing.assert_array_equal(reader.read_exp_golomb(values.size, k), values)
    assert reader.read(1) == 1


def test_widths_match_bit_length_formula():
    values = np.arange(5000)
    for k in range(6):
        expected = [2 * (int(v + (1 << k)).bit_length() - 1) + 1 - k for v in values]
        np.testing.assert_array_equal(exp_golomb_widths(values, k), expected)


def test_varwidth_round_trip_and_overflow():
    writer = BitWriter()
    writer.write_varwidth(np.array([0, 5, 1, 1023]), np.array([0, 3, 1, 10]))
    assert writer.bit_count == 14
    np.testing.assert_array_equal(BitReader(writer.to_bytes()).read_varwidth(np.array([0, 3, 1, 10])), [0, 5, 1, 1023])
    with pytest.raises(ValueError):
        BitWriter().write_varwidth(np.array([8]), np.array([3]))
    with pytest.raises(ValueError):
        BitWriter().write_exp_golomb(np.array([-1]), 0)


def test_best_k_is_cheapest():
    rng = np.random.default_rng(0)
    for scale in (0.5, 0.05, 0.005):
        values = rng.geometric(scale, 300) - 1
        costs = [exp_golomb_widths(values, k).sum() for k in range(16)]
        assert costs[best_k(values)] == min(costs)


@pytest.mark.verification("A4")
def test_coder_round_trip_cases():
    rng = np.random.default_rng(0)
    sparse = np.zeros(N, dtype=np.int64)
    sparse[rng.choice(N, 8, replace=False)] = rng.integers(1, 50, 8) * rng.choice([-1, 1], 8)
    edges = np.zeros(N, dtype=np.int64)
    edges[[0, N - 1]] = [-3, 10**6]
    frames = [
        _frame(rng.integers(-300, 300, N)),
        _frame(sparse),
        _frame(np.zeros(N)),
        _frame(edges),
        _frame(np.ones(N)),
        _frame(np.full(N, -2**32)),
    ]
    _round_trip(CODER, frames)


@pytest.mark.verification("A4")
def test_bit_count_matches_written_bits(measure):
    rng = np.random.default_rng(5)
    sparse = np.zeros(N, dtype=np.int64)
    sparse[rng.choice(N, 12, replace=False)] = rng.integers(-500, 500, 12)
    frames = [
        _frame(np.zeros(N)),
        _frame(rng.integers(-300, 300, N)),
        _frame((rng.geometric(0.05, N) - 1) * rng.choice([-1, 1], N)),
        _frame(sparse),
    ]
    writer = BitWriter()
    CODER.encode(frames, writer)
    measure("bit_count_difference", abs(CODER.bit_count(frames) - writer.bit_count), 0)
    assert CODER.bit_count(frames) == writer.bit_count


def test_all_zero_frame_costs_one_bit():
    assert _round_trip(CODER, [_frame(np.zeros(N))]).bit_count == 1


def test_frame_bit_count_matches_layout():
    values = np.zeros(N, dtype=np.int64)
    values[[3, 11]] = [5, -2]
    writer = _round_trip(CODER, [_frame(values)])
    assert best_k(np.array([3, 7])) == 2 and best_k(np.array([4, 1])) == 1
    # silent flag + K + k_run + k_mag + runs [3, 7] at k=2 + magnitudes [4, 1] at k=1 + signs
    assert writer.bit_count == 1 + 11 + 4 + 4 + (3 + 5) + (4 + 2) + 2


def test_sparse_frame_costs_less_than_a_bit_per_coefficient():
    rng = np.random.default_rng(1)
    values = np.zeros(N, dtype=np.int64)
    values[rng.choice(N, 8, replace=False)] = rng.integers(100, 1000, 8)
    assert _round_trip(CODER, [_frame(values)]).bit_count < N


def test_truncated_stream_raises():
    rng = np.random.default_rng(2)
    writer = BitWriter()
    CODER.encode([_frame(rng.integers(-40, 40, N))], writer)
    data = writer.to_bytes()
    with pytest.raises(EOFError):
        CODER.decode(BitReader(data[:len(data) // 2]), 1)


def test_runs_past_the_frame_end_are_rejected():
    writer = BitWriter()
    writer.write(1, 1)
    writer.write(1, CODER.nonzero_count_bits)
    writer.write(0, ExpGolombCoder.ORDER_BITS)
    writer.write(0, ExpGolombCoder.ORDER_BITS)
    writer.write_exp_golomb(np.array([N]), 0)
    writer.write_exp_golomb(np.array([0]), 0)
    writer.write(0, 1)
    with pytest.raises(ValueError, match="past the end"):
        CODER.decode(BitReader(writer.to_bytes()), 1)
