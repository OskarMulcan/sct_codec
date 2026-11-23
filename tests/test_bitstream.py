"""Co-authored with Claude Opus 5.5"""

import numpy as np
import pytest

from src.codec.bit_reader import BitReader
from src.codec.bitstream import Bitstream
from src.codec.bit_writer import BitWriter


def test_bits_round_trip():
    writer = BitWriter()
    writer.write(5, 3)
    writer.write_array(np.array([0, 1023, 7]), 10)
    writer.write(1, 1)
    assert writer.bit_count == 34
    reader = BitReader(writer.to_bytes())
    assert reader.read(3) == 5
    np.testing.assert_array_equal(reader.read_array(3, 10), [0, 1023, 7])
    assert reader.read(1) == 1


def test_writer_rejects_overflow():
    with pytest.raises(ValueError):
        BitWriter().write(8, 3)


def test_reader_stops_at_end():
    with pytest.raises(EOFError):
        BitReader(b"\x00").read(9)


def test_header_round_trip():
    bitstream = Bitstream(44100, 1024, "mdct", 12345, 14, -17.25, b"\x01\x02")
    assert Bitstream.from_bytes(bitstream.to_bytes()) == bitstream


def test_header_size_matches_written_header():
    bitstream = Bitstream(44100, 1024, "mdct", 12345, 14, -17.25, b"")
    assert Bitstream.header_size("mdct") == len(bitstream.to_bytes())


def test_rejects_foreign_data():
    with pytest.raises(ValueError):
        Bitstream.from_bytes(b"RIFF\x00\x00")
