from abc import ABC, abstractmethod

import numpy as np

from src.codec.bit_reader import BitReader
from src.codec.bit_writer import BitWriter
from src.codec.quantization.quantized_frame import QuantizedFrame


class IEntropyCoder(ABC):
    """Frame layout shared by every coder: a 1-bit flag, then the coder's own values for non-silent frames."""

    def __init__(self, n: int):
        self.n = n

    def encode(self, frames: list[QuantizedFrame], writer: BitWriter) -> None:
        for frame in frames:
            if frame.is_silent():
                writer.write(0, 1)
                continue
            writer.write(1, 1)
            self.encode_values(np.asarray(frame.values, dtype=np.int64), writer)

    def decode(self, reader: BitReader, n_frames: int) -> list[QuantizedFrame]:
        return [
            QuantizedFrame(self.decode_values(reader) if reader.read(1) else np.zeros(self.n, dtype=np.int64))
            for _ in range(n_frames)
        ]

    def bit_count(self, frames: list[QuantizedFrame]) -> int:
        return sum(
            1 if frame.is_silent() else 1 + self.value_bit_count(np.asarray(frame.values, dtype=np.int64))
            for frame in frames
        )

    @abstractmethod
    def value_bit_count(self, values: np.ndarray) -> int:
        ...

    @abstractmethod
    def encode_values(self, values: np.ndarray, writer: BitWriter) -> None:
        ...

    @abstractmethod
    def decode_values(self, reader: BitReader) -> np.ndarray:
        ...
