import numpy as np


class BitReader:
    def __init__(self, data: bytes):
        self._bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
        self._position = 0

    @property
    def remaining(self) -> int:
        return len(self._bits) - self._position

    def read(self, bits: int) -> int:
        return int(self.read_array(1, bits)[0])

    def read_array(self, count: int, bits: int) -> np.ndarray:
        if bits == 0 or count == 0:
            return np.zeros(count, dtype=np.int64)
        end = self._position + count * bits
        if end > len(self._bits):
            raise EOFError("bitstream ended early")
        chunk = self._bits[self._position:end].reshape(count, bits).astype(np.int64)
        self._position = end
        return chunk @ (1 << np.arange(bits - 1, -1, -1, dtype=np.int64))

    def read_varwidth(self, widths: np.ndarray) -> np.ndarray:
        widths = np.asarray(widths, dtype=np.int64)
        total = int(widths.sum())
        if self._position + total > len(self._bits):
            raise EOFError("bitstream ended early")
        values = np.zeros(widths.size, dtype=np.int64)
        nonempty = widths > 0
        if total == 0:
            return values
        used = widths[nonempty]
        ends = np.cumsum(used)
        position = np.arange(total) - np.repeat(ends - used, used)
        shift = np.repeat(used, used) - 1 - position
        bits = self._bits[self._position:self._position + total].astype(np.int64)
        values[nonempty] = np.add.reduceat(bits << shift, ends - used)
        self._position += total
        return values

    def read_exp_golomb(self, count: int, k: int) -> np.ndarray:
        if count == 0:
            return np.zeros(0, dtype=np.int64)
        window = 8 * count + 64
        while (widths := self._exp_golomb_widths(count, k, window)) is None:
            window *= 2
        return self.read_varwidth(widths) - (1 << k)

    def _exp_golomb_widths(self, count: int, k: int, window: int) -> np.ndarray | None:
        start = self._position
        segment = self._bits[start:start + window]
        size = len(segment)
        indices = np.where(segment == 1, np.arange(size), size)
        next_one = np.minimum.accumulate(indices[::-1])[::-1].tolist()
        widths = []
        offset = 0
        for _ in range(count):
            if offset >= size or next_one[offset] == size:
                if start + size == len(self._bits):
                    raise EOFError("bitstream ended early")
                return None
            width = 2 * (next_one[offset] - offset) + k + 1
            widths.append(width)
            offset += width
        return np.array(widths, dtype=np.int64)
