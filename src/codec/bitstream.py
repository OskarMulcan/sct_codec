import struct
from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class Bitstream:

    MAGIC: ClassVar[bytes] = b"SCTC"
    FORMAT_VERSION: ClassVar[int] = 2
    _FIELDS: ClassVar[struct.Struct] = struct.Struct(">IIIId")

    sample_rate: int
    n: int
    algorithm: str
    sample_count: int
    n_frames: int
    global_gain: float
    payload: bytes

    def to_bytes(self) -> bytes:
        return b"".join((
            self.MAGIC,
            bytes([self.FORMAT_VERSION]),
            _pack_name(self.algorithm),
            self._FIELDS.pack(self.sample_rate, self.n, self.sample_count, self.n_frames, self.global_gain),
            self.payload,
        ))

    @classmethod
    def header_size(cls, algorithm: str) -> int:
        return len(cls.MAGIC) + 1 + len(_pack_name(algorithm)) + cls._FIELDS.size

    @classmethod
    def from_bytes(cls, data: bytes) -> "Bitstream":
        if data[:4] != cls.MAGIC:
            raise ValueError("not an SCTC bitstream")
        if len(data) < 5 or data[4] != cls.FORMAT_VERSION:
            raise ValueError(f"unsupported format version {data[4] if len(data) > 4 else None}")
        try:
            algorithm, offset = _unpack_name(data, 5)
            sample_rate, n, sample_count, n_frames, global_gain = cls._FIELDS.unpack_from(data, offset)
        except (IndexError, UnicodeDecodeError, struct.error) as error:
            raise ValueError("truncated or corrupt SCTC header") from error
        payload = data[offset + cls._FIELDS.size:]
        return cls(sample_rate, n, algorithm, sample_count, n_frames, global_gain, payload)


def _pack_name(name: str) -> bytes:
    encoded = name.encode("ascii")
    if len(encoded) > 255:
        raise ValueError(f"name too long: {name}")
    return bytes([len(encoded)]) + encoded


def _unpack_name(data: bytes, offset: int) -> tuple[str, int]:
    length = data[offset]
    if offset + 1 + length > len(data):
        raise IndexError("name runs past the end of the data")
    return data[offset + 1:offset + 1 + length].decode("ascii"), offset + 1 + length
