from math import ceil

import numpy as np

from src.codec import registry
from src.codec.bit_reader import BitReader
from src.codec.bitstream import Bitstream
from src.codec.bit_writer import BitWriter
from src.codec.codec_config import CodecConfig
from src.codec.rate_control import find_gain
from src.codec.spectrum import Spectrum
from src.codec.algorithm.algorithm_helpers import frame_count, imdct


class Codec:
    def __init__(self, config: CodecConfig | None = None):
        self.config = config = config or CodecConfig()
        self.algorithm = registry.build_algorithm(config.algorithm, config.n, **config.algorithm_params)
        self.quantizer, self.entropy_coder = registry.build_back_end(config.n)

    def encode(
        self,
        samples: np.ndarray,
        sample_rate: int,
        global_gain: float | None = None,
        target_bitrate: float | None = None,
    ) -> bytes:
        if (global_gain is None) == (target_bitrate is None):
            raise ValueError("pass exactly one of global_gain or target_bitrate")
        samples = np.asarray(samples, dtype=np.float64)
        spectra = self.algorithm.transform(samples)
        if target_bitrate is not None:
            global_gain = 0.0 if len(samples) == 0 else find_gain(
                lambda gain: self._encoded_size(spectra, gain),
                len(samples) / sample_rate,
                target_bitrate,
            )
        writer = BitWriter()
        self.entropy_coder.encode([self.quantizer.quantize(spectrum, global_gain) for spectrum in spectra], writer)
        return Bitstream(
            sample_rate=sample_rate,
            n=self.config.n,
            algorithm=self.config.algorithm,
            sample_count=len(samples),
            n_frames=len(spectra),
            global_gain=global_gain,
            payload=writer.to_bytes(),
        ).to_bytes()

    def _encoded_size(self, spectra: list[Spectrum], global_gain: float) -> int:
        frames = [self.quantizer.quantize(spectrum, global_gain) for spectrum in spectra]
        header = Bitstream.header_size(self.config.algorithm)
        return header + ceil(self.entropy_coder.bit_count(frames) / 8)

    @staticmethod
    def decode(data: bytes) -> tuple[np.ndarray, int]:
        bitstream = Bitstream.from_bytes(data)
        if bitstream.n_frames != frame_count(bitstream.sample_count, bitstream.n):
            raise ValueError(f"header says {bitstream.n_frames} frames, {bitstream.sample_count} samples need {frame_count(bitstream.sample_count, bitstream.n)}")
        quantizer, entropy_coder = registry.build_back_end(bitstream.n)
        reader = BitReader(bitstream.payload)
        frames = entropy_coder.decode(reader, bitstream.n_frames)
        if reader.remaining >= 8:
            raise ValueError(f"{reader.remaining} bits left after the last frame")
        spectra = [quantizer.dequantize(frame, bitstream.global_gain) for frame in frames]
        return imdct(spectra, bitstream.n, bitstream.sample_count), bitstream.sample_rate
