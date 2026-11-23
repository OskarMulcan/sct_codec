import numpy as np

from src.codec.spectrum import Spectrum
from src.codec.quantization.quantizer import IQuantizer
from src.codec.quantization.quantized_frame import QuantizedFrame


class PowerLawQuantizer(IQuantizer):
    """MP3-style power-law quantiser with one step 2^(g/4) for every coefficient of the file."""

    ROUNDING_OFFSET = 0.0946

    def quantize(self, spectrum: Spectrum, global_gain: float) -> QuantizedFrame:
        values = spectrum.to_dense()
        scaled = np.abs(values) / self.step(global_gain)
        magnitudes = np.floor(scaled ** 0.75 + 0.5 - self.ROUNDING_OFFSET).astype(np.int64)
        return QuantizedFrame(np.sign(values).astype(np.int64) * magnitudes)

    def dequantize(self, frame: QuantizedFrame, global_gain: float) -> Spectrum:
        magnitudes = np.abs(frame.values) ** (4 / 3) * self.step(global_gain)
        return Spectrum.from_dense(np.sign(frame.values) * magnitudes)

    @staticmethod
    def step(global_gain: float) -> float:
        return 2.0 ** (global_gain / 4)
