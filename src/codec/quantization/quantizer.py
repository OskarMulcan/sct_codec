from abc import ABC, abstractmethod

from src.codec.spectrum import Spectrum
from src.codec.quantization.quantized_frame import QuantizedFrame


class IQuantizer(ABC):
    @abstractmethod
    def quantize(self, spectrum: Spectrum, global_gain: float) -> QuantizedFrame:
        ...

    @abstractmethod
    def dequantize(self, frame: QuantizedFrame, global_gain: float) -> Spectrum:
        ...
