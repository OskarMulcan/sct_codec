import inspect
from typing import NamedTuple

from src.codec.algorithm.algorithm import IAlgorithm
from src.codec.algorithm.mdct import MDCT
from src.codec.algorithm.mdct_top_m import MdctTopM
from src.codec.algorithm.sct import SCT
from src.codec.entropy.exp_golomb_coder import ExpGolombCoder
from src.codec.entropy.entropy_coder import IEntropyCoder
from src.codec.quantization.quantizer import IQuantizer
from src.codec.quantization.power_law_quantizer import PowerLawQuantizer

ALGORITHMS: dict[str, type[IAlgorithm]] = {
    "mdct": MDCT,
    "sct": SCT,
    "mdct_top_m": MdctTopM,
}

def build_algorithm(name: str, n: int, **kwargs) -> IAlgorithm:
    algorithm = _lookup(ALGORITHMS, name, "algorithm")
    try:
        inspect.signature(algorithm).bind(n, **kwargs)
    except TypeError as error:
        raise ValueError(f"algorithm '{name}': {error}") from error
    return algorithm(n, **kwargs)


class BackEnd(NamedTuple):
    quantizer: IQuantizer
    entropy_coder: IEntropyCoder


def build_back_end(n: int) -> BackEnd:
    """The quantiser and entropy coder every configuration shares; only the analysis differs."""
    return BackEnd(PowerLawQuantizer(), ExpGolombCoder(n))


def _lookup[T](registry: dict[str, T], name: str, kind: str) -> T:
    if name not in registry:
        raise ValueError(f"unknown {kind} '{name}', expected one of {sorted(registry)}")
    return registry[name]
