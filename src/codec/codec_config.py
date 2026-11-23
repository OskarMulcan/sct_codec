from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any


@dataclass(frozen=True)
class CodecConfig:
    algorithm: str = "mdct"
    n: int = 1024
    algorithm_params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "algorithm_params", MappingProxyType(dict(self.algorithm_params)))
