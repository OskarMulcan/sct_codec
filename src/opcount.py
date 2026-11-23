"""Co-authored with Claude Opus 5.5"""

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from math import ceil, log2

KINDS = ("mul", "add", "reads", "compare")


class OpCounts:
    def __init__(self):
        self._counts: Counter[tuple[str, str]] = Counter()

    def get(self, stage: str, kind: str) -> int:
        return self._counts[(stage, kind)]

    def stages(self) -> list[str]:
        return sorted({stage for stage, _ in self._counts})

    def total(self, kind: str, stages: list[str] | None = None) -> int:
        return sum(count for (stage, k), count in self._counts.items() if k == kind and (stages is None or stage in stages))

    def flops(self, stages: list[str] | None = None) -> int:
        return self.total("mul", stages) + self.total("add", stages)

    def as_dict(self) -> dict[str, dict[str, int]]:
        return {stage: {kind: self.get(stage, kind) for kind in KINDS} for stage in self.stages()}

    def _add(self, stage: str, costs: dict[str, int], times: int) -> None:
        for kind, count in costs.items():
            if kind not in KINDS:
                raise ValueError(f"unknown operation kind '{kind}', expected one of {KINDS}")
            if count:
                self._counts[(stage, kind)] += count * times


_active: ContextVar[OpCounts | None] = ContextVar("opcount", default=None)


@contextmanager
def counting() -> Iterator[OpCounts]:
    counts = OpCounts()
    token = _active.set(counts)
    try:
        yield counts
    finally:
        _active.reset(token)


def record(stage: str, times: int = 1, **costs: int) -> None:
    """Add `times` copies of `costs` (e.g. mul=..., add=...) to the active block; does nothing outside one."""
    counts = _active.get()
    if counts is not None:
        counts._add(stage, costs, times)


def fft(n: int) -> dict[str, int]:
    """Radix-2 complex FFT: (n/2) log2 n butterflies of 1 complex multiply (4 mul, 2 add) and 2 complex adds (4 add)."""
    stages = _log2_exact(n)
    return {"mul": 2 * n * stages, "add": 3 * n * stages}


def sort(n: int) -> dict[str, int]:
    """Comparison sort modelled as n ceil(log2 n) comparisons."""
    return {"compare": n * ceil(log2(n))} if n > 1 else {}


def select(n: int) -> dict[str, int]:
    """Top-m selection by a linear-time selection algorithm (introselect), modelled as n comparisons.

    Used for every top-m pick (MDCT top-m, SCT bucket choice and SCT final pick) so the configurations
    are charged by the same rule; the kept m values are not sorted, because no stage needs them in order.
    """
    return {"compare": n} if n > 1 else {}


def fast_dct_iv(n: int) -> dict[str, int]:
    """Cost of the fast DCT-IV the codec executes (algorithm_helpers.dct_iv) on one frame of size n.

    n/2 complex pre-twiddles (the sqrt(2/n) scale folded in), an n/2-point complex FFT and n/2 complex
    post-twiddles, each complex multiply charged 4 mul + 2 add as in fft(); packing the input into complex
    values and reading Re/Im out cost nothing. The FFT is charged by the same radix-2 model as SCT's FFT_B.
    Split-radix or real-valued variants need fewer operations, so this is not the minimum known count.
    """
    half = n // 2
    transform = fft(half)
    return {"mul": 2 * half * 4 + transform["mul"], "add": 2 * half * 2 + transform["add"]}


def _log2_exact(n: int) -> int:
    if n < 1 or n & (n - 1):
        raise ValueError(f"radix-2 FFT size must be a power of two, got {n}")
    return n.bit_length() - 1
