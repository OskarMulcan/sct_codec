import warnings
from typing import Callable

MIN_GAIN = -120.0
MAX_GAIN = 120.0

def find_gain(
    size: Callable[[float], int],
    duration: float,
    target_bitrate: float,
    tolerance: float = 0.01,
    max_iterations: int = 40,
) -> float:
    def bitrate(gain: float) -> float:
        return size(gain) * 8 / duration

    low = MIN_GAIN
    high = MAX_GAIN

    if target_bitrate >= bitrate(low):
        return low
    coarsest = bitrate(high)
    if coarsest > target_bitrate:
        warnings.warn(
            f"{coarsest:.0f} bit/s at the coarsest gain is above the target {target_bitrate:.0f} bit/s",
            UserWarning,
            stacklevel=2,
        )
        return high

    for _ in range(max_iterations):
        gain = (low + high) / 2
        rate = bitrate(gain)
        if rate > target_bitrate:
            low = gain
            continue
        high = gain
        if rate >= (1 - tolerance) * target_bitrate:
            break
    return high
