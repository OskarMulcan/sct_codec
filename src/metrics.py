import numpy as np


def snr(reference: np.ndarray, decoded: np.ndarray) -> float:
    signal = np.sum(reference ** 2)
    noise = np.sum((reference - decoded) ** 2)
    if noise == 0:
        return float("inf")
    if signal == 0:
        return float("-inf")
    return float(10 * np.log10(signal / noise))


def segmental_snr(
    reference: np.ndarray,
    decoded: np.ndarray,
    frame_length: int = 1024,
    floor: float = -10.0,
    ceiling: float = 80.0,
) -> float:
    n_frames = len(reference) // frame_length
    if n_frames == 0:
        return float(np.clip(snr(reference, decoded), floor, ceiling))
    shape = (n_frames, frame_length)
    signal = np.sum(reference[:n_frames * frame_length].reshape(shape) ** 2, axis=1)
    noise = np.sum((reference - decoded)[:n_frames * frame_length].reshape(shape) ** 2, axis=1)
    active = signal > 0
    if not active.any():
        return ceiling
    with np.errstate(divide="ignore"):
        per_frame = 10 * np.log10(signal[active] / noise[active])
    return float(np.mean(np.clip(per_frame, floor, ceiling)))


def bitrate(data: bytes, sample_count: int, sample_rate: int) -> float:
    return len(data) * 8 * sample_rate / sample_count
