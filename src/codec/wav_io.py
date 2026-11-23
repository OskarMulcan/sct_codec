import wave
from pathlib import Path

import numpy as np

PCM_SCALE = 32768.0

def to_mono(pcm: np.ndarray, channels: int) -> np.ndarray:
    return pcm.reshape(-1, channels).mean(axis=1) / PCM_SCALE

def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as file:
        width = file.getsampwidth()
        if width not in (2, 3):
            raise ValueError(f"{path}: only 16-bit and 24-bit PCM are supported")
        channels = file.getnchannels()
        sample_rate = file.getframerate()
        raw = file.readframes(file.getnframes())
    if width == 2:
        pcm = np.frombuffer(raw, dtype="<i2")
    else:
        # little-endian 24-bit: the top byte carries the sign; dividing by 256 keeps the 16-bit scale
        octets = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        pcm = (octets[:, 0] | octets[:, 1] << 8 | octets[:, 2].astype(np.int8).astype(np.int32) << 16) / 256
    return to_mono(pcm, channels), sample_rate

def write_wav(path: str | Path, samples: np.ndarray, sample_rate: int) -> None:
    pcm = np.clip(np.round(np.asarray(samples) * PCM_SCALE), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(sample_rate)
        file.writeframes(pcm.tobytes())
