"""Co-authored with Claude Opus 5.5"""

import numpy as np

from src.codec.wav_io import read_wav, write_wav


def test_wav_round_trip(tmp_path):
    x = np.random.default_rng(0).uniform(-0.9, 0.9, 4410)
    path = tmp_path / "clip.wav"
    write_wav(path, x, 44100)
    y, sample_rate = read_wav(path)
    assert sample_rate == 44100
    np.testing.assert_allclose(y, x, atol=1 / 32768)


def test_24_bit_files_read_on_the_same_scale(tmp_path):
    import wave
    values = np.array([-2 ** 23, -1, 0, 1, 2 ** 23 - 1], dtype=np.int32)
    raw = b"".join(int(v).to_bytes(3, "little", signed=True) for v in values)
    path = tmp_path / "clip24.wav"
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(3)
        file.setframerate(48000)
        file.writeframes(raw)
    y, sample_rate = read_wav(path)
    assert sample_rate == 48000
    np.testing.assert_allclose(y, values / 2 ** 23)
