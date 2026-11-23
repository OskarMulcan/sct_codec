"""Co-authored with Claude Opus 5.5"""

import numpy as np
import pytest

from src import metrics
from src.codec.codec import Codec
from src.codec import registry
from src.codec.bitstream import Bitstream
from src.codec.codec_config import CodecConfig
from tests.common import SAMPLE_RATE, assert_decoder_matches_encoder, reconstruct


def _clip(seconds: float, seed: int = 0) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    rng = np.random.default_rng(seed)
    return 0.3 * np.sin(2 * np.pi * 440 * t) + 0.1 * np.sin(2 * np.pi * 3100 * t) + 0.05 * rng.standard_normal(len(t))


@pytest.fixture(scope="module")
def codec():
    return Codec()


@pytest.fixture(scope="module")
def clip():
    return _clip(2.0)


def _round_trip(codec, x, gain):
    data = codec.encode(x, SAMPLE_RATE, global_gain=gain)
    y, sample_rate = Codec.decode(data)
    assert sample_rate == SAMPLE_RATE
    return data, y


def test_tiny_step_snr_above_80_db(codec, clip):
    _, y = _round_trip(codec, clip, -90.0)
    assert metrics.snr(clip, y) > 80


@pytest.mark.verification("A3")
@pytest.mark.parametrize("gain", [-60.0, -20.0, 0.0])
def test_decode_is_bit_exact_with_encoder(clip, gain, measure):
    assert_decoder_matches_encoder(Codec(), clip, gain, measure)


def test_rate_distortion_is_monotonic(codec, clip):
    results = [_round_trip(codec, clip, gain) for gain in np.arange(-60.0, 21.0, 4.0)]
    rates = [metrics.bitrate(data, len(clip), SAMPLE_RATE) for data, _ in results]
    snrs = [metrics.snr(clip, y) for _, y in results]
    assert all(np.diff(rates) <= 0)
    assert all(np.diff(snrs) <= 0)


def test_about_6_db_per_bit_at_high_rate(codec, clip):
    (data_a, y_a), (data_b, y_b) = _round_trip(codec, clip, -70.0), _round_trip(codec, clip, -50.0)
    coefficients = len(codec.algorithm.transform(clip)) * codec.config.n
    bits_per_coefficient = (len(data_a) - len(data_b)) * 8 / coefficients
    slope = (metrics.snr(clip, y_a) - metrics.snr(clip, y_b)) / bits_per_coefficient
    assert 5.0 < slope < 7.0


@pytest.mark.parametrize("target", [32000, 64000, 128000])
@pytest.mark.parametrize("seed", [0, 1])
def test_rate_control_within_1_percent(codec, target, seed):
    x = _clip(3.0, seed)
    data = codec.encode(x, SAMPLE_RATE, target_bitrate=target)
    assert metrics.bitrate(data, len(x), SAMPLE_RATE) == pytest.approx(target, rel=0.01)


# the 45-byte header of the default codec alone is above 64 kbps for clips under about 5.6 ms
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("length", [0, 1, 100, 1024, 1025])
def test_very_short_input(codec, length):
    x = _clip(1.0)[:length]
    for data in (codec.encode(x, SAMPLE_RATE, global_gain=-90.0), codec.encode(x, SAMPLE_RATE, target_bitrate=64000)):
        y, _ = Codec.decode(data)
        assert y.shape == x.shape
    if length >= 100:
        assert metrics.snr(x, Codec.decode(codec.encode(x, SAMPLE_RATE, global_gain=-90.0))[0]) > 80


@pytest.mark.parametrize("target", [32000, 128000])
def test_rate_control_never_overshoots(codec, clip, target):
    data = codec.encode(clip, SAMPLE_RATE, target_bitrate=target)
    assert metrics.bitrate(data, len(clip), SAMPLE_RATE) <= target


def test_unreachable_target_warns(clip):
    codec = Codec(CodecConfig(algorithm="sct"))
    with pytest.warns(UserWarning):
        codec.encode(clip, SAMPLE_RATE, target_bitrate=100)


def test_silence(codec):
    x = np.zeros(SAMPLE_RATE)
    data = codec.encode(x, SAMPLE_RATE, target_bitrate=64000)
    y, _ = Codec.decode(data)
    assert not y.any()
    assert metrics.bitrate(data, len(x), SAMPLE_RATE) < 2000


def test_rejects_stereo(codec):
    with pytest.raises(ValueError):
        codec.encode(np.zeros((100, 2)), SAMPLE_RATE, global_gain=0.0)


def test_requires_exactly_one_of_gain_or_bitrate(codec, clip):
    with pytest.raises(ValueError):
        codec.encode(clip, SAMPLE_RATE)
    with pytest.raises(ValueError):
        codec.encode(clip, SAMPLE_RATE, global_gain=0.0, target_bitrate=64000)


def test_unknown_algorithm():
    with pytest.raises(ValueError, match="unknown algorithm"):
        Codec(CodecConfig(algorithm="nope"))


def test_decode_builds_no_analysis_algorithm(clip, monkeypatch):
    codec = Codec(CodecConfig(algorithm="sct"))
    data = codec.encode(clip, SAMPLE_RATE, global_gain=-40.0)
    expected = reconstruct(codec, clip, -40.0)

    def fail(*args, **kwargs):
        raise AssertionError("decode must not build an analysis algorithm")

    monkeypatch.setattr(registry, "build_algorithm", fail)
    y, _ = Codec.decode(data)
    np.testing.assert_array_equal(y, expected)


def test_decode_ignores_unregistered_algorithm_name(codec, clip):
    original = Bitstream.from_bytes(codec.encode(clip, SAMPLE_RATE, global_gain=-20.0))
    renamed = Bitstream(**{**original.__dict__, "algorithm": "unregistered_top_m"})
    y, _ = Codec.decode(renamed.to_bytes())
    np.testing.assert_array_equal(y, Codec.decode(original.to_bytes())[0])


@pytest.mark.parametrize("cut", [3, 6, 12, 30])
def test_truncated_header_raises_value_error(codec, clip, cut):
    data = codec.encode(clip[:2048], SAMPLE_RATE, global_gain=-20.0)
    with pytest.raises(ValueError):
        Codec.decode(data[:cut])


def test_inconsistent_frame_count_is_rejected(codec, clip):
    original = Bitstream.from_bytes(codec.encode(clip, SAMPLE_RATE, global_gain=-20.0))
    with pytest.raises(ValueError, match="frames"):
        Codec.decode(Bitstream(**{**original.__dict__, "n_frames": original.n_frames - 1}).to_bytes())


def test_trailing_payload_is_rejected(codec, clip):
    data = codec.encode(clip, SAMPLE_RATE, global_gain=-20.0)
    with pytest.raises(ValueError, match="bits left"):
        Codec.decode(data + b"\x00\x00")


def test_config_params_are_copied_and_read_only():
    params = {"m": 8}
    config = CodecConfig(algorithm="sct", algorithm_params=params)
    params["m"] = 4
    assert config.algorithm_params["m"] == 8
    with pytest.raises(TypeError):
        config.algorithm_params["m"] = 4


def test_parameter_the_algorithm_does_not_take():
    with pytest.raises(ValueError, match="algorithm 'mdct'"):
        Codec(CodecConfig(algorithm="mdct", algorithm_params={"m": 8}))
