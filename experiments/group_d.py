"""Co-authored with Claude Opus 5.5"""

import shutil
import subprocess
import tempfile
import time
import warnings
from math import ceil
from pathlib import Path

import numpy as np

from src import metrics
from src.codec.algorithm import algorithm_helpers
from src.codec.bit_writer import BitWriter
from src.codec.bitstream import Bitstream
from src.codec.codec import Codec
from src.codec.codec_config import CodecConfig
from src.codec.rate_control import find_gain
from src.codec.wav_io import read_wav, write_wav
from experiments import config, results_io, signals


def make_codec(name: str, **overrides) -> Codec:
    params = {**config.CODEC_CONFIGS[name], **overrides}
    algorithm = params.pop("algorithm")
    return Codec(CodecConfig(algorithm=algorithm, n=config.N, algorithm_params=params))


def encode_decode(name: str, x: np.ndarray, sample_rate: int, target_kbps: float, **overrides) -> tuple[bytes, np.ndarray]:
    with warnings.catch_warnings():
        # sparse configurations cannot reach high targets; the row's "saturated" column records it
        warnings.simplefilter("ignore", UserWarning)
        data = make_codec(name, **overrides).encode(x, sample_rate, target_bitrate=target_kbps * 1000)
    decoded, _ = Codec.decode(data)
    return data, decoded


def quality(x: np.ndarray, decoded: np.ndarray, size_bytes: int, sample_rate: int, target_kbps: float) -> dict:
    kbps = size_bytes * 8 * sample_rate / len(x) / 1000
    return {
        "bitrate_kbps": kbps,
        "saturated": kbps < 0.99 * target_kbps,
        "snr_db": metrics.snr(x, decoded),
        "segsnr_db": metrics.segmental_snr(x, decoded),
    }


def d1_rate_distortion(point: dict) -> dict:
    """One point of a rate-distortion curve: encode at the target bitrate, decode, compare with the input."""
    x, sample_rate = signals.clip(point["clip"])
    data, decoded = encode_decode(point["config"], x, sample_rate, point["target_kbps"])
    return quality(x, decoded, len(data), sample_rate, point["target_kbps"])


def d1a_seeds(point: dict) -> dict:
    """SNR difference between MDCT-top-8 and SCT-8 at one target bitrate, for one SCT seed (hypothesis H3).

    D1 runs SCT with config.SCT_SEED only; D1a repeats the m = 8 comparison for config.D1A_SEEDS, so seed 0
    reproduces D1. MDCT-top-8 is deterministic and is encoded again in every row to keep rows self-contained.
    """
    x, sample_rate = signals.clip(point["clip"])
    sparse = {"seed": point["seed"]}
    columns = {}
    for prefix, name, overrides in (("sct", config.D1A_CONFIG, sparse), ("top", config.D1A_REFERENCE, {})):
        data, decoded = encode_decode(name, x, sample_rate, point["target_kbps"], **overrides)
        measured = quality(x, decoded, len(data), sample_rate, point["target_kbps"])
        columns.update({f"{prefix}_{key}": value for key, value in measured.items()})
    return {**columns, "snr_diff_db": columns["top_snr_db"] - columns["sct_snr_db"]}


def d2_reference_codec(point: dict) -> dict:
    """The same clip through MP3 (LAME) or AAC (ffmpeg's encoder) at a fixed bitrate, measured the same way as D1.

    LAME scales its input down by about 0.95 by default, which alone caps the SNR at about 26 dB, so the decoded
    signal is first multiplied by the gain that minimises the error energy; the gain is kept in the row.
    """
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH")
    x, sample_rate = signals.clip(point["clip"])
    encoder, suffix = {"mp3": ("libmp3lame", ".mp3"), "aac": ("aac", ".aac")}[point["codec"]]
    with tempfile.TemporaryDirectory() as folder:
        source, encoded, decoded_path = Path(folder, "in.wav"), Path(folder, "out" + suffix), Path(folder, "out.wav")
        write_wav(source, x, sample_rate)
        # no metadata, so the file size is essentially the audio stream
        _ffmpeg("-i", source, "-c:a", encoder, "-b:a", f"{point['target_kbps']}k", "-map_metadata", "-1", encoded)
        _ffmpeg("-i", encoded, decoded_path)
        size = encoded.stat().st_size
        decoded, _ = read_wav(decoded_path)
    lag = _delay(x, decoded, sample_rate)
    aligned = np.zeros_like(x)
    part = decoded[lag:lag + len(x)]
    aligned[:len(part)] = part
    gain = _matched_gain(x, aligned)
    return {"delay_samples": lag, "gain": gain, **quality(x, gain * aligned, size, sample_rate, point["target_kbps"])}


def _ffmpeg(*args) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *map(str, args)], check=True)


def _matched_gain(reference: np.ndarray, decoded: np.ndarray) -> float:
    """Least-squares gain <x, y> / <y, y>, the factor that minimises ||x - g y||^2."""
    return float(np.dot(reference, decoded) / np.dot(decoded, decoded))


def _delay(reference: np.ndarray, decoded: np.ndarray, sample_rate: int, max_lag: int = 4096) -> int:
    """Encoder plus decoder delay in samples (0 to max_lag), from cross-correlation over the first 10 s."""
    length = min(len(reference), len(decoded) - max_lag, 10 * sample_rate)
    segment = decoded[:length + max_lag]
    # cross-correlation through the FFT, sized so that lags 0 to max_lag do not wrap around
    size = 1 << (len(segment) + length - 1).bit_length()
    spectrum = np.fft.rfft(segment, size) * np.conj(np.fft.rfft(reference[:length], size))
    correlation = np.fft.irfft(spectrum, size)[:max_lag + 1]
    return int(np.argmax(correlation))


def d4_listening(point: dict) -> dict:
    """Writes the decoded clip for listening as <clip>_<config>_<kbps>kbps_<timestamp>.wav; the result rows list the files."""
    x, sample_rate = signals.clip(point["clip"])
    if point["config"] == "reference":
        decoded, description = x, "reference"
    else:
        _, decoded = encode_decode(point["config"], x, sample_rate, config.LISTENING_KBPS)
        description = f"{point['config']}_{config.LISTENING_KBPS}kbps"
    name = f"{Path(point['clip']).stem}_{description}_{results_io.STAMP}.wav"
    folder = results_io.RESULTS / "D4" / "listening"
    folder.mkdir(parents=True, exist_ok=True)
    write_wav(folder / name, decoded, sample_rate)
    return {"file": name}


def encode_in_stages(codec: Codec, x: np.ndarray, sample_rate: int, target_bitrate: float) -> tuple[bytes, dict[str, float]]:
    """Codec.encode at a target bitrate, step by step, with the wall time of each stage.

    The stages are the analysis, the gain search and the quantise-and-write pass. The steps repeat
    Codec.encode with the codec's public parts; test_experiments checks that the bytes are the same.
    """
    def encoded_size(spectra, gain: float) -> int:
        frames = [codec.quantizer.quantize(spectrum, gain) for spectrum in spectra]
        return Bitstream.header_size(codec.config.algorithm) + ceil(codec.entropy_coder.bit_count(frames) / 8)

    started = time.perf_counter()
    spectra = codec.algorithm.transform(x)
    analysed = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        gain = find_gain(lambda g: encoded_size(spectra, g), len(x) / sample_rate, target_bitrate)
    chosen = time.perf_counter()
    writer = BitWriter()
    codec.entropy_coder.encode([codec.quantizer.quantize(spectrum, gain) for spectrum in spectra], writer)
    data = Bitstream(
        sample_rate=sample_rate,
        n=codec.config.n,
        algorithm=codec.config.algorithm,
        sample_count=len(x),
        n_frames=len(spectra),
        global_gain=gain,
        payload=writer.to_bytes(),
    ).to_bytes()
    written = time.perf_counter()
    return data, {"analysis_s": analysed - started, "gain_s": chosen - analysed, "writing_s": written - chosen}


def d3_profile(point: dict) -> dict:
    """Wall time of the three encoding stages (analysis, gain search, quantise and write), timed within one encode.

    Each stage is the median of config.PROFILE_REPEATS encodes, so analysis_share = analysis / (sum of the stages)
    stays below 1.
    """
    x, sample_rate = signals.clip(point["clip"])
    codec = make_codec(point["config"])
    stages = {"analysis_s": [], "gain_s": [], "writing_s": []}
    for _ in range(config.PROFILE_REPEATS):
        _, times = encode_in_stages(codec, x, sample_rate, config.PROFILE_KBPS * 1000)
        for name, seconds in times.items():
            stages[name].append(seconds)
    medians = {name: float(np.median(times)) for name, times in stages.items()}
    encode = sum(medians.values())
    return {
        "frames": algorithm_helpers.frame_count(len(x), config.N),
        **medians,
        "encode_s": encode,
        "analysis_share": medians["analysis_s"] / encode,
    }


EXPERIMENTS = {"D1": d1_rate_distortion, "D1a": d1a_seeds, "D2": d2_reference_codec, "D3": d3_profile, "D4": d4_listening}
