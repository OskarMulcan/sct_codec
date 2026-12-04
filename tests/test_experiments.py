"""Co-authored with Claude Opus 5.5"""

import shutil

import numpy as np
import pytest

from experiments import config, group_c, group_d, measures, results_io, signals
from experiments.group_b import cost_ratio, streams
from experiments.run import EXPERIMENTS, run_experiment, select
from src import metrics
from src.codec.algorithm import algorithm_helpers
from src.codec.algorithm.mdct import MDCT
from src.codec.algorithm.mdct_top_m import MdctTopM
from src.codec.spectrum import Spectrum
from tests.common import N, SAMPLE_RATE, dct_iv_matrix


def two_tones() -> np.ndarray:
    t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    x = 0.3 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 1250 * t)
    return x + 0.001 * np.random.default_rng(0).standard_normal(len(x))


def sparse_signal(m: int, frames: int = 40) -> np.ndarray:
    rng = np.random.default_rng(3)
    spectra = []
    for _ in range(frames + 1):
        positions = np.sort(rng.choice(N, m, replace=False))
        spectra.append(Spectrum(positions, rng.uniform(0.5, 2.0, m) * rng.choice([-1.0, 1.0], m), N))
    return algorithm_helpers.imdct(spectra, N, frames * N)


@pytest.fixture
def fake_clip(monkeypatch, tmp_path):
    def use(x: np.ndarray) -> None:
        monkeypatch.setattr(signals, "clip", lambda name: (x, SAMPLE_RATE))
        group_c._sorted_energy.cache_clear()

    use(two_tones())
    monkeypatch.setattr(results_io, "RESULTS", tmp_path)
    yield use
    group_c._sorted_energy.cache_clear()


def first_point(experiment: str) -> dict:
    grid = config.real_clip_grids(["fake.wav"]).get(experiment) or config.GRIDS[experiment]
    return grid[0]


def test_select():
    names = list(EXPERIMENTS)
    assert select("all", names) == names
    assert select("B", names) == ["B1", "B2", "B3", "B4", "B5"]
    assert select("C", names) == ["C1", "C2", "C3"]
    assert select("D", names) == ["D1", "D1a", "D2", "D3", "D4"]
    assert select("B4", names) == ["B4"]
    with pytest.raises(ValueError):
        select("E", names)


def test_every_experiment_has_a_grid():
    assert set(config.GRIDS) == set(EXPERIMENTS)


@pytest.mark.parametrize("experiment", [name for name in EXPERIMENTS if name[0] == "B" or name == "C3"])
def test_every_synthetic_experiment_runs_its_first_point(experiment, monkeypatch):
    monkeypatch.setattr(config, "FRAMES_PER_SEED", 2)
    point = config.GRIDS[experiment][0]
    rows = run_experiment(experiment, [point])
    assert len(rows) == 1 and rows[0].items() >= point.items()


@pytest.mark.parametrize("experiment", ["C1", "C2", "D1", "D1a", "D3", "D4"])
def test_every_clip_experiment_runs_its_first_point(experiment, fake_clip):
    point = first_point(experiment)
    rows = run_experiment(experiment, [point])
    assert len(rows) == 1 and rows[0].items() >= point.items()


def test_c1_on_an_exactly_sparse_signal(fake_clip):
    fake_clip(sparse_signal(8))
    row = group_c.c1_mdct_energy({"clip": "fake.wav", "m": 8})
    assert row["captured_energy"] == pytest.approx(1.0, abs=1e-9)
    assert row["frames_99"] == 1.0
    assert group_c.c1_mdct_energy({"clip": "fake.wav", "m": 4})["captured_energy"] < 0.9


def test_c1_snr_matches_the_time_domain_snr_of_mdct_top_m(fake_clip):
    x = two_tones()
    row = group_c.c1_mdct_energy({"clip": "fake.wav", "m": 4})
    interior = set(signals.interior_frames(len(x), N))
    exact, top = MDCT(N).transform(x), MdctTopM(N, 4).transform(x)
    decoded = MDCT(N).inverse_transform([top[i] if i in interior else exact[i] for i in range(len(exact))], len(x))
    assert row["snr_db"] == pytest.approx(metrics.snr(x, decoded), abs=0.2)


def test_c2_sct_recovers_an_exactly_sparse_signal():
    row = group_c.sct_vs_mdct(sparse_signal(8), 8)
    assert row["recall"] > 0.95
    assert row["mdct_top_m_snr_db"] > 100
    assert row["captured_ratio"] > 0.99


def test_d1_reaches_the_target_bitrate_when_not_saturated(fake_clip):
    row = group_d.d1_rate_distortion({"clip": "fake.wav", "config": "MDCT", "target_kbps": 32})
    assert not row["saturated"]
    assert 0.99 * 32 <= row["bitrate_kbps"] <= 32


def test_d1_marks_a_sparse_configuration_that_cannot_reach_the_target(fake_clip):
    row = group_d.d1_rate_distortion({"clip": "fake.wav", "config": "MDCT-top-8", "target_kbps": 128})
    assert row["saturated"] and row["bitrate_kbps"] < 0.99 * 128


def test_d1a_with_seed_0_reproduces_d1(fake_clip):
    row = group_d.d1a_seeds({"clip": "fake.wav", "seed": config.SCT_SEED, "target_kbps": 8})
    sct = group_d.d1_rate_distortion({"clip": "fake.wav", "config": "SCT-8", "target_kbps": 8})
    top = group_d.d1_rate_distortion({"clip": "fake.wav", "config": "MDCT-top-8", "target_kbps": 8})
    assert row["sct_snr_db"] == sct["snr_db"] and row["top_snr_db"] == top["snr_db"]
    assert row["snr_diff_db"] == pytest.approx(top["snr_db"] - sct["snr_db"])


def test_d1a_seeds_change_the_sct_result(fake_clip):
    rows = [group_d.d1a_seeds({"clip": "fake.wav", "seed": seed, "target_kbps": 8}) for seed in (0, 1)]
    assert rows[0]["top_snr_db"] == rows[1]["top_snr_db"]
    assert rows[0]["sct_snr_db"] != rows[1]["sct_snr_db"]


@pytest.mark.parametrize("lag", [0, 1, 1024, 2111])
def test_delay_is_found_by_cross_correlation(lag):
    x = np.random.default_rng(4).standard_normal(SAMPLE_RATE)
    delayed = np.concatenate((np.zeros(lag), x, np.zeros(5000)))
    assert group_d._delay(x, delayed, SAMPLE_RATE) == lag


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
@pytest.mark.parametrize("codec", ["mp3", "aac"])
def test_reference_codecs_are_aligned_and_reach_a_sane_snr(codec, fake_clip):
    row = group_d.d2_reference_codec({"clip": "fake.wav", "codec": codec, "target_kbps": 128})
    assert 0 <= row["delay_samples"] < 4096
    assert row["snr_db"] > 20
    assert 0.9 < row["gain"] < 1.1


def test_matched_gain_undoes_a_constant_scale():
    x = np.random.default_rng(5).standard_normal(SAMPLE_RATE)
    assert group_d._matched_gain(x, 0.95 * x) == pytest.approx(1 / 0.95)


def test_sparse_frame_is_the_dct_iv_of_its_coefficients():
    c, support, folded = signals.sparse_frame(N, 8, np.random.default_rng(0))
    np.testing.assert_allclose(folded, dct_iv_matrix(N) @ c, atol=1e-12)
    assert np.array_equal(np.flatnonzero(c), support)


@pytest.mark.parametrize("snr_db", [0.0, 20.0, 60.0])
def test_sparse_frame_noise_has_the_requested_snr(snr_db):
    rng = np.random.default_rng(1)
    measured = []
    for _ in range(100):
        c, _, folded = signals.sparse_frame(N, 8, rng, snr_db)
        clean = dct_iv_matrix(N) @ c
        measured.append(10 * np.log10(np.sum(clean ** 2) / np.sum((folded - clean) ** 2)))
    assert np.mean(measured) == pytest.approx(snr_db, abs=0.5)


def test_noise_levels_share_the_same_frames():
    clean = signals.sparse_frame(N, 8, np.random.default_rng(2), None)
    noisy = signals.sparse_frame(N, 8, np.random.default_rng(2), 30.0)
    np.testing.assert_array_equal(clean[0], noisy[0])


def test_interior_frames_lie_inside_the_signal():
    length = 44100
    for i in signals.interior_frames(length, N):
        assert (i - 1) * N >= 0 and (i + 1) * N <= length
    assert len(signals.interior_frames(length, N)) == length // N - 1


def test_measures_on_a_known_case():
    true = np.zeros(8)
    true[[1, 4]] = [2.0, -1.0]
    assert measures.recall(np.array([1, 5]), np.array([1, 4])) == 0.5
    np.testing.assert_allclose(measures.relative_errors(np.array([1, 5]), np.array([2.2, 0.3]), np.array([1, 4]), true), [0.1])
    assert measures.frame_snr(true, np.array([1, 4]), np.array([2.0, -1.0])) == float("inf")
    assert measures.frame_snr(true, np.array([1]), np.array([2.0])) == pytest.approx(10 * np.log10(5))
    assert measures.coefficients_for_energy(true, 0.99) == 2
    assert measures.captured_energy(true, np.array([1])) == pytest.approx(0.8)


def test_active_frames_drop_silence():
    frames = np.ones((4, 8))
    frames[2] = 0
    assert list(measures.active_frames(frames, -60.0)) == [0, 1, 3]
    assert len(measures.active_frames(np.zeros((3, 8)), -60.0)) == 0


def test_grids_respect_the_sct_constraints():
    from src.codec.algorithm.sct import minimal_window_length
    for point in config.GRIDS["B1"] + config.GRIDS["B3"] + config.GRIDS["B4"]:
        assert 2 * point.get("d", config.D) * point["m"] <= point["buckets"]
        assert minimal_window_length(point["buckets"], point["attenuation"]) <= 4 * point["n"]


def test_same_seed_same_row_and_different_seed_different_row(monkeypatch):
    monkeypatch.setattr(config, "FRAMES_PER_SEED", 3)
    points = config.GRIDS["B1"][:2]
    assert [point["seed"] for point in points] == [0, 1]
    first = run_experiment("B1", points)
    again = run_experiment("B1", points)
    assert first == again
    assert first[0]["frame_snr"] != first[1]["frame_snr"]


def test_streams_are_independent_of_each_other():
    signal, sct = streams("B1", 0)
    assert signal.random() != sct.random()


def test_silence_gives_no_nan_where_it_matters():
    row = run_experiment("C3", [{"signal": "silence", "m": 8}])[0]
    assert row["active_frames"] == 0
    assert row["sct_output_energy"] == 0


def test_result_files_are_timestamped_and_read_back(tmp_path, monkeypatch):
    monkeypatch.setattr(results_io, "STAMP", "2026-11-15_10-48-37")
    path = results_io.result_path("B1", tmp_path)
    assert path.name == "B1_2026-11-15_10-48-37.csv"
    results_io.write_rows(path, [{"n": 1024, "series": "fixed_B", "snr_db": None, "recall": 0.5, "saturated": False}], {"x": 1})
    assert path.with_suffix(".json").exists()
    assert results_io.load_rows(path) == [{"n": 1024, "series": "fixed_B", "snr_db": None, "recall": 0.5, "saturated": False}]


def test_listening_files_are_named_after_clip_config_and_run(fake_clip, monkeypatch):
    monkeypatch.setattr(results_io, "STAMP", "2026-11-15_10-48-37")
    row = group_d.d4_listening({"clip": "loud_pipes.wav", "config": "SCT-16"})
    assert row["file"] == "loud_pipes_SCT-16_32kbps_2026-11-15_10-48-37.wav"
    assert (results_io.RESULTS / "D4" / "listening" / row["file"]).exists()


def test_cost_ratio_counts_reads_and_window_on_both_sides():
    n = 1024
    # SCT doing exactly what the fast DCT-IV does (its flops, N reads) costs the same
    assert cost_ratio(29184, n, 29184, n) == pytest.approx(1.0)
    assert cost_ratio(98048, 24669, 29184, n) == pytest.approx((98048 + 24669 + 3 * n) / (29184 + n + 3 * n))


@pytest.mark.parametrize("name", ["MDCT", "SCT-8"])
def test_staged_encode_writes_the_bytes_of_codec_encode(name):
    x = two_tones()
    codec = group_d.make_codec(name)
    data, times = group_d.encode_in_stages(codec, x, SAMPLE_RATE, 32000)
    assert data == codec.encode(x, SAMPLE_RATE, target_bitrate=32000)
    assert set(times) == {"analysis_s", "gain_s", "writing_s"} and all(t >= 0 for t in times.values())
