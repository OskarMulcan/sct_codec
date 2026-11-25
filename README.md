# SCT codec

Experimental audio codec: the encoder analyses with either the MDCT or a sparse DCT-IV (SCT, after
Hassanieh, Indyk, Katabi and Price 2012); the decoder always synthesises with the IMDCT.

Both directions use a fast DCT-IV (an N/2-point complex FFT with pre- and post-twiddles), so N must be a
power of two; its operation count, `opcount.fast_dct_iv`, is what the MDCT records and what SCT is compared against.

Requires Python 3.12 or newer.

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest
python main.py encode audio/clip.wav out.sctc --algorithm sct --m 8 --bitrate 8000
python main.py decode out.sctc decoded.wav
```

Layout: `src/codec/algorithm` (MDCT, MDCT top-m, SCT), `src/codec/quantization` (power-law quantiser,
one step 2^(g/4) for the whole file), `src/codec/entropy` (run-length Exp-Golomb coder), `src/opcount.py`
(operation counter for hypothesis H2), `src/metrics.py` (SNR, segmental SNR, bitrate).

## Modules

Codec (`src/`):

- `main.py` – command line: `encode` reads a WAV and writes an `.sctc` file, `decode` turns it back into a WAV.
- `src/codec/codec.py` – the `Codec` class: analysis, quantisation and entropy coding on encode, IMDCT synthesis on decode. Takes either a fixed global gain or a target bitrate.
- `src/codec/codec_config.py` – immutable configuration of a codec: algorithm name, N and the algorithm's own parameters.
- `src/codec/registry.py` – maps algorithm names (`mdct`, `sct`, `mdct_top_m`) to classes and checks their parameters. Also builds the back end (quantiser and entropy coder) that every configuration shares.
- `src/codec/rate_control.py` – bisection over the global gain until the encoded size matches the target bitrate.
- `src/codec/spectrum.py` – `Spectrum`: one frame's coefficients as sparse (indices, values) pairs of an N-point spectrum.
- `src/codec/bitstream.py` – the `.sctc` file header (magic, version, algorithm, sample rate, N, counts, gain) and its parsing.
- `src/codec/bit_writer.py`, `src/codec/bit_reader.py` – bit-level writing and reading of fixed-width, variable-width and Exp-Golomb fields.
- `src/codec/bit_widths.py` – lengths of Exp-Golomb codes, computed without writing them (used for the bit count and to pick the code order).
- `src/codec/wav_io.py` – reads 16- and 24-bit PCM WAV mixed down to mono and writes 16-bit WAV.
- `src/codec/algorithm/algorithm.py` – `IAlgorithm`, the interface of an analysis transform: signal in, one `Spectrum` per frame out.
- `src/codec/algorithm/algorithm_helpers.py` – shared pieces of the MDCT: sine window, framing and folding, fast DCT-IV and the IMDCT. Records their operation counts.
- `src/codec/algorithm/mdct.py` – the full MDCT (fold plus fast DCT-IV), the reference analysis.
- `src/codec/algorithm/mdct_top_m.py` – the MDCT that keeps only the m largest coefficients per frame. The sparse reference SCT is compared against.
- `src/codec/algorithm/sct.py` – sparse DCT-IV after Hassanieh et al.: hashing into buckets, location and estimation rounds. Returns m coefficients per frame without the full transform.
- `src/codec/algorithm/flat_window.py` – the flat-top bucket filter of SCT, built from a Dolph-Chebyshev window of given length and attenuation.
- `src/codec/quantization/quantizer.py`, `quantized_frame.py` – the quantiser interface and a frame of quantised integer coefficients.
- `src/codec/quantization/power_law_quantizer.py` – MP3-style power-law quantiser with one step 2^(g/4) for the whole file.
- `src/codec/entropy/entropy_coder.py` – the entropy coder interface: a 1-bit silent-frame flag, then the coder's own fields.
- `src/codec/entropy/exp_golomb_coder.py` – run-length coder: zero runs and magnitudes in Exp-Golomb codes with the cheapest order per frame, then signs.
- `src/opcount.py` – counts multiplications and additions per stage, with closed-form counts of the FFT, DCT-IV and sorting (hypothesis H2).
- `src/metrics.py` – SNR, segmental SNR and bitrate of a decoded signal.

Experiments (`experiments/`):

- `run.py` – runs test group A, then the chosen experiments, writing one CSV and metadata per experiment.
- `config.py` – parameter grids of every experiment, seeds, default SCT parameters and codec configurations.
- `group_b.py`, `group_c.py`, `group_d.py` – the experiments: B on synthetic sparse signals and off-grid tones, C on the sparsity of real clips and stress signals, D on rate-distortion, reference codecs (MP3, AAC), encoder stage timing and WAVs for listening.
- `signals.py` – test signals: m-sparse frames with noise, off-grid tones, stress signals, real clips cut from `audio/`, interior frames.
- `measures.py` – recall, relative error, frame SNR and captured energy of a found support.
- `results_io.py` – timestamped CSV writing and reading under `results/` (or the folder in `SCT_RESULTS`).
- `descriptor.py` – run metadata (times, row count, platform, versions) stored next to each CSV.
- `check.py` – checks the newest CSVs against the grids, definitions, each other and the previous run, and writes the key numbers to `results/check/` (`python -m experiments.check [B|B3] [-v]`).
- `figures/` – thesis figures per group (`group_b.py`, `group_c.py`, `group_d.py`), with shared style in `style.py`.

Frame layout: a 1-bit flag (0 = silent frame), then the nonzero count, the Exp-Golomb orders of the zero runs
and of the magnitudes, the runs, the magnitudes minus one and the signs. The file header holds `SCTC`, the format
version (2), the algorithm name, the sample rate, N, the sample and frame counts and the global gain.

Experiments (test groups B, C, D) run from the repository root and write timestamped CSVs to `results/<ID>/`:

```
python -m experiments.run        # everything
python -m experiments.run C      # one group: B, C or D
python -m experiments.run D1     # one experiment
python -m experiments.run A      # only the implementation checks A1-A7
```

Every run first runs the implementation checks (test group A, `pytest -m verification`) and stops if any fails.
They are written to `results/A/` with the measured quantity of each test (largest error, bit-count or op-count
difference), under the same timestamp as the experiments. `python -m pytest -m verification --verification-report`
does the same without running experiments.

Groups C and D use every WAV in `audio/` (16- or 24-bit), cut to 60 s from the middle; grids and defaults are in `experiments/config.py`. D2 needs `ffmpeg` on the PATH and is skipped without it.

Thesis figures are drawn from the newest CSV of each experiment into `results/figures/<ID>.pdf` (needs `matplotlib`, in `requirements-dev.txt`):

```
python -m experiments.figures        # all, or B / C / D / an id such as D1
```

Size, fonts, colours, axis labels and short clip names are set in `experiments/figures/style.py`.
