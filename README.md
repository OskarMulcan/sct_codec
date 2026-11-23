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
