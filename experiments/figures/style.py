"""Co-authored with Claude Opus 5.5"""

import io
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator, FuncFormatter, NullFormatter, ScalarFormatter

from experiments import results_io

TEXT_WIDTH_CM = 15.5
FIGURES = results_io.RESULTS / "figures"

INK = "#1f1f1e"
INK_MUTED = "#5f5e5a"
GRID = "#e4e3df"
GRID_MINOR = "#f0efec"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
NEUTRAL = "#8a8984"
NEUTRAL_LIGHT = "#c4c3be"

CONFIG_STYLES = {
    "MDCT": {"color": BLUE, "marker": "o", "linestyle": "-"},
    "MDCT-top-8": {"color": ORANGE, "marker": "o", "linestyle": "--"},
    "MDCT-top-16": {"color": ORANGE, "marker": "s", "linestyle": "--"},
    "MDCT-top-32": {"color": ORANGE, "marker": "D", "linestyle": "--"},
    "SCT-8": {"color": AQUA, "marker": "o", "linestyle": "-."},
    "SCT-16": {"color": AQUA, "marker": "s", "linestyle": "-."},
    "SCT-32": {"color": AQUA, "marker": "D", "linestyle": "-."},
    "mp3": {"color": NEUTRAL, "marker": "^", "linestyle": ":"},
    "aac": {"color": NEUTRAL_LIGHT, "marker": "v", "linestyle": ":"},
}
SERIES_COLOURS = [BLUE, ORANGE, AQUA]
CLIP_COLOURS = [BLUE, ORANGE, AQUA, "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SERIES_MARKERS = ["o", "s", "D", "^", "v"]
SERIES_LINES = ["-", "--", ":", "-."]

CLIP_LABELS = {
    "Liquid_Drum_And_Bass.wav": "Drum and bass",
    "SQAM-27_castanets.wav": "Kastaniety",
    "SQAM-35_glockenspiel.wav": "Dzwonki",
    "SQAM-40_harpsichord.wav": "Klawesyn",
    "SQAM-49_female_speech_english.wav": "Mowa (kobieta)",
    "SQAM-50_male_speech_english.wav": "Mowa (mężczyzna)",
    "SQAM-55_trumpet_haydn.wav": "Trąbka",
}

LABELS = {
    "m": "Liczba zachowanych współczynników $m$",
    "recall": "Czułość",
    "h1_threshold": "próg H1",
    "input_snr": "SNR wejściowy [dB]",
    "frame_snr": "SNR ramki [dB]",
    "n": "Rozmiar bloku $N$",
    "cost_ratio": r"Względny koszt $\rho$",
    "flops": "Operacje na ramkę [tys.]",
    "cost": "Koszt $C$ na ramkę [tys. operacji]",
    "topm_snr": "SNR MDCT-top-$m$ [dB]",
    "offset": r"Przesunięcie tonu $\xi$ [prążki]",
    "n99": "Współczynniki dla 99% energii",
    "captured": "Udział energii w $m$ największych",
    "tonal": r"Ramki z $\geq$ 95% energii w top-$m$",
    "snr_gap": "SNR MDCT-top-$m$ − SNR SCT [dB]",
    "bitrate": "Przepływność [kbit/s]",
    "snr": "SNR [dB]",
    "time_share": "Udział w czasie kodowania",
    "analysis_s": "Analiza",
    "gain_s": "Dobór wzmocnienia",
    "writing_s": "Kwantyzacja i zapis",
    "mdct_reference": "MDCT (odniesienie)",
    "candidates": "Kandydaci na ramkę",
    "clicks": "Impulsy",
    "white_noise": "Szum biały",
    "silence": "Cisza",
    "sct": "SCT",
    "mdct_top_m": "MDCT-top-$m$",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.edgecolor": INK_MUTED,
    "axes.labelcolor": INK,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "lines.linewidth": 0.7,
    "lines.markersize": 4.5,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
})
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
logging.getLogger("fontTools").setLevel(logging.ERROR)


def figure(ncols: int = 1, nrows: int = 1, height_ratio: float = 0.55, sharey: bool = False):
    width = TEXT_WIDTH_CM / 2.54
    size = (width, width * height_ratio * nrows)
    return plt.subplots(nrows, ncols, figsize=size, sharey=sharey, squeeze=False, layout="constrained")


def save(fig, name: str, sources: list[Path]) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.pdf"
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_formatter(), ScalarFormatter):
                axis.set_major_formatter(FuncFormatter(lambda value, _: format_number(value)))
    buffer = io.BytesIO()
    fig.savefig(buffer, format="pdf", metadata={"Subject": "data: " + ", ".join(source.name for source in sources)})
    plt.close(fig)
    # write next to the target and rename, so a failed write never leaves a broken PDF where the thesis expects one
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(buffer.getvalue())
    temporary.replace(path)
    return path


def clip_label(clip: str) -> str:
    return CLIP_LABELS.get(clip) or Path(clip).stem.replace("_", " ")


def format_number(value: float) -> str:
    return f"{value:g}".replace(".", ",")


def log_axis(ax, ticks: list[float], axis: str = "x", base: int = 2, scale: float = 1) -> None:
    if axis == "x":
        ax.set_xscale("log", base=base)
        ax.set_xticks(ticks, [format_number(t / scale) for t in ticks])
    else:
        ax.set_yscale("log", base=base)
        ax.set_yticks(ticks, [format_number(t / scale) for t in ticks])
    ax.minorticks_off()


def fine_y_grid(ax, ticks: list[float] | None = None) -> None:
    """Unlabelled helper lines between the y ticks: halves of each major step, or the given positions on a log axis."""
    if ticks is None:
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    else:
        ax.set_yticks(ticks, minor=True)
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="y", which="minor", length=0)
    ax.grid(True, which="minor", axis="y", color=GRID_MINOR, linewidth=0.5)


def summary(rows: list[dict], keys: list[str], value: str, band: str = "min-max") -> dict[tuple, tuple[float, float, float]]:
    """Mean and band per group: the full range over seeds, or with band="p10-p90" the 10th-90th percentile."""
    groups: dict[tuple, list[float]] = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in keys), []).append(row[value])
    if band == "min-max":
        return {key: (float(np.mean(v)), float(np.min(v)), float(np.max(v))) for key, v in groups.items()}
    if band != "p10-p90":
        raise ValueError(f"unknown band '{band}', expected 'p10-p90' or 'min-max'")
    return {key: (float(np.mean(v)), float(np.percentile(v, 10)), float(np.percentile(v, 90))) for key, v in groups.items()}


def legend_position(fig, ax, ncols: int = 4) -> None:
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=min(ncols, len(labels)))


def config_style(name: str) -> dict:
    return CONFIG_STYLES.get(name, {"color": INK_MUTED, "marker": "x", "linestyle": "-"})


def line_with_band(ax, xs: list, stats: list[tuple[float, float, float]], label: str, **style) -> None:
    means, lows, highs = zip(*stats)
    ax.fill_between(xs, lows, highs, color=style.get("color"), alpha=0.15, linewidth=0)
    ax.plot(xs, means, label=label, **style)


def load(experiment: str) -> tuple[list[dict], Path]:
    path = results_io.latest(experiment)
    return results_io.load_rows(path), path
