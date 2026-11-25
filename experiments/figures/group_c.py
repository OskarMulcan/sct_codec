"""Co-authored with Claude Opus 5.5"""

import math

import numpy as np

from experiments import config
from experiments.figures import style
from experiments.figures.style import LABELS


def _per_clip(ax, rows: list[dict], value) -> None:
    clips = sorted({row["clip"] for row in rows})
    for index, clip in enumerate(clips):
        chosen = sorted((row for row in rows if row["clip"] == clip), key=lambda row: row["m"])
        ax.plot([row["m"] for row in chosen], [value(row) for row in chosen], label=style.clip_label(clip),
                color=style.CLIP_COLOURS[index], marker=style.SERIES_MARKERS[index % len(style.SERIES_MARKERS)])
    style.log_axis(ax, sorted({row["m"] for row in rows}))
    ax.set_xlabel(LABELS["m"])
    style.fine_y_grid(ax)


def _bars_per_signal(ax, rows: list[dict], signals: list[str], value) -> None:
    """One group of bars per stress signal, one bar per m; signals where the value is undefined get no bar."""
    ms = sorted({row["m"] for row in rows})
    width = 0.8 / len(ms)
    for index, m in enumerate(ms):
        by_signal = {row["signal"]: value(row) for row in rows if row["m"] == m}
        heights = [by_signal.get(signal, math.nan) for signal in signals]
        positions = np.arange(len(signals)) + (index - (len(ms) - 1) / 2) * width
        ax.bar(positions, [h if math.isfinite(h) else 0 for h in heights], width, label=f"$m$ = {m}",
               color=style.SERIES_COLOURS[index], linewidth=0)
    ax.set_xticks(range(len(signals)), [LABELS[signal].replace(" ", "\n") for signal in signals])
    ax.grid(axis="x", visible=False)
    style.fine_y_grid(ax)


def c1_mdct_energy():
    rows, path = style.load("C1")
    fig, axes = style.figure(ncols=2)
    # left: the SNR ceiling of keeping m coefficients, which D1 meets in saturation; right: the share of tonal frames
    _per_clip(axes[0, 0], rows, lambda row: row["snr_db"])
    _per_clip(axes[0, 1], rows, lambda row: row["frames_95"])
    axes[0, 0].set_ylabel(LABELS["topm_snr"])
    axes[0, 1].set_ylabel(LABELS["tonal"])
    axes[0, 1].set_ylim(0, 1.02)
    for ax in axes[0]:
        ax.set_xlabel("$m$")
    style.legend_position(fig, axes[0, 1])
    return fig, [path]


def c2_sct_vs_mdct():
    rows, path = style.load("C2")
    fig, axes = style.figure(ncols=2)
    _per_clip(axes[0, 0], rows, lambda row: row["recall"])
    _per_clip(axes[0, 1], rows, lambda row: row["mdct_top_m_snr_db"] - row["sct_snr_db"])
    axes[0, 0].set_ylabel(LABELS["recall"])
    axes[0, 0].set_ylim(0, 1.02)
    axes[0, 1].set_ylabel(LABELS["snr_gap"])
    axes[0, 1].axhline(0, color=style.INK_MUTED, linewidth=0.8)
    style.legend_position(fig, axes[0, 0])
    return fig, [path]


def c3_stress():
    rows, path = style.load("C3")
    signals = [signal for signal in config.STRESS_SIGNALS if any(row["signal"] == signal for row in rows)]
    # silence has no frames to measure, so recall and the SNR gap are undefined there; only its candidate count is shown
    measured = [signal for signal in signals if signal != "silence"]
    fig, axes = style.figure(ncols=3, height_ratio=0.4)
    _bars_per_signal(axes[0, 0], rows, measured, lambda row: row["recall"])
    axes[0, 0].set_ylabel(LABELS["recall"])
    axes[0, 0].set_ylim(0, 1.02)
    _bars_per_signal(axes[0, 1], rows, measured, lambda row: row["mdct_top_m_snr_db"] - row["sct_snr_db"])
    axes[0, 1].set_ylabel(LABELS["snr_gap"])
    axes[0, 1].axhline(0, color=style.INK_MUTED, linewidth=0.8)
    _bars_per_signal(axes[0, 2], rows, signals, lambda row: row["candidates"])
    axes[0, 2].axhline(config.N, color=style.INK_MUTED, linewidth=0.8, linestyle="--")
    axes[0, 2].set_ylabel(LABELS["candidates"])
    axes[0, 2].set_ylim(0, config.N * 1.05)
    style.legend_position(fig, axes[0, 0])
    return fig, [path]


FIGURES = {"C1": c1_mdct_energy, "C2": c2_sct_vs_mdct, "C3": c3_stress}
