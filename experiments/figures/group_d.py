"""Co-authored with Claude Opus 5.5"""

from math import ceil

import numpy as np

from experiments import config
from experiments.figures import style
from experiments.figures.style import LABELS


def _curve(rows: list[dict]) -> tuple[list[dict], dict | None]:
    rows = sorted(rows, key=lambda row: row["target_kbps"])
    reached = [row for row in rows if not row["saturated"]]
    saturated = [row for row in rows if row["saturated"]]
    return reached, saturated[0] if saturated else None


# sparse configurations drawn in D1; m = 32 stays in the CSV (C2 covers it) but would crowd the panels
D1_SPARSE = ["MDCT-top-8", "MDCT-top-16", "SCT-8", "SCT-16"]
D1_SPARSE_MAX_KBPS = 34


def d1_mdct():
    """Rate-distortion curve of the full MDCT, every clip in one panel."""
    rows, path = style.load("D1")
    clips = sorted({row["clip"] for row in rows})
    fig, axes = style.figure(height_ratio=0.6)
    ax = axes[0, 0]
    for index, clip in enumerate(clips):
        chosen = sorted((row for row in rows if row["clip"] == clip and row["config"] == "MDCT"), key=lambda row: row["target_kbps"])
        ax.plot([row["bitrate_kbps"] for row in chosen], [row["snr_db"] for row in chosen], label=style.clip_label(clip),
                color=style.CLIP_COLOURS[index], marker=style.SERIES_MARKERS[index % len(style.SERIES_MARKERS)])
    style.log_axis(ax, [2, 4, 8, 16, 32, 64, 128])
    style.fine_y_grid(ax)
    ax.set_xlabel(LABELS["bitrate"])
    ax.set_ylabel(LABELS["snr"])
    style.legend_position(fig, ax)
    return fig, [path]


def d1_sparse():
    """Sparse configurations per clip, MDCT as a grey reference cut off by the y range; hollow marker = first saturated point."""
    rows, path = style.load("D1")
    clips = sorted({row["clip"] for row in rows})
    ncols = min(3, len(clips))
    fig, axes = style.figure(ncols=ncols, nrows=ceil(len(clips) / ncols), height_ratio=0.3)
    for ax, clip in zip(axes.flat, clips):
        mdct = sorted((row for row in rows if row["clip"] == clip and row["config"] == "MDCT"), key=lambda row: row["target_kbps"])
        ax.plot([row["bitrate_kbps"] for row in mdct], [row["snr_db"] for row in mdct], color=style.NEUTRAL_LIGHT,
                linewidth=1.4, label=LABELS["mdct_reference"], zorder=1)
        snrs = []
        for name in D1_SPARSE:
            reached, stop = _curve([row for row in rows if row["clip"] == clip and row["config"] == name])
            look = style.config_style(name)
            points = reached + ([stop] if stop else [])
            ax.plot([row["bitrate_kbps"] for row in points], [row["snr_db"] for row in points], label=name, **look)
            if stop:
                ax.plot(stop["bitrate_kbps"], stop["snr_db"], marker=look["marker"], color=look["color"], markerfacecolor="white", linestyle="none")
            snrs += [row["snr_db"] for row in points]
        ax.set_ylim(min(snrs) - 1, max(snrs) + 4)
        style.log_axis(ax, [2, 4, 8, 16, 32])
        ax.set_xlim(right=D1_SPARSE_MAX_KBPS)
        ax.set_title(style.clip_label(clip), fontsize=9)
    fig.supxlabel(LABELS["bitrate"], fontsize=9)
    fig.supylabel(LABELS["snr"], fontsize=9)
    spare = axes.flat[len(clips):]
    for ax in spare:
        ax.axis("off")
    if len(spare):
        spare[0].legend(*axes[0, 0].get_legend_handles_labels(), loc="center left")
    else:
        style.legend_position(fig, axes[0, 0], ncols=5)
    return fig, [path]


def d2_reference_codecs():
    """SNR of MDCT (from D1) next to MP3 and AAC at the same target bitrates, one panel per bitrate."""
    references, reference_path = style.load("D2")
    codec_rows, codec_path = style.load("D1")
    clips = sorted({row["clip"] for row in references})
    rates = sorted({row["target_kbps"] for row in references})
    series = [("MDCT", "MDCT", [row for row in codec_rows if row["config"] == "MDCT"])] + [
        (codec, codec.upper(), [row for row in references if row["codec"] == codec]) for codec in config.REFERENCE_CODECS
    ]
    fig, axes = style.figure(ncols=len(rates), height_ratio=0.5, sharey=True)
    height = 0.8 / len(series)
    for ax, rate in zip(axes[0], rates):
        for index, (look, label, chosen) in enumerate(series):
            snrs = {row["clip"]: row["snr_db"] for row in chosen if row["target_kbps"] == rate}
            positions = np.arange(len(clips)) + (index - (len(series) - 1) / 2) * height
            ax.barh(positions, [snrs.get(clip, np.nan) for clip in clips], height, label=label,
                    color=style.config_style(look)["color"], linewidth=0)
        ax.set_yticks(range(len(clips)), [style.clip_label(clip) for clip in clips])
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{rate} kbit/s", fontsize=9)
    for ax in axes[0]:
        ax.set_xlabel(LABELS["snr"])
    style.legend_position(fig, axes[0, 0], ncols=3)
    return fig, [reference_path, codec_path]


D3_STAGES = [("analysis_s", style.BLUE), ("gain_s", style.ORANGE), ("writing_s", style.AQUA)]


def d3_profile():
    """Share of each encoding stage in the encode time, mean over clips; the label is the analysis share."""
    rows, path = style.load("D3")
    names = list(dict.fromkeys(row["config"] for row in rows))
    fig, axes = style.figure(height_ratio=0.3)
    ax = axes[0, 0]
    left = np.zeros(len(names))
    for stage, colour in D3_STAGES:
        shares = np.array([np.mean([row[stage] / row["encode_s"] for row in rows if row["config"] == name]) for name in names])
        ax.barh(names, shares, left=left, color=colour, height=0.5, label=LABELS[stage], linewidth=0)
        if stage == "analysis_s":
            # outside the bar: the MDCT analysis segment is too thin to hold a label
            for position, share in enumerate(shares):
                ax.text(1.01, position, f"analiza {share:.0%}", va="center", fontsize=8, color=style.INK, clip_on=False)
        left += shares
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}".replace(".", ","))
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(LABELS["time_share"])
    style.legend_position(fig, ax, ncols=3)
    return fig, [path]


FIGURES = {"D1": d1_sparse, "D1_mdct": d1_mdct, "D2": d2_reference_codecs, "D3": d3_profile}
