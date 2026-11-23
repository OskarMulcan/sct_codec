"""Co-authored with Claude Opus 5.5"""

import math

from experiments.figures import style
from experiments.figures.style import LABELS

H1_THRESHOLD = 0.95


def b1_capacity():
    rows, path = style.load("B1")
    fig, axes = style.figure()
    ax = axes[0, 0]
    stats = style.summary(rows, ["buckets", "attenuation", "m"], "recall")
    arms = sorted({(buckets, attenuation) for buckets, attenuation, _ in stats})
    for buckets, attenuation in arms:
        ms = sorted(m for b, a, m in stats if (b, a) == (buckets, attenuation))
        colour = style.SERIES_COLOURS[sorted({b for b, _ in arms}).index(buckets)]
        line = "-" if attenuation == 140.0 else "--"
        style.line_with_band(ax, ms, [stats[buckets, attenuation, m] for m in ms],
                             f"$B$ = {buckets}, {attenuation:.0f} dB", color=colour, linestyle=line, marker="o")
    style.log_axis(ax, [1, 2, 4, 8, 16, 32, 64])
    ax.set_xlabel(LABELS["m"])
    ax.set_ylabel(LABELS["recall"])
    ax.axhline(H1_THRESHOLD, color=style.INK_MUTED, linestyle=":", label=LABELS["h1_threshold"])
    # start the axis just below the lowest band (to the nearest 0.05), since recall never falls near 0
    lowest = min(low for _, low, _ in stats.values())
    ax.set_ylim(math.floor(lowest * 20) / 20, 1.005)
    style.fine_y_grid(ax)
    style.legend_position(fig, ax, ncols=3)
    return fig, [path]


def b2_noise():
    rows, path = style.load("B2")
    rows = [row for row in rows if row["snr_db"] is not None]
    fig, axes = style.figure(ncols=2)
    for ax, (sct, exact, label) in zip(axes[0], [("recall", "mdct_top_m_recall", "recall"), ("frame_snr", "mdct_top_m_frame_snr", "frame_snr")]):
        for column, colour, name in [(sct, style.AQUA, "sct"), (exact, style.ORANGE, "mdct_top_m")]:
            stats = style.summary(rows, ["snr_db"], column)
            levels = sorted(stats)
            style.line_with_band(ax, [level[0] for level in levels], [stats[level] for level in levels], LABELS[name], color=colour, marker="o")
        ax.set_xlabel(LABELS["input_snr"])
        ax.set_ylabel(LABELS[label])
        style.fine_y_grid(ax)
    style.legend_position(fig, axes[0, 0])
    return fig, [path]


def b3_ablation():
    rows, path = style.load("B3")
    rows = [row for row in rows if row["estimation_rounds"] == 0]
    recall = style.summary(rows, ["d", "attenuation", "rounds"], "recall")
    flops = style.summary(rows, ["d", "attenuation", "rounds"], "flops")
    fig, axes = style.figure(height_ratio=0.6)
    ax = axes[0, 0]
    lines = {140.0: "-", 80.0: "--", 60.0: ":"}
    for d, colour in zip([1, 2, 3], style.SERIES_COLOURS):
        for attenuation, line in lines.items():
            keys = sorted(key for key in recall if key[:2] == (d, attenuation))
            ax.plot([flops[key][0] for key in keys], [recall[key][0] for key in keys], color=colour, linestyle=line, marker="o",
                    label=f"$d$ = {d}, {attenuation:.0f} dB")
    style.log_axis(ax, [25_000, 50_000, 100_000, 150_000], scale=1000)
    ax.set_xlabel(LABELS["flops"])
    ax.set_ylabel(LABELS["recall"])
    style.fine_y_grid(ax)
    style.legend_position(fig, ax, ncols=3)
    return fig, [path]


def b4_cost():
    rows, path = style.load("B4")
    stats = style.summary(rows, ["series", "n"], "cost_ratio")
    fig, axes = style.figure()
    ax = axes[0, 0]
    for series, colour, label in [("fixed_B", style.BLUE, "$B$ = 128"), ("scaled_B", style.ORANGE, "$B$ = $N$/8")]:
        ns = sorted(n for s, n in stats if s == series)
        style.line_with_band(ax, ns, [stats[series, n] for n in ns], label, color=colour, marker="o")
    ax.axhline(1.0, color=style.INK_MUTED, linewidth=0.8)
    style.log_axis(ax, [512, 1024, 2048, 4096, 8192, 16384])
    style.log_axis(ax, [0.25, 0.5, 1, 2, 4, 8], axis="y")
    style.fine_y_grid(ax, [0.375, 0.75, 1.5, 3, 6])
    ax.set_xlabel(LABELS["n"])
    ax.set_ylabel(LABELS["cost_ratio"])
    style.legend_position(fig, ax)
    return fig, [path]


def b5_off_grid():
    rows, path = style.load("B5")
    fig, axes = style.figure(ncols=2)
    n99 = style.summary(rows, ["delta"], "n99")
    deltas = sorted(key[0] for key in n99)
    style.line_with_band(axes[0, 0], deltas, [n99[(d,)] for d in deltas], "", color=style.BLUE, marker="o")
    axes[0, 0].set_ylabel(LABELS["n99"])
    for column, colour, name in [("sct_snr_db", style.AQUA, "sct"), ("mdct_top_m_snr_db", style.ORANGE, "mdct_top_m")]:
        stats = style.summary(rows, ["delta"], column)
        style.line_with_band(axes[0, 1], deltas, [stats[(d,)] for d in deltas], LABELS[name], color=colour, marker="o")
    axes[0, 1].set_ylabel(LABELS["frame_snr"])
    style.legend_position(fig, axes[0, 1])
    for ax in axes[0]:
        ax.set_xlabel(LABELS["delta"])
    return fig, [path]


FIGURES = {"B1": b1_capacity, "B2": b2_noise, "B3": b3_ablation, "B4": b4_cost, "B5": b5_off_grid}
