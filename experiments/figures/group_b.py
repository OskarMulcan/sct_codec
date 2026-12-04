"""Co-authored with Claude Opus 5.5"""

import math

from experiments import config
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
    """(a) recall against cost for d = 1, 2, 3 (A = 140 dB, estimation on the location rounds), points from left to right L = 3, 5, 7, 9, 13;
    (b) frame SNR against cost for d = 2: three attenuations, and 9 fresh estimation rounds at 140 dB."""
    rows, path = style.load("B3")
    # cost C of chapter 5.4 without window and fold: operations plus sample reads
    rows = [{**row, "cost": (row["flops"] + row["reads"]) / 1000} for row in rows]
    keys = ["d", "attenuation", "estimation_rounds", "rounds"]
    stats = {column: style.summary(rows, keys, column) for column in ["recall", "frame_snr", "cost"]}

    def series(d: int, attenuation: float, fresh: int, column: str) -> tuple[list, list, list]:
        chosen = sorted(key for key in stats[column] if key[:3] == (d, attenuation, fresh))
        return [k[3] for k in chosen], [stats["cost"][k][0] for k in chosen], [stats[column][k][0] for k in chosen]

    fig, axes = style.figure(ncols=2)
    ax = axes[0, 0]
    for index, d in enumerate([1, 2, 3]):
        _, cost, recall = series(d, config.ATTENUATION, 0, "recall")
        ax.plot(cost, recall, color=style.SERIES_COLOURS[index], marker=style.SERIES_MARKERS[index],
                linestyle=style.SERIES_LINES[index], label=f"$d$ = {d}")
    ax.set_xlabel(LABELS["cost"])
    ax.set_ylabel(LABELS["recall"])
    style.fine_y_grid(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3, handlelength=1.5, columnspacing=1.0)

    ax = axes[0, 1]
    for index, attenuation in enumerate([60.0, 80.0, 140.0]):
        _, cost, snr = series(config.D, attenuation, 0, "frame_snr")
        ax.plot(cost, snr, color=style.SERIES_COLOURS[index], marker=style.SERIES_MARKERS[index],
                linestyle=style.SERIES_LINES[index], label=f"$A$ = {attenuation:.0f} dB")
    _, cost, snr = series(config.D, config.ATTENUATION, 9, "frame_snr")
    ax.plot(cost, snr, color=style.NEUTRAL, marker="^", linestyle="-.", label=f"$A$ = {config.ATTENUATION:.0f} dB, 9 nowych rund")
    ax.set_xlabel(LABELS["cost"])
    ax.set_ylabel(LABELS["frame_snr"])
    style.fine_y_grid(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=1, handlelength=1.5)
    return fig, [path]


def b4_cost():
    """(a) rho against N for B = 128 and B = N/8; (b) recall of the same points, against the H1 threshold."""
    rows, path = style.load("B4")
    fig, axes = style.figure(ncols=2)
    series = [("fixed_B", style.BLUE, "$B$ = 128"), ("scaled_B", style.ORANGE, "$B$ = $N$/8")]
    for ax, column in zip(axes[0], ["cost_ratio", "recall"]):
        stats = style.summary(rows, ["series", "n"], column)
        for name, colour, label in series:
            ns = sorted(n for s, n in stats if s == name)
            style.line_with_band(ax, ns, [stats[name, n] for n in ns], label, color=colour, marker="o")
        style.log_axis(ax, [512, 1024, 2048, 4096, 8192, 16384])
        ax.set_xlabel(LABELS["n"])
    ax = axes[0, 0]
    ax.axhline(1.0, color=style.INK_MUTED, linewidth=0.8)
    style.log_axis(ax, [0.25, 0.5, 1, 2, 4, 8], axis="y")
    style.fine_y_grid(ax, [0.375, 0.75, 1.5, 3, 6])
    ax.set_ylabel(LABELS["cost_ratio"])
    ax = axes[0, 1]
    ax.axhline(H1_THRESHOLD, color=style.INK_MUTED, linestyle=":", label=LABELS["h1_threshold"])
    style.fine_y_grid(ax)
    ax.set_ylabel(LABELS["recall"])
    style.legend_position(fig, ax, ncols=3)
    return fig, [path]


def b5_off_grid():
    rows, path = style.load("B5")
    fig, axes = style.figure(ncols=2)
    n99 = style.summary(rows, ["offset"], "n99")
    offsets = sorted(key[0] for key in n99)
    # a property of the tone itself, computed from the exact MDCT, so it gets its own legend instead of a method's
    style.line_with_band(axes[0, 0], offsets, [n99[(d,)] for d in offsets], "cecha sygnału (dokładna MDCT)", color=style.BLUE, marker="o")
    axes[0, 0].set_ylabel(LABELS["n99"])
    axes[0, 0].legend(loc="lower center")
    for column, colour, name in [("sct_snr_db", style.AQUA, "sct"), ("mdct_top_m_snr_db", style.ORANGE, "mdct_top_m")]:
        stats = style.summary(rows, ["offset"], column)
        style.line_with_band(axes[0, 1], offsets, [stats[(d,)] for d in offsets], LABELS[name], color=colour, marker="o")
    axes[0, 1].set_ylabel(LABELS["frame_snr"])
    style.legend_position(fig, axes[0, 1])
    for ax in axes[0]:
        ax.set_xlabel(LABELS["offset"])
        # helper lines every 0.1 bin, so the points at +-0.5 sit on a line
        ax.set_xticks([round(-0.5 + 0.1 * i, 1) for i in range(11)], minor=True)
        ax.grid(True, which="minor", axis="x", color=style.GRID, linewidth=0.6)
        ax.tick_params(axis="x", which="minor", length=0)
    return fig, [path]


FIGURES = {"B1": b1_capacity, "B2": b2_noise, "B3": b3_ablation, "B4": b4_cost, "B5": b5_off_grid}
