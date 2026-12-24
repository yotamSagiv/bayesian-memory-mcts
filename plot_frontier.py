# plot_frontier.py
"""
Poster figures from frontier_experiment.py results.

Figure 1 (frontier): accuracy vs mean simulations-to-decision, one curve per
memory dose, points parameterized by the VPI stopping threshold. Dominance of
the memory curves = memory makes search both faster and more accurate.

Figure 2 (dose-response): simulations and accuracy vs number of memory traces
at a fixed threshold — the model twin of the empirical experience effect.

Usage:
    python plot_frontier.py [--results results/frontier_full.json] [--dose-threshold 0.01]
"""
import argparse
import glob as globmod
import json
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt

# Validated palette: memoryless = red slot; memory doses = sequential blue ramp
COLOR_MEMLESS = "#e34948"
BLUE_RAMP = ["#9dc3ef", "#5b9be2", "#2a78d6"]  # light -> dark with dose
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"


def aggregate(records):
    """-> {(n_mem, threshold): dict with mean sims/accuracy + bootstrap CIs}

    Compute axis = search iterations (deliberation steps, the RT proxy).
    Engine evaluations are recorded in the results but scale with branching
    factor, which varies across puzzles independently of memory."""
    by_cond = defaultdict(lambda: defaultdict(list))  # (n, t) -> puzzle -> [(succ, sims)]
    for r in records:
        by_cond[(r["n_mem"], r["vpi_threshold"])][r["puzzle_id"]].append(
            (r["success"], r["sims"]))

    rng = np.random.default_rng(0)
    out = {}
    for cond, per_puzzle in by_cond.items():
        # Per-puzzle means first, so bootstrap resamples puzzles (the unit of evidence)
        p_succ = np.array([np.mean([s for s, _ in v]) for v in per_puzzle.values()])
        p_sims = np.array([np.mean([n for _, n in v]) for v in per_puzzle.values()])

        idx = rng.integers(0, len(p_succ), size=(1000, len(p_succ)))
        boot_acc = p_succ[idx].mean(axis=1)
        boot_sims = p_sims[idx].mean(axis=1)

        out[cond] = {
            "accuracy": p_succ.mean(),
            "acc_lo": np.percentile(boot_acc, 2.5),
            "acc_hi": np.percentile(boot_acc, 97.5),
            "sims": p_sims.mean(),
            "sims_lo": np.percentile(boot_sims, 2.5),
            "sims_hi": np.percentile(boot_sims, 97.5),
        }
    return out


def style_ax(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=10)
    ax.grid(True, axis="both", color="#e5e4e0", linewidth=0.6)
    ax.set_axisbelow(True)


def condition_color(n_mem, mem_levels):
    if n_mem == 0:
        return COLOR_MEMLESS
    doses = [m for m in sorted(mem_levels) if m > 0]
    return BLUE_RAMP[doses.index(n_mem) % len(BLUE_RAMP)]


def plot_frontier(agg, mem_levels, thresholds, out_prefix, show_levels=(0, 3),
                  greedy_acc=None):
    """No-memory traces a real speed-accuracy tradeoff (climb the curve);
    a memory condition sits in the top-left corner and never has to move.
    Two conditions only — the memory doses are nearly coincident, so the
    full dose picture belongs in the dose-response figure."""
    fig, ax = plt.subplots(figsize=(6.0, 4.6))

    levels = [n for n in show_levels if any((n, t) in agg for t in thresholds)]
    y_min = 100.0
    for n in levels:
        pts = [(agg[(n, t)]["sims"], 100 * agg[(n, t)]["accuracy"], agg[(n, t)])
               for t in sorted(thresholds, reverse=True) if (n, t) in agg]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        y_min = min(y_min, min(100 * p[2]["acc_lo"] for p in pts))

        color = condition_color(n, mem_levels)
        label = "No memory" if n == 0 else f"Memory (n={n})"
        ax.errorbar(
            xs, ys,
            yerr=[[y - 100 * p[2]["acc_lo"] for y, p in zip(ys, pts)],
                  [100 * p[2]["acc_hi"] - y for y, p in zip(ys, pts)]],
            xerr=[[p[0] - p[2]["sims_lo"] for p in pts],
                  [p[2]["sims_hi"] - p[0] for p in pts]],
            fmt="-o", color=color, ecolor=color, elinewidth=1.0,
            capsize=2, markersize=6, linewidth=2, label=label, zorder=3,
            alpha=0.95,
        )
        # Label the top-left anchor point (loosest threshold) directly.
        ax.annotate(label, (xs[0], ys[0]), textcoords="offset points",
                    xytext=(8, -4 if n == 0 else 6), fontsize=10, color=color,
                    fontweight="bold")

    if greedy_acc is not None:
        ax.axhline(100 * greedy_acc, color=TEXT_SECONDARY, linewidth=1.2,
                   linestyle=(0, (4, 3)), zorder=1)
        ax.annotate("evaluator alone (no search)", (0.98, 100 * greedy_acc),
                    xycoords=("axes fraction", "data"), ha="right",
                    textcoords="offset points", xytext=(0, 4),
                    fontsize=9, color=TEXT_SECONDARY)
        y_min = min(y_min, 100 * greedy_acc)

    ax.set_ylim(max(0, y_min - 4), 101.5)
    ax.set_xlabel("Mean search iterations to decision", fontsize=12, color=TEXT_PRIMARY)
    ax.set_ylabel("Puzzle accuracy (%)", fontsize=12, color=TEXT_PRIMARY)
    ax.set_title("Memory reaches peak accuracy without search",
                 fontsize=13, color=TEXT_PRIMARY, fontweight="bold", loc="left")
    style_ax(ax)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_prefix}_frontier.{ext}", dpi=200)
    print(f"Wrote {out_prefix}_frontier.[pdf,png]")


def plot_dose_response(agg, mem_levels, dose_threshold, out_prefix):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8))

    ns = sorted(mem_levels)
    conds = [agg[(n, dose_threshold)] for n in ns]
    xpos = list(range(len(ns)))  # categorical spacing: 0/1/3/10 evenly spaced

    # Panel A: simulations vs dose (the RT twin)
    ax = axes[0]
    y = [c["sims"] for c in conds]
    ax.errorbar(xpos, y,
                yerr=[[c["sims"] - c["sims_lo"] for c in conds],
                      [c["sims_hi"] - c["sims"] for c in conds]],
                fmt="-o", color=BLUE_RAMP[-1], ecolor=BLUE_RAMP[-1],
                elinewidth=1.0, capsize=2, linewidth=2, markersize=6)
    ax.set_ylabel("Mean search iterations", fontsize=12, color=TEXT_PRIMARY)
    ax.set_title("Experience → faster decisions", fontsize=12,
                 color=TEXT_PRIMARY, fontweight="bold", loc="left")

    # Panel B: accuracy vs dose
    ax2 = axes[1]
    y2 = [100 * c["accuracy"] for c in conds]
    ax2.errorbar(xpos, y2,
                 yerr=[[100 * (c["accuracy"] - c["acc_lo"]) for c in conds],
                       [100 * (c["acc_hi"] - c["accuracy"]) for c in conds]],
                 fmt="-o", color=BLUE_RAMP[-1], ecolor=BLUE_RAMP[-1],
                 elinewidth=1.0, capsize=2, linewidth=2, markersize=6)
    ax2.set_ylabel("Puzzle accuracy (%)", fontsize=12, color=TEXT_PRIMARY)
    ax2.set_title("Experience → better decisions", fontsize=12,
                  color=TEXT_PRIMARY, fontweight="bold", loc="left")

    for a in axes:
        style_ax(a)
        a.set_xticks(xpos)
        a.set_xticklabels([str(n) for n in ns])
        a.set_xlabel("Memory traces (n)", fontsize=12, color=TEXT_PRIMARY)

    fig.suptitle(f"VPI stopping threshold = {dose_threshold}", fontsize=10,
                 color=TEXT_SECONDARY, x=0.99, ha="right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_prefix}_dose.{ext}", dpi=200)
    print(f"Wrote {out_prefix}_dose.[pdf,png]")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results/frontier_full*.json",
                        help="result file or glob (shards are merged)")
    parser.add_argument("--dose-threshold", type=float, default=0.01)
    parser.add_argument("--out-prefix", default="results/fig")
    args = parser.parse_args()

    paths = sorted(globmod.glob(args.results)) or [args.results]
    data = {"records": []}
    for path in paths:
        with open(path) as f:
            data["records"].extend(json.load(f)["records"])
    n_puzzles = len({r["puzzle_id"] for r in data["records"]})
    print(f"{len(data['records'])} records / {n_puzzles} puzzles "
          f"from {len(paths)} file(s)")

    greedy_acc = None
    try:
        with open("results/greedy.json") as f:
            greedy_acc = json.load(f)["accuracy"]
        print(f"greedy 1-ply reference: {100*greedy_acc:.1f}%")
    except FileNotFoundError:
        pass

    records = data["records"]
    mem_levels = sorted({r["n_mem"] for r in records})
    thresholds = sorted({r["vpi_threshold"] for r in records})

    agg = aggregate(records)

    # Console summary
    print(f"{'n_mem':<6} {'thresh':<8} {'acc%':<7} {'sims':<8} {'CI(sims)'}")
    for n in mem_levels:
        for t in sorted(thresholds, reverse=True):
            if (n, t) in agg:
                a = agg[(n, t)]
                print(f"{n:<6} {t:<8} {100*a['accuracy']:<7.1f} {a['sims']:<8.1f} "
                      f"[{a['sims_lo']:.1f}, {a['sims_hi']:.1f}]")

    plot_frontier(agg, mem_levels, thresholds, args.out_prefix, greedy_acc=greedy_acc)
    plot_dose_response(agg, mem_levels, args.dose_threshold, args.out_prefix)


if __name__ == "__main__":
    main()
