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


def plot_frontier(agg, mem_levels, thresholds, out_prefix):
    fig, ax = plt.subplots(figsize=(6.0, 4.6))

    for n in sorted(mem_levels):
        pts = [(agg[(n, t)]["sims"], agg[(n, t)]["accuracy"],
                agg[(n, t)]) for t in sorted(thresholds, reverse=True)
               if (n, t) in agg]
        xs = [p[0] for p in pts]
        ys = [100 * p[1] for p in pts]

        color = condition_color(n, mem_levels)
        label = "No memory" if n == 0 else f"Memory (n={n})"
        ax.plot(xs, ys, "-o", color=color, linewidth=2, markersize=6,
                label=label, zorder=3)

        for x, y, a in pts:
            ax.plot([a["sims_lo"], a["sims_hi"]], [y, y],
                    color=color, alpha=0.35, linewidth=1.2, zorder=2)
            ax.plot([x, x], [100 * a["acc_lo"], 100 * a["acc_hi"]],
                    color=color, alpha=0.35, linewidth=1.2, zorder=2)

    ax.set_xlabel("Mean search iterations to decision", fontsize=12, color=TEXT_PRIMARY)
    ax.set_ylabel("Puzzle accuracy (%)", fontsize=12, color=TEXT_PRIMARY)
    ax.set_title("Memory shifts the speed–accuracy frontier",
                 fontsize=13, color=TEXT_PRIMARY, fontweight="bold", loc="left")
    style_ax(ax)
    ax.legend(frameon=False, fontsize=10, loc="lower right")

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_prefix}_frontier.{ext}", dpi=200)
    print(f"Wrote {out_prefix}_frontier.[pdf,png]")


def plot_dose_response(agg, mem_levels, dose_threshold, out_prefix):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8))

    ns = sorted(mem_levels)
    conds = [agg[(n, dose_threshold)] for n in ns]

    # Panel A: simulations vs dose (the RT twin)
    ax = axes[0]
    y = [c["sims"] for c in conds]
    ax.plot(ns, y, "-o", color=BLUE_RAMP[-1], linewidth=2, markersize=6)
    for n, c in zip(ns, conds):
        ax.plot([n, n], [c["sims_lo"], c["sims_hi"]],
                color=BLUE_RAMP[-1], alpha=0.35, linewidth=1.2)
    ax.set_xlabel("Memory traces (n)", fontsize=12, color=TEXT_PRIMARY)
    ax.set_ylabel("Mean search iterations", fontsize=12, color=TEXT_PRIMARY)
    ax.set_title("Experience → faster decisions", fontsize=12,
                 color=TEXT_PRIMARY, fontweight="bold", loc="left")

    # Panel B: accuracy vs dose
    ax2 = axes[1]
    y2 = [100 * c["accuracy"] for c in conds]
    ax2.plot(ns, y2, "-o", color=BLUE_RAMP[-1], linewidth=2, markersize=6)
    for n, c in zip(ns, conds):
        ax2.plot([n, n], [100 * c["acc_lo"], 100 * c["acc_hi"]],
                 color=BLUE_RAMP[-1], alpha=0.35, linewidth=1.2)
    ax2.set_xlabel("Memory traces (n)", fontsize=12, color=TEXT_PRIMARY)
    ax2.set_ylabel("Puzzle accuracy (%)", fontsize=12, color=TEXT_PRIMARY)
    ax2.set_title("Experience → better decisions", fontsize=12,
                  color=TEXT_PRIMARY, fontweight="bold", loc="left")

    for a in axes:
        style_ax(a)
        a.set_xticks(ns)

    fig.suptitle(f"VPI stopping threshold = {dose_threshold}", fontsize=10,
                 color=TEXT_SECONDARY, x=0.99, ha="right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_prefix}_dose.{ext}", dpi=200)
    print(f"Wrote {out_prefix}_dose.[pdf,png]")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results/frontier_full.json")
    parser.add_argument("--dose-threshold", type=float, default=0.01)
    parser.add_argument("--out-prefix", default="results/fig")
    args = parser.parse_args()

    with open(args.results) as f:
        data = json.load(f)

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

    plot_frontier(agg, mem_levels, thresholds, args.out_prefix)
    plot_dose_response(agg, mem_levels, args.dose_threshold, args.out_prefix)


if __name__ == "__main__":
    main()
