# plot_rt_vs_ply.py
"""
Poster figure from rt_vs_ply.py results: mean search iterations to decision vs.
ply, memory vs. memoryless, averaged over replayed Lichess games. Optional
second panel: the same games' human move times vs. ply.

Merges sharded outputs automatically.

Usage:
    python plot_rt_vs_ply.py [--results 'results/rt_vs_ply*.json'] [--min-games 10]
"""
import argparse
import glob
import json
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt

COLOR_MEMLESS = "#e34948"
COLOR_MEMORY = "#2a78d6"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"


def style_ax(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=10)
    ax.grid(True, axis="both", color="#e5e4e0", linewidth=0.6)
    ax.set_axisbelow(True)


def curve(records, key, min_games, rng):
    """-> plies, mean, lo, hi — per-ply mean of ``key`` with a bootstrap CI
    over games (the unit of evidence), keeping plies with >= min_games."""
    by_ply = defaultdict(dict)  # ply -> gid -> [values]
    for r in records:
        if r.get(key) is None:
            continue
        by_ply[r["ply"]].setdefault(r["gid"], []).append(r[key])

    plies, mean, lo, hi = [], [], [], []
    for ply in sorted(by_ply):
        per_game = np.array([np.mean(v) for v in by_ply[ply].values()])
        if len(per_game) < min_games:
            continue
        idx = rng.integers(0, len(per_game), size=(1000, len(per_game)))
        boot = per_game[idx].mean(axis=1)
        plies.append(ply)
        mean.append(per_game.mean())
        lo.append(np.percentile(boot, 2.5))
        hi.append(np.percentile(boot, 97.5))
    return plies, np.array(mean), np.array(lo), np.array(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/rt_vs_ply*.json",
                    help="glob over result files (shards merged)")
    ap.add_argument("--min-games", type=int, default=10,
                    help="drop plies with fewer contributing games")
    ap.add_argument("--out-prefix", default="results/fig_rt")
    args = ap.parse_args()

    records = []
    for path in sorted(glob.glob(args.results)):
        records.extend(json.load(open(path))["records"])
    n_games = len({r["gid"] for r in records})
    print(f"{len(records)} records from {n_games} games "
          f"({len(glob.glob(args.results))} files)")

    rng = np.random.default_rng(0)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.8))

    # Panel A: model deliberation vs ply
    for wm, color, label in ((0, COLOR_MEMLESS, "No memory"),
                             (1, COLOR_MEMORY, "Memory")):
        recs = [r for r in records if r["with_memory"] == wm]
        plies, mean, lo, hi = curve(recs, "sims", args.min_games, rng)
        ax.plot(plies, mean, "-o", color=color, linewidth=2, markersize=4,
                label=label, zorder=3)
        ax.fill_between(plies, lo, hi, color=color, alpha=0.18, linewidth=0)
    ax.set_xlabel("Ply", fontsize=12, color=TEXT_PRIMARY)
    ax.set_ylabel("Search iterations to decision", fontsize=12, color=TEXT_PRIMARY)
    ax.set_title("Model: memory front-loads familiarity", fontsize=12,
                 color=TEXT_PRIMARY, fontweight="bold", loc="left")
    ax.legend(frameon=False, fontsize=10, loc="lower right")

    # Panel B: human move times from the same games (memory condition rows
    # carry the same move_time; use one condition to avoid double counting)
    recs = [r for r in records if r["with_memory"] == 1]
    plies, mean, lo, hi = curve(recs, "move_time", args.min_games, rng)
    ax2.plot(plies, mean, "-o", color=TEXT_SECONDARY, linewidth=2, markersize=4,
             zorder=3)
    ax2.fill_between(plies, lo, hi, color=TEXT_SECONDARY, alpha=0.18, linewidth=0)
    ax2.set_xlabel("Ply", fontsize=12, color=TEXT_PRIMARY)
    ax2.set_ylabel("Human move time (s)", fontsize=12, color=TEXT_PRIMARY)
    ax2.set_title("Humans: same games", fontsize=12,
                  color=TEXT_PRIMARY, fontweight="bold", loc="left")

    for a in (ax, ax2):
        style_ax(a)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{args.out_prefix}.{ext}", dpi=200)
    print(f"Wrote {args.out_prefix}.[pdf,png]")


if __name__ == "__main__":
    main()
