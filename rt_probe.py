"""
Calibration probe for the synthetic-memory RT replay. ONE process, ONE lc0
engine, flushing every line. For each sampled ply of one game it runs the
search at several CONSTANT memory levels (no decay) and prints the sims grid —
the empirical (memory count -> sims to decision) mapping, per position. Use it
to pick vpi-threshold / n0 / tau: find the level giving the ply-1 sims you
want on the poster, the level where sims saturate, and solve for n0, tau.

Run on a GPU node (needs lc0), e.g. inside a salloc:
    python rt_probe.py --replay rt_replay.csv --lc0-path <lc0> \
        --backend-opts max_batch=8 --n-plies 10 --ply-stride 3 \
        --n0-levels 0,100,200,400,800,4000 --vpi-threshold 0.01
"""
import argparse
import csv
import time
from collections import defaultdict

import bulletchess

from game_state import ChessGameState
from lc0_evaluator import Lc0WDLEvaluator
from mcts import BayesianMCTS
from rt_vs_ply import SyntheticMemory


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", required=True)
    ap.add_argument("--n0-levels", default="0,100,200,400,800,4000",
                    help="comma-separated constant memory counts; 0 = memoryless")
    ap.add_argument("--lc0-path", default="lc0")
    ap.add_argument("--weights", default="nets/maia-1800.pb.gz")
    ap.add_argument("--backend", default=None)
    ap.add_argument("--backend-opts", default="")
    ap.add_argument("--max-sims", type=int, default=300)
    ap.add_argument("--vpi-threshold", type=float, default=0.01)
    ap.add_argument("--n-plies", type=int, default=10, help="decision plies to test")
    ap.add_argument("--ply-stride", type=int, default=3)
    ap.add_argument("--game-index", type=int, default=0)
    args = ap.parse_args()

    levels = [float(x) for x in args.n0_levels.split(",")]

    games = defaultdict(list)
    with open(args.replay) as f:
        for row in csv.DictReader(f):
            games[row["gid"]].append(row)
    gid = sorted(games)[args.game_index]
    rows = sorted(games[gid], key=lambda r: int(r["move_ply"]))
    print(f"game {gid} ({len(rows)} plies), threshold={args.vpi_threshold}, "
          f"cap={args.max_sims}", flush=True)

    print("starting lc0...", flush=True)
    t = time.time()
    ev = Lc0WDLEvaluator(args.weights, lc0_path=args.lc0_path, backend=args.backend,
                         n_engines=1, cache_root="cache",
                         backend_opts=args.backend_opts or None)
    print(f"  lc0 up in {time.time()-t:.1f}s", flush=True)

    header = f"{'ply':>4} | " + " ".join(f"n={int(lv):>5}" for lv in levels)
    print(f"\nsims to decision at each constant memory level:\n{header}",
          flush=True)

    board = bulletchess.Board()
    tested = 0
    for idx, r in enumerate(rows):
        if tested >= args.n_plies:
            break
        if idx % args.ply_stride == 0:
            state = ChessGameState(board=board.copy())
            if not state.is_terminal():
                cells = []
                for lv in levels:
                    mem = (SyntheticMemory(ev, lv, float("inf"))
                           if lv > 0 else None)
                    _, sims = BayesianMCTS(memory=mem, rollout_policy=ev,
                                           enable_solver=True).search(
                        state, args.max_sims, args.vpi_threshold, decide=False)
                    cells.append(f"{sims:>7}")
                print(f"{int(r['move_ply']):>4} | " + " ".join(cells), flush=True)
                tested += 1

        try:
            board.apply(bulletchess.Move.from_uci(r["move_uci"]))
        except Exception:
            break


if __name__ == "__main__":
    main()
