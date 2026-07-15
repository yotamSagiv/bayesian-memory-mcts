# rt_vs_ply.py
"""
Historical replay: model sims-to-decision vs. ply, memory vs. memoryless, on
real Lichess games — the chess analogue of the submission's Fig 4a, aligned
with human move-time-vs-ply from the SAME games.

Input CSV (one row per ply, from `analysis_results_dec2023_10min`):
    gid, move_ply, board_position, move_time,
    historical_wins, historical_draws, historical_losses

Memory for a position is its real historical W/D/L — the acting player's prior
outcomes there. Opening positions carry rich history (fast), novel middlegame
positions carry none (slow): the fast-slow-fast profile comes from the data,
not from injection.

Run on della (needs lc0):
    python rt_vs_ply.py --games rt_games.csv --lc0-path <lc0> --out results/rt_vs_ply.json
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
from collections import defaultdict

from game_state import ChessGameState
from lc0_evaluator import Lc0WDLEvaluator
from mcts import BayesianMCTS
from memory import EpisodicMemoryStore

_EVAL = None


def _init(weights, backend, lc0_path):
    global _EVAL
    _EVAL = Lc0WDLEvaluator(weights, lc0_path=lc0_path, backend=backend,
                            seed=os.getpid(), n_engines=1, cache_root="cache")


def _outcomes(w, d, l, cap):
    """Historical W/D/L counts -> a list of outcome samples, capped per position
    so a hyper-familiar opening doesn't inject thousands of traces."""
    outs = [1.0] * int(w) + [0.0] * int(d) + [-1.0] * int(l)
    return outs[:cap]


def run_game(args):
    gid, rows, with_memory, max_sims, vpi_threshold, mem_cap = args

    memory = None
    if with_memory:
        memory = EpisodicMemoryStore()
        for r in rows:
            outs = _outcomes(r["historical_wins"], r["historical_draws"],
                             r["historical_losses"], mem_cap)
            if outs:
                memory.add(ChessGameState(fen=r["board_position"]), outs)

    records = []
    for r in rows:
        state = ChessGameState(fen=r["board_position"])
        if state.is_terminal():
            continue
        mcts = BayesianMCTS(memory=memory, rollout_policy=_EVAL, enable_solver=True)
        _, sims = mcts.search(state, max_sims, vpi_threshold)
        records.append({
            "gid": gid,
            "ply": int(r["move_ply"]),
            "with_memory": int(with_memory),
            "sims": sims,
            "move_time": float(r["move_time"]),
        })

    _EVAL.dump_cache()
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", required=True, help="per-ply CSV (see module docstring)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-sims", type=int, default=300)
    ap.add_argument("--vpi-threshold", type=float, default=0.01)
    ap.add_argument("--mem-cap", type=int, default=50, help="max memory traces per position")
    ap.add_argument("--limit", type=int, default=0, help="only the first N games")
    ap.add_argument("--lc0-path", default="lc0")
    ap.add_argument("--weights", default="nets/maia-1800.pb.gz")
    ap.add_argument("--backend", default=None)
    ap.add_argument("--out", default="results/rt_vs_ply.json")
    args = ap.parse_args()

    games = defaultdict(list)
    with open(args.games) as f:
        for row in csv.DictReader(f):
            games[row["gid"]].append(row)
    for rows in games.values():
        rows.sort(key=lambda r: int(r["move_ply"]))

    gids = list(games)
    if args.limit:
        gids = gids[:args.limit]

    tasks = [(gid, games[gid], wm, args.max_sims, args.vpi_threshold, args.mem_cap)
             for gid in gids for wm in (True, False)]
    print(f"{len(gids)} games x 2 conditions = {len(tasks)} replays "
          f"(~{sum(len(games[g]) for g in gids)} plies each side)")

    os.makedirs("results", exist_ok=True)
    all_records = []
    with mp.Pool(args.workers, initializer=_init,
                 initargs=(args.weights, args.backend, args.lc0_path)) as pool:
        for i, recs in enumerate(pool.imap_unordered(run_game, tasks)):
            all_records.extend(recs)
            if (i + 1) % 20 == 0 or i + 1 == len(tasks):
                json.dump({"records": all_records}, open(args.out, "w"))
                print(f"  {i+1}/{len(tasks)} replays done", flush=True)

    json.dump({"records": all_records}, open(args.out, "w"))
    print(f"Wrote {len(all_records)} records to {args.out}")


if __name__ == "__main__":
    main()
