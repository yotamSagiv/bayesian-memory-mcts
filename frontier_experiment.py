# frontier_experiment.py
"""
Speed-accuracy frontier: VPI vs VPI + memory.

For each puzzle in the suite, runs Bayesian MCTS (lc0 leaf evaluator,
Q+VPI selection, VPI-threshold stopping) at a range of VPI thresholds,
with and without episodic memory of the solution move. Each threshold
traces one (mean sims-to-decision, accuracy) point per condition; sweeping
the threshold traces the full frontier.

The only difference between the two arms is the memory: n traces of a
winning outcome stored at the position reached by the solution's first
move ('root' injection, as in experiment_runner.py).

Usage:
    python frontier_experiment.py [--workers 6] [--repeats 3] [--mem-n 10]
"""
import argparse
import csv
import random
import json
import multiprocessing as mp
import os
import time

import bulletchess

from game_state import ChessGameState
from lc0_evaluator import Lc0WDLEvaluator
from mcts import BayesianMCTS
from memory import EpisodicMemoryStore

SUITE_PATH = "data/puzzle_suite.csv"
RESULTS_DIR = "results"
WEIGHTS = "nets/maia-1800.pb.gz"

VPI_THRESHOLDS = [0.1, 0.05, 0.02, 0.01, 0.005, 0.001]
# With engine evals at expansion, each iteration costs ~branching-factor
# engine calls, so 300 iterations is already ~9k evaluations of search.
MAX_SIMS = 300

_EVAL = None  # per-worker evaluator


def _init_worker(weights, backend, lc0_path, n_engines, cache_root, backend_opts):
    global _EVAL
    _EVAL = Lc0WDLEvaluator(weights, lc0_path=lc0_path, backend=backend,
                            seed=os.getpid(), n_engines=n_engines,
                            cache_root=cache_root, backend_opts=backend_opts)


def puzzle_position(row):
    """Lichess convention: FEN is pre-setup; Moves[0] reaches the puzzle."""
    moves = row["Moves"].split()
    state = ChessGameState(fen=row["FEN"])
    state = state.apply_action(bulletchess.Move.from_uci(moves[0]))
    return state, moves[1], moves[1:]


def run_puzzle(args):
    row, thresholds, mem_levels, repeats, max_sims = args
    root_state, solution_uci, _ = puzzle_position(row)
    records = []

    for n_mem in mem_levels:
        memory = None
        if n_mem > 0:
            memory = EpisodicMemoryStore()
            sol_state = root_state.apply_action(bulletchess.Move.from_uci(solution_uci))
            memory.add(sol_state, [1.0] * n_mem)

        for thresh in thresholds:
            for rep in range(repeats):
                mcts = BayesianMCTS(
                    memory=memory,
                    rollout_policy=_EVAL,
                    enable_solver=True,
                    use_thompson_sampling=False,
                )
                t0 = time.time()
                q0 = _EVAL.queries
                move, sims = mcts.search(root_state, max_sims, thresh)
                elapsed = time.time() - t0

                move_uci = move.uci() if move else "None"
                records.append({
                    "puzzle_id": row["PuzzleId"],
                    "rating": int(row["Rating"]),
                    "n_mem": n_mem,
                    "vpi_threshold": thresh,
                    "repeat": rep,
                    "success": int(move_uci == solution_uci),
                    "sims": sims,
                    "evals": _EVAL.queries - q0,
                    "time": round(elapsed, 4),
                    "move": move_uci,
                    "proven": int(mcts.root.solved_outcome is not None),
                })

    _EVAL.dump_cache()  # persist this puzzle's new WDL entries
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--mem-levels", type=int, nargs="+", default=[0, 1, 3, 10])
    parser.add_argument("--thresholds", type=float, nargs="+", default=None,
                        help="override the VPI threshold grid (default: full sweep)")
    parser.add_argument("--max-sims", type=int, default=MAX_SIMS)
    parser.add_argument("--backend", type=str, default=None)
    parser.add_argument("--lc0-path", type=str, default="lc0")
    parser.add_argument("--weights", type=str, default=WEIGHTS)
    parser.add_argument("--engines", type=int, default=1,
                        help="lc0 processes per worker. Each process carries a "
                             "~500MB GPU floor (CUDA context + weights), so "
                             "workers x engines x 0.5GB must fit the card: "
                             "32x2 saturated a 40GB A100. 2 enables "
                             "double-buffered expansion evals (~1.9x protocol "
                             "win) when memory allows.")
    parser.add_argument("--cache-root", type=str, default="cache",
                        help="persistent WDL cache dir ('' disables)")
    parser.add_argument("--backend-opts", type=str, default="",
                        help="lc0 --backend-opts, e.g. max_batch=8 on CUDA")
    parser.add_argument("--limit", type=int, default=0, help="Only run first N puzzles (smoke test)")
    parser.add_argument("--puzzle-ids", type=str, nargs="+", default=None,
                        help="run only these PuzzleIds (e.g. a specific hard subset)")
    parser.add_argument("--n-shards", type=int, default=1,
                        help="split puzzles into this many shards for a job array")
    parser.add_argument("--shard-id", type=int, default=0,
                        help="which shard [0, n-shards) this job runs")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    with open(SUITE_PATH) as f:
        puzzles = list(csv.DictReader(f))
    if args.puzzle_ids:
        wanted = set(args.puzzle_ids)
        puzzles = [p for p in puzzles if p["PuzzleId"] in wanted]
    if args.limit:
        puzzles = puzzles[:args.limit]

    mem_levels = args.mem_levels
    thresholds = args.thresholds if args.thresholds is not None else VPI_THRESHOLDS
    tasks = [(row, thresholds, mem_levels, args.repeats, args.max_sims)
             for row in puzzles]
    # The suite is ordered by rating band; shuffle (deterministically) so
    # hard puzzles interleave and the progress line is an honest ETA. Sharding
    # slices AFTER the shuffle, so every shard gets a balanced rating mix.
    random.Random(0).shuffle(tasks)
    if args.n_shards > 1:
        tasks = tasks[args.shard_id::args.n_shards]

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = args.out or os.path.join(RESULTS_DIR, "frontier_results.json")
    if args.n_shards > 1:
        root, ext = os.path.splitext(out_path)
        out_path = f"{root}_shard{args.shard_id}{ext}"

    print(f"shard {args.shard_id}/{args.n_shards}: "
          f"{len(tasks)} puzzles x {len(mem_levels)} mem levels x "
          f"{len(thresholds)} thresholds x {args.repeats} repeats "
          f"= {len(tasks) * len(mem_levels) * len(thresholds) * args.repeats} searches")

    def dump(records):
        with open(out_path, "w") as f:
            json.dump({"config": vars(args), "thresholds": thresholds,
                       "records": records}, f)

    t0 = time.time()
    all_records = []
    with mp.Pool(args.workers, initializer=_init_worker,
                 initargs=(args.weights, args.backend, args.lc0_path,
                           args.engines, args.cache_root or None,
                           args.backend_opts or None)) as pool:
        for i, recs in enumerate(pool.imap_unordered(run_puzzle, tasks)):
            all_records.extend(recs)
            done = i + 1
            if done % 5 == 0 or done == len(tasks):
                elapsed = time.time() - t0
                print(f"  {done}/{len(tasks)} puzzles | {elapsed:.0f}s elapsed | "
                      f"{elapsed / done:.1f}s/puzzle", flush=True)
                dump(all_records)  # checkpoint: a timeout loses nothing

    dump(all_records)
    print(f"Wrote {len(all_records)} records to {out_path}")


if __name__ == "__main__":
    main()
