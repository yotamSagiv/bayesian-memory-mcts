# greedy_baseline.py
"""
Eval-only reference: accuracy of just playing maia's top move (1-ply WDL,
no search). This is the floor the MCTS builds on — the "+search" contribution
in the eval -> +search -> +memory decomposition, and the reference line on the
frontier figure.

Usage (needs lc0 + weights, so run on della):
    python greedy_baseline.py --lc0-path <lc0> [--out results/greedy.json]
"""
import argparse
import csv
import json
import multiprocessing as mp
import os

import bulletchess

from lc0_evaluator import Lc0WDLEvaluator
from frontier_experiment import puzzle_position, SUITE_PATH, WEIGHTS

_EVAL = None


def _init(weights, backend, lc0_path, backend_opts):
    global _EVAL
    _EVAL = Lc0WDLEvaluator(weights, lc0_path=lc0_path, backend=backend,
                            seed=os.getpid(), n_engines=1, cache_root="cache",
                            backend_opts=backend_opts)


def _q_after(state, uci):
    child = state.apply_action(bulletchess.Move.from_uci(uci))
    if child.is_terminal():
        return 1.0
    w, d, l = _EVAL.wdl(child.board.fen())
    return -(w - l)  # value for the player who just moved


def _run(row):
    state, sol, _ = puzzle_position(row)
    best_uci, best_q = None, -9.0
    for mv in state.get_legal_actions():
        q = _q_after(state, mv.uci())
        if q > best_q:
            best_q, best_uci = q, mv.uci()
    _EVAL.dump_cache()
    return {"puzzle_id": row["PuzzleId"], "rating": int(row["Rating"]),
            "success": int(best_uci == sol), "move": best_uci}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lc0-path", default="lc0")
    ap.add_argument("--weights", default=WEIGHTS)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--backend-opts", type=str, default="",
                    help="lc0 --backend-opts, e.g. max_batch=8 on CUDA")
    ap.add_argument("--out", default="results/greedy.json")
    args = ap.parse_args()

    with open(SUITE_PATH) as f:
        puzzles = list(csv.DictReader(f))

    with mp.Pool(args.workers, initializer=_init,
                 initargs=(args.weights, args.backend, args.lc0_path,
                           args.backend_opts or None)) as pool:
        records = pool.map(_run, puzzles)

    acc = sum(r["success"] for r in records) / len(records)
    os.makedirs("results", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"accuracy": acc, "records": records}, f)
    print(f"greedy 1-ply accuracy: {sum(r['success'] for r in records)}/{len(records)} = {100*acc:.1f}%")


if __name__ == "__main__":
    main()
