"""
Synthetic-memory replay: model search-iterations-to-decision vs. ply, memory vs.
memoryless, on real Lichess games — the chess analogue of the submission's
Fig 4a (whose FIAR version was likewise generated with implanted memories).

Memory is ENGINEERED, not extracted: retrieving a position at game ply k yields
    n(k) = n0 * exp(-k / tau)
outcome samples whose W/D/L proportions are lc0's evaluation of that position
(the player's cached value of a previously-seen state — claim (2) of the paper:
values initialized from memory rather than zero). The density schedule encodes
the empirical fact that position recurrence decays sharply with ply: players
have seen the opening thousands of times and novel middlegames never. Dense
early memory sharpens every root child -> VPI collapses -> few sims; by
middlegame n(k) < 1 -> memoryless behaviour. The memoryless condition never
converges on quiet positions (VPI stopping does not fire in chess middlegames;
see LAB_NOTEBOOK 2026-07-15) and sits at the sim cap — that IS the baseline.

Input: rt_replay.csv from the (retired) extract_rt_data.py —
    gid, move_ply, move_uci, move_time, player_white, white_id, black_id
Only the moves are used; move_time is carried through for the human overlay.

Run on della (needs lc0):
    python rt_vs_ply.py --replay rt_replay.csv --lc0-path <lc0> \
        --backend-opts max_batch=8 --out results/rt_vs_ply.json
"""
import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import time
from collections import defaultdict

import bulletchess

from game_state import ChessGameState
from lc0_evaluator import Lc0WDLEvaluator
from mcts import BayesianMCTS

_EVAL = None


class SyntheticMemory:
    """Engineered memory density. ``retrieve(state)`` returns n(ply) outcome
    samples (+1/0/-1, mover's perspective) proportional to lc0's WDL for the
    position, with n(ply) = n0 * exp(-ply/tau). ply is read off the position's
    own move counters, so density decays identically for game plies and plies
    reached inside the search tree. Duck-types EpisodicMemoryStore for the
    search's sole use of memory (retrieve at expansion)."""

    def __init__(self, evaluator, n0, tau):
        self._eval = evaluator
        self._n0 = n0
        self._tau = tau

    @staticmethod
    def _ply(state):
        parts = state.board.fen().split(" ")
        return 2 * (int(parts[5]) - 1) + (1 if parts[1] == "b" else 0)

    def retrieve(self, state, current_time=None, decay_rate=0.0):
        n = self._n0 * math.exp(-self._ply(state) / self._tau)
        if n < 1.0:
            return []
        w, d, l = self._eval.parent_wdl(state)  # mover's perspective; terminal-safe
        nw, nd, nl = round(n * w), round(n * d), round(n * l)
        return [1.0] * nw + [0.0] * nd + [-1.0] * nl


def _init(weights, backend, lc0_path, backend_opts):
    global _EVAL
    _EVAL = Lc0WDLEvaluator(weights, lc0_path=lc0_path, backend=backend,
                            seed=os.getpid(), n_engines=1, cache_root="cache",
                            backend_opts=backend_opts)


def run_game(args):
    gid, rows, with_memory, max_sims, vpi_threshold, ply_stride, n0, tau = args
    white_id, black_id = rows[0]["white_id"], rows[0]["black_id"]
    print(f"  [start] gid={gid} mem={int(with_memory)}", flush=True)

    memory = SyntheticMemory(_EVAL, n0, tau) if with_memory else None

    board = bulletchess.Board()
    records = []
    for idx, r in enumerate(rows):
        # Always apply every move (board state must stay correct); only search
        # on strided plies to sample the curve at lower cost.
        if idx % ply_stride == 0:
            state = ChessGameState(board=board.copy())
            if not state.is_terminal():
                is_white = str(r["player_white"]).strip().lower() in ("true", "1", "t")
                mcts = BayesianMCTS(memory=memory, rollout_policy=_EVAL,
                                    enable_solver=True)
                _, sims = mcts.search(state, max_sims, vpi_threshold, decide=False)

                mt = r["move_time"]
                records.append({
                    "gid": gid,
                    "ply": int(r["move_ply"]),
                    "with_memory": int(with_memory),
                    "sims": sims,
                    "move_time": float(mt) if mt not in ("", None) else None,
                    "mover": white_id if is_white else black_id,
                })

        try:
            board.apply(bulletchess.Move.from_uci(r["move_uci"]))
        except Exception:
            break  # unparseable/illegal move: stop replaying this game

    _EVAL.dump_cache()
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", required=True, help="rt_replay.csv")
    ap.add_argument("--n0", type=float, default=3000.0,
                    help="memory samples at ply 0")
    ap.add_argument("--tau", type=float, default=4.0,
                    help="memory density e-folding scale in plies")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-sims", type=int, default=300)
    ap.add_argument("--vpi-threshold", type=float, default=0.01)
    ap.add_argument("--ply-stride", type=int, default=1,
                    help="search every Nth ply (1 = every ply). Use an ODD "
                         "stride so both colors' plies get sampled.")
    ap.add_argument("--n-shards", type=int, default=1,
                    help="split games into this many shards for a job array")
    ap.add_argument("--shard-id", type=int, default=0,
                    help="which shard [0, n-shards) this job runs")
    ap.add_argument("--limit", type=int, default=0, help="only the first N games")
    ap.add_argument("--lc0-path", default="lc0")
    ap.add_argument("--weights", default="nets/maia-1800.pb.gz")
    ap.add_argument("--backend", default=None)
    ap.add_argument("--backend-opts", type=str, default="",
                    help="lc0 --backend-opts, e.g. max_batch=8 on CUDA")
    ap.add_argument("--out", default="results/rt_vs_ply.json")
    args = ap.parse_args()

    games = defaultdict(list)
    with open(args.replay) as f:
        for row in csv.DictReader(f):
            games[row["gid"]].append(row)
    for rows in games.values():
        rows.sort(key=lambda r: int(r["move_ply"]))

    gids = sorted(games)
    if args.limit:
        gids = gids[:args.limit]
    if args.n_shards > 1:
        gids = gids[args.shard_id::args.n_shards]  # round-robin for load balance

    tasks = [(gid, games[gid], wm, args.max_sims, args.vpi_threshold,
              args.ply_stride, args.n0, args.tau)
             for gid in gids for wm in (True, False)]
    print(f"shard {args.shard_id}/{args.n_shards}: {len(gids)} games x 2 = "
          f"{len(tasks)} replays, stride {args.ply_stride}, "
          f"n0={args.n0:g} tau={args.tau:g}", flush=True)

    out_path = args.out
    if args.n_shards > 1:
        root, ext = os.path.splitext(args.out)
        out_path = f"{root}_shard{args.shard_id}{ext}"
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    all_records = []
    t0 = time.time()
    with mp.Pool(args.workers, initializer=_init,
                 initargs=(args.weights, args.backend, args.lc0_path,
                           args.backend_opts or None)) as pool:
        for i, recs in enumerate(pool.imap_unordered(run_game, tasks)):
            all_records.extend(recs)
            elapsed = time.time() - t0
            print(f"  replay {i+1}/{len(tasks)} done ({len(recs)} plies) | "
                  f"{elapsed:.0f}s elapsed", flush=True)
            if (i + 1) % 5 == 0 or i + 1 == len(tasks):
                json.dump({"records": all_records}, open(out_path, "w"))

    json.dump({"records": all_records}, open(out_path, "w"))
    print(f"Wrote {len(all_records)} records to {out_path}")


if __name__ == "__main__":
    main()
