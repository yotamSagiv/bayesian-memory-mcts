# lc0_evaluator.py
import glob
import os
import subprocess
import time
import numpy as np
from typing import Optional, Tuple

from game_state import AbstractGameState


class _UciEngine:
    """One lc0 subprocess with a completed UCI/WDL handshake."""

    def __init__(self, cmd):
        # stderr merged into stdout: lc0 startup errors (missing libs, bad
        # weights) surface in the handshake exception instead of vanishing.
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        self.send("uci")
        self.read_until("uciok")
        self.send("setoption name UCI_ShowWDL value true")
        self.send("isready")
        self.read_until("readyok")

    def send(self, cmd: str):
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def read_until(self, token: str, timeout: float = 60.0):
        lines = []
        t0 = time.time()
        while time.time() - t0 < timeout:
            line = self.proc.stdout.readline()
            if not line:
                tail = "\n".join(lines[-10:]) or "<no output>"
                raise RuntimeError(
                    f"lc0 process closed its stdout unexpectedly; last output:\n{tail}")
            lines.append(line.rstrip())
            if token in line:
                return lines
        raise TimeoutError(f"lc0 did not emit '{token}' within {timeout}s")

    def submit(self, fen: str):
        self.send(f"position fen {fen}")
        self.send("go nodes 1")

    def dispose(self):
        try:
            self.proc.kill()
            self.proc.stdin.close()
            self.proc.stdout.close()
        except Exception:
            pass

    def quit(self):
        try:
            self.send("quit")
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


class Lc0WDLEvaluator:
    """
    Leaf evaluator backed by the lc0 value head, used as the MCTS
    ``rollout_policy``.

    Each position is evaluated once by lc0 (``go nodes 1``), yielding a WDL
    distribution (win/draw/loss probabilities from the side-to-move's
    perspective). The search consumes it as *soft evidence*: ``parent_wdl``
    triples are added directly to a node's Dirichlet counts (one unit of
    mass per evaluation), both at expansion and in backups. This is the
    Rao-Blackwellized form of sampling an outcome — identical expected
    counts and identical uncertainty dynamics, with no multinomial noise,
    so the search is deterministic given the evaluator.

    ``parent_wdl`` orients the triple to the player who just moved INTO the
    state (the perspective of the node's counts). ``__call__`` retains the
    generic scalar-rollout interface (a *sampled* outcome) for callers
    without soft-evidence support.

    WDL queries are cached by position (piece placement / turn / castling /
    en passant). Batched lookups (``wdl_many``, used at node expansion) are
    double-buffered across ``n_engines`` engine processes: while one engine
    searches, Python is submitting to / reading from the others. lc0 cannot
    pipeline on a single engine — this build silently drops position/go
    commands sent while a search is running (verified: 3 queued pairs ->
    1 bestmove).
    """

    def __init__(self, weights_path: str, lc0_path: str = "lc0",
                 backend: Optional[str] = None, seed: Optional[int] = None,
                 n_engines: int = 2, cache_root: Optional[str] = None,
                 backend_opts: Optional[str] = None):
        """
        Args:
            cache_root: if set, WDL results persist across runs as
                tab-separated text under ``cache_root/<weights-basename>/``
                (one file per process, append-only; values are deterministic
                per net, so merging files is always safe). Load happens here;
                call ``dump_cache()`` periodically to append new entries.
            backend_opts: lc0 --backend-opts string. On CUDA backends,
                ``max_batch=8`` shrinks per-process GPU buffers (default
                sizing assumes batch 1024) so many engine processes fit on
                one card; we only ever evaluate batch 1.
        """
        self.weights_path = weights_path
        self.lc0_path = lc0_path
        self.backend = backend
        self.backend_opts = backend_opts
        self.rng = np.random.default_rng(seed)

        self._cache: dict = {}
        self._dirty: list = []  # keys added since the last dump
        self._restarts = 0
        self.queries = 0       # every WDL lookup, cache hits included
        self.engine_calls = 0  # actual lc0 evaluations (cache misses)

        self._cache_dir = None
        if cache_root:
            self._cache_dir = os.path.join(
                cache_root, os.path.basename(weights_path))
            os.makedirs(self._cache_dir, exist_ok=True)
            self._load_cache()

        # --threads=1: the second search thread is pure overhead at nodes=1
        self._cmd = [self.lc0_path, f"--weights={self.weights_path}", "--threads=1"]
        if self.backend:
            self._cmd.append(f"--backend={self.backend}")
        if self.backend_opts:
            self._cmd.append(f"--backend-opts={self.backend_opts}")

        self._engines = [_UciEngine(self._cmd) for _ in range(max(1, n_engines))]

    # --- Persistent cache ---

    def _load_cache(self):
        for path in glob.glob(os.path.join(self._cache_dir, "*.tsv")):
            with open(path) as f:
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) != 4:  # tolerate a torn final line
                        continue
                    try:
                        self._cache[parts[0]] = (
                            float(parts[1]), float(parts[2]), float(parts[3]))
                    except ValueError:
                        continue

    def dump_cache(self):
        """Append entries added since the last dump to this process's file."""
        if self._cache_dir is None or not self._dirty:
            return
        path = os.path.join(self._cache_dir, f"wdl_{os.getpid()}.tsv")
        with open(path, "a") as f:
            for key in self._dirty:
                w, d, l = self._cache[key]
                f.write(f"{key}\t{w}\t{d}\t{l}\n")
        self._dirty = []

    def _cache_put(self, key: str, probs: Tuple[float, float, float]):
        self._cache[key] = probs
        self._dirty.append(key)
        self.engine_calls += 1

    def _respawn(self, idx: int):
        self._restarts += 1
        self._engines[idx].dispose()
        self._engines[idx] = _UciEngine(self._cmd)

    def close(self):
        for eng in self._engines:
            eng.quit()
        self._engines = []

    # --- Evaluation ---

    @staticmethod
    def _key(fen: str) -> str:
        return " ".join(fen.split(" ")[:4])

    @staticmethod
    def _parse_wdl(lines, fen) -> Tuple[float, float, float]:
        probs = None
        for line in lines:
            if line.startswith("info") and " wdl " in line:
                toks = line.split()
                i = toks.index("wdl")
                w, d, l = int(toks[i + 1]), int(toks[i + 2]), int(toks[i + 3])
                total = max(w + d + l, 1)
                probs = (w / total, d / total, l / total)

        if probs is None:
            raise RuntimeError(f"No WDL info line from lc0 for FEN: {fen}")

        return probs

    def _wdl_impl(self, fen: str) -> Tuple[float, float, float]:
        """Uncounted single lookup on engine 0, with restart-and-retry:
        long-lived lc0 processes occasionally wedge or die mid-search
        (known behaviour of this build; the CTS provider restarts its
        engines for the same reason)."""
        key = self._key(fen)
        if key in self._cache:
            return self._cache[key]

        last_err = None
        for _attempt in range(3):
            try:
                self._engines[0].submit(fen)
                lines = self._engines[0].read_until("bestmove")
                break
            except (RuntimeError, TimeoutError, BrokenPipeError, OSError) as e:
                last_err = e
                self._respawn(0)
        else:
            raise RuntimeError(f"lc0 failed 3 times on FEN {fen}") from last_err

        probs = self._parse_wdl(lines, fen)
        self._cache_put(key, probs)
        return probs

    def wdl(self, fen: str) -> Tuple[float, float, float]:
        """(P(win), P(draw), P(loss)) for the side to move in ``fen``."""
        self.queries += 1
        return self._wdl_impl(fen)

    def wdl_many(self, fens) -> list:
        """WDL for a batch of FENs (one expansion's children), round-robined
        across the engine pool so engines compute concurrently."""
        self.queries += len(fens)
        keys = [self._key(f) for f in fens]

        missing = []
        seen = set()
        for k, f in zip(keys, fens):
            if k not in self._cache and k not in seen:
                missing.append((k, f))
                seen.add(k)

        try:
            for chunk_start in range(0, len(missing), len(self._engines)):
                chunk = missing[chunk_start:chunk_start + len(self._engines)]
                for eng, (_, fen) in zip(self._engines, chunk):
                    eng.submit(fen)
                for eng, (key, fen) in zip(self._engines, chunk):
                    lines = eng.read_until("bestmove")
                    self._cache_put(key, self._parse_wdl(lines, fen))
        except (RuntimeError, TimeoutError, BrokenPipeError, OSError):
            # A wedged engine desynchronizes the whole pool: respawn all,
            # finish the batch one-by-one (which has its own retry loop).
            for i in range(len(self._engines)):
                self._respawn(i)
            for key, fen in missing:
                if key not in self._cache:
                    self._wdl_impl(fen)

        return [self._cache[k] for k in keys]

    def parent_wdl_many(self, states) -> list:
        """Batched ``parent_wdl`` for non-terminal states (used at expansion)."""
        results = self.wdl_many([s.board.fen() for s in states])
        return [(l, d, w) for (w, d, l) in results]

    def parent_wdl(self, state: AbstractGameState) -> Tuple[float, float, float]:
        """(P(win), P(draw), P(loss)) from the perspective of the player who
        just moved into ``state`` — the orientation of the node's counts.
        Used by MCTS expansion to give each child one soft observation."""
        if state.is_terminal():
            r = state.get_reward()
            if r > 0:
                return (1.0, 0.0, 0.0)
            if r < 0:
                return (0.0, 0.0, 1.0)
            return (0.0, 1.0, 0.0)

        w, d, l = self.wdl(state.board.fen())
        return (l, d, w)

    def __call__(self, state: AbstractGameState) -> float:
        # Terminal positions carry an exact reward; mirror default_random_rollout.
        if state.is_terminal():
            return state.get_reward()

        w, d, l = self.wdl(state.board.fen())
        outcome = self.rng.choice([1.0, 0.0, -1.0], p=[w, d, l])

        # WDL is side-to-move; the rollout convention is parent-perspective.
        return -outcome

    def cache_stats(self) -> dict:
        return {"cached_positions": len(self._cache),
                "engine_restarts": self._restarts,
                "queries": self.queries,
                "engine_calls": self.engine_calls}
