# lc0_evaluator.py
import subprocess
import time
import numpy as np
from typing import Optional, Tuple

from game_state import AbstractGameState


class Lc0WDLEvaluator:
    """
    Leaf evaluator backed by the lc0 value head, usable as an MCTS
    ``rollout_policy`` (callable: state -> reward).

    Instead of a random rollout, the leaf position is evaluated once by
    lc0 (``go nodes 1``), which yields a WDL distribution (win/draw/loss
    probabilities from the side-to-move's perspective). A discrete outcome
    is then *sampled* from that distribution, preserving the Bayesian
    semantics of the search: one simulation = one multinomial observation,
    so the Dirichlet updates, VPI, and the stopping rule are untouched.

    The returned reward follows the rollout_policy convention: it is from
    the perspective of the player who just moved INTO ``state`` (i.e., the
    parent), so the side-to-move WDL sample is negated.

    WDL queries are cached by position (piece placement / turn / castling /
    en passant), so repeated visits to the same leaf cost only a sample.
    """

    def __init__(self, weights_path: str, lc0_path: str = "lc0",
                 backend: Optional[str] = None, seed: Optional[int] = None):
        self.weights_path = weights_path
        self.lc0_path = lc0_path
        self.backend = backend
        self.rng = np.random.default_rng(seed)

        self._cache: dict = {}
        self._proc: Optional[subprocess.Popen] = None
        self._restarts = 0
        self.queries = 0  # every WDL lookup, cache hits included
        self._start_engine()

    # --- Engine management ---

    def _start_engine(self):
        cmd = [self.lc0_path, f"--weights={self.weights_path}"]
        if self.backend:
            cmd.append(f"--backend={self.backend}")

        # stderr merged into stdout: lc0 startup errors (missing libs, bad
        # weights) surface in the exception below instead of vanishing.
        self._proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        self._send("uci")
        self._read_until("uciok")
        self._send("setoption name UCI_ShowWDL value true")
        self._send("isready")
        self._read_until("readyok")

    def _send(self, cmd: str):
        self._proc.stdin.write(cmd + "\n")
        self._proc.stdin.flush()

    def _read_until(self, token: str, timeout: float = 60.0):
        lines = []
        t0 = time.time()
        while time.time() - t0 < timeout:
            line = self._proc.stdout.readline()
            if not line:
                tail = "\n".join(lines[-10:]) or "<no output>"
                raise RuntimeError(
                    f"lc0 process closed its stdout unexpectedly; last output:\n{tail}")
            lines.append(line.rstrip())
            if token in line:
                return lines
        raise TimeoutError(f"lc0 did not emit '{token}' within {timeout}s")

    def close(self):
        if self._proc is not None:
            try:
                self._send("quit")
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
            self._proc = None

    # --- Evaluation ---

    def _query(self, fen: str):
        self._send(f"position fen {fen}")
        self._send("go nodes 1")
        return self._read_until("bestmove")

    def wdl(self, fen: str) -> Tuple[float, float, float]:
        """(P(win), P(draw), P(loss)) for the side to move in ``fen``.

        Retries with a fresh engine on failure: long-lived lc0 processes
        occasionally wedge or die mid-search (known behaviour of this
        build; the CTS provider restarts its engines for the same reason).
        """
        self.queries += 1
        key = " ".join(fen.split(" ")[:4])
        if key in self._cache:
            return self._cache[key]

        last_err = None
        for _attempt in range(3):
            try:
                lines = self._query(fen)
                break
            except (RuntimeError, TimeoutError, BrokenPipeError, OSError) as e:
                last_err = e
                self._restarts += 1
                try:
                    self._proc.kill()
                    self._proc.stdin.close()
                    self._proc.stdout.close()
                except Exception:
                    pass
                self._start_engine()
        else:
            raise RuntimeError(f"lc0 failed 3 times on FEN {fen}") from last_err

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

        self._cache[key] = probs
        return probs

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
        return {"cached_positions": len(self._cache), "engine_restarts": self._restarts}
