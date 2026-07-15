# value_histogram.py
"""
C51-style distributional value representation for the Bayesian MCTS backup.

A node's value belief is a categorical histogram over ``n_atoms`` atoms
spanning [-1, 1] (the C51 support), representing the distribution of
Q = P(win) - P(loss) from the perspective of the player who moved INTO the
node (the same perspective as ``DirichletNode.counts`` / ``.mu``).

Everything is carried in CDF form (per-bin-upper-edge values) because every
operation the backup needs is CDF-native:
  * a leaf's exact Dirichlet-Q distribution comes out of quadrature as a CDF,
  * reflecting v -> -v is ``1 - reversed`` on the symmetric grid,
  * the distribution of the max over independent children is the product of
    their CDFs,
  * a solved/terminal outcome is a step.
Only the final CDF -> histogram conversion is a single ``diff``.

Ported from the CTS teacher-target generator
(`compute_node_value_histograms` / `_leaf_value_cdfs` / `make_value_atoms`).
"""
import numpy as np
from scipy.special import betainc, betaincinv


def make_value_atoms(n_atoms: int) -> np.ndarray:
    """``n_atoms`` equally spaced atoms on [-1, 1], symmetric about 0.

    ``n_atoms`` must be odd so -1, 0, +1 are all atoms (mates at the endpoints,
    draw pinned to an exact atom). The symmetry makes v -> -v an exact
    histogram reversal.
    """
    if n_atoms < 3 or n_atoms % 2 == 0:
        raise ValueError("n_atoms must be odd and >= 3 so -1, 0, and +1 are atoms.")
    atoms = np.linspace(-1.0, 1.0, n_atoms)
    atoms[(n_atoms - 1) // 2] = 0.0
    return atoms


def bin_edges(atoms: np.ndarray) -> np.ndarray:
    """Bin edges [K+1]: -1, the interior midpoints between atoms, then +1."""
    return np.concatenate([[-1.0], (atoms[:-1] + atoms[1:]) / 2.0, [1.0]])


def leaf_value_cdfs(alpha: np.ndarray, atoms: np.ndarray, n_quad: int = 64) -> np.ndarray:
    """Exact per-leaf value CDFs for v = p_W - p_L under Dirichlet(alpha).

    v = s*(2r - 1) with s ~ Beta(aW+aL, aD), r ~ Beta(aW, aL) independent, so
    F_v(t) = E_s[ I_{(t/s+1)/2}(aW, aL) ], taken by probability-integral-
    transform quadrature (uniform in CDF-space u, s = Beta^{-1}(u)). Vectorised
    over the L leaves; no sampling.

    Args:
        alpha: [L, 3] Dirichlet params (aW, aD, aL) per leaf, all > 0.
        atoms: [K] symmetric value atoms.
        n_quad: Gauss-Legendre quadrature points.

    Returns:
        [L, K] CDF at each bin's UPPER edge (monotone in [0,1], last column 1).
    """
    alpha = np.asarray(alpha, dtype=np.float64)
    if alpha.ndim == 1:
        alpha = alpha[None, :]
    n_leaf = alpha.shape[0]
    e_int = (atoms[:-1] + atoms[1:]) / 2.0                       # [K-1] interior edges
    gx, gw = np.polynomial.legendre.leggauss(n_quad)
    u = 0.5 * (gx + 1.0)                                         # nodes on [0, 1]
    wq = 0.5 * gw                                                # weights (uniform measure)
    aW, aD, aL = alpha[:, 0], alpha[:, 1], alpha[:, 2]
    s = betaincinv(aW[:, None] + aL[:, None], aD[:, None], u[None, :])   # [L, Q]
    s = np.maximum(s, np.finfo(np.float64).tiny)                 # avoid 0/0 for pure-draw leaves
    ts = e_int[None, :, None] / s[:, None, :]                    # [L, K-1, Q]
    xarg = np.clip((ts + 1.0) / 2.0, 0.0, 1.0)
    Iu = betainc(aW[:, None, None], aL[:, None, None], xarg)     # [L, K-1, Q]
    F = (Iu * wq[None, None, :]).sum(axis=2)                     # [L, K-1] at interior edges
    return np.concatenate([F, np.ones((n_leaf, 1))], axis=1)


def reflect_cdf(cdf: np.ndarray) -> np.ndarray:
    """Reflect a value distribution v -> -v in CDF form (symmetric grid).

    Interior edges reverse and complement (1 - reversed); the last column
    (edge at +1) stays 1.
    """
    return np.concatenate([1.0 - cdf[-2::-1], [1.0]])


def spike_cdf(value: float, atoms: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """CDF of a Dirac at ``value`` (a step from 0 to 1 at that value's bin)."""
    b = int(np.clip(np.digitize(value, edges) - 1, 0, len(atoms) - 1))
    return (np.arange(len(atoms)) >= b).astype(np.float64)


def cdf_to_hist(cdf: np.ndarray) -> np.ndarray:
    """CDF (per-bin-upper-edge) -> histogram (bin masses)."""
    return np.diff(cdf, prepend=0.0)


def hist_mean(cdf: np.ndarray, atoms: np.ndarray) -> float:
    """Mean value E[Q] of the distribution given as a CDF."""
    return float((atoms * cdf_to_hist(cdf)).sum())


def hist_moments(cdf: np.ndarray, atoms: np.ndarray):
    """(mean, variance) of the distribution given as a CDF."""
    pdf = cdf_to_hist(cdf)
    mean = float((atoms * pdf).sum())
    var = float((atoms * atoms * pdf).sum() - mean * mean)
    return mean, max(var, 0.0)


def effective_count(mean: float, var: float) -> float:
    """Method-of-moments effective sample size behind a value belief on [-1,1].

    Treats Q as a scaled Beta: at mean ``m`` the maximum variance is ``1-m^2``
    and ``var = (1-m^2)/(N+1)``, so ``N = (1-m^2)/var - 1``. Small variance
    (settled value) => large N; this is what weights a memory prior against
    how much search already backs a line.
    """
    denom = max(var, 1e-9)
    return max((1.0 - mean * mean) / denom - 1.0, 1e-6)
