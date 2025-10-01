# Setup

## 0) Data & scoring utils

import pandas as pd
import numpy as np
from typing import List
from dag import DAG  # your class
from pgmpy.estimators import BIC
import logging

# Suppress pgmpy info logs
logging.getLogger("pgmpy").setLevel(logging.WARNING)

# ---------------------------------------------------------
# Encode categorical dataframe into ints


def encode_df(df: pd.DataFrame) -> np.ndarray:
    """
    Turn categorical yes/no style data into integer codes (0..r-1).
    Example: "yes"->1, "no"->0
    """
    return df.apply(lambda c: c.astype("category").cat.codes).to_numpy(dtype=int)

# ---------------------------------------------------------
# Cardinalities per column


def cardinalities(X: np.ndarray) -> List[int]:
    """
    Return number of distinct values per variable.
    Assumes X is int-coded starting from 0.
    """
    return [int(X[:, j].max()) + 1 for j in range(X.shape[1])]

# ---------------------------------------------------------
# BIC score of a DAG given data


def bic_score(G: DAG, X: np.ndarray) -> float:
    """
    Compute BIC of graph G on dataset X.
    Uses pgmpy BicScore.
    """
    # Reconstruct DataFrame with variable names
    df = pd.DataFrame(X, columns=G.vars)
    # DAG.to_pgmpy() must return pgmpy BayesianModel
    return BIC(df).score(G.to_pgmpy())

# ---------------------------------------------------------
# Delta BIC between two graphs


def delta_bic(G0: DAG, G1: DAG, X: np.ndarray) -> float:
    """
    ΔBIC = BIC(G1) - BIC(G0)
    """
    return bic_score(G1, X) - bic_score(G0, X)
## 1) BN parameter learning & simulation (for generative score)

# === 1) BN parameter learning & simulation ===
import numpy as np
from typing import Dict, Tuple, List, Iterable

# ---- helpers: cards, topo order, parent index mapping ----


def _cards_from_X(X: np.ndarray) -> List[int]:
    return [int(X[:, j].max()) + 1 for j in range(X.shape[1])]


def _topo_order(adj: np.ndarray) -> List[int]:
    d = adj.shape[0]
    indeg = adj.sum(axis=0).astype(int).copy()
    q = [i for i in range(d) if indeg[i] == 0]
    out = []
    while q:
        u = q.pop()
        out.append(u)
        for v in range(d):
            if adj[u, v]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
    if len(out) != d:
        raise ValueError("Graph has a cycle.")
    return out


def _parents_of(adj: np.ndarray, j: int) -> List[int]:
    return [int(i) for i in np.where(adj[:, j] == 1)[0]]


def _parent_strides(cards: List[int], parents: List[int]) -> np.ndarray:
    if not parents:
        return np.array([1], dtype=np.int64)
    bases = np.array([cards[p] for p in parents], dtype=np.int64)
    strides = np.concatenate(([1], np.cumprod(bases[:-1], dtype=np.int64)))
    return strides  # len = |parents|


def _pa_index(X_pa: np.ndarray, strides: np.ndarray) -> np.ndarray:
    # X_pa: (n, |pa|) integer values; strides: (|pa|,)
    return (X_pa * strides).sum(axis=1).astype(np.int64)


# -------------------------------------------------------------------------
# fit_cpts: MLE with Dirichlet(alpha) smoothing for *discrete* BN
# Returns compact per-node dict with: parents (idx), strides, theta (q x r)
def fit_cpts(G, X: np.ndarray, alpha_dirichlet: float = 1.0) -> Dict[int, Dict]:
    """
    G: your DAG object (needs .adj, .d)
    X: (n, d) int-coded data in the *same variable order* as G.vars
    alpha_dirichlet: symmetric Dirichlet prior added to counts
    """
    n, d = X.shape
    cards = _cards_from_X(X)
    cpts: Dict[int, Dict] = {}

    for j in range(d):
        pa = _parents_of(G.adj, j)
        rj = cards[j]
        if len(pa) == 0:
            counts = np.bincount(X[:, j], minlength=rj).astype(
                np.int64)[None, :]  # shape (1, rj)
            theta = (counts + alpha_dirichlet)
            theta = theta / theta.sum(axis=1, keepdims=True)
            cpts[j] = {"parents": [], "strides": np.array(
                [1], dtype=np.int64), "theta": theta}
        else:
            strides = _parent_strides(cards, pa)
            qj = int(np.prod([cards[p] for p in pa], dtype=np.int64))
            # parent index per row
            pa_idx = _pa_index(X[:, pa], strides)
            # counts[qj, rj]
            counts = np.zeros((qj, rj), dtype=np.int64)
            np.add.at(counts, (pa_idx, X[:, j]), 1)
            theta = (counts + alpha_dirichlet)
            theta = theta / theta.sum(axis=1, keepdims=True)
            cpts[j] = {"parents": pa, "strides": strides, "theta": theta}

    return cpts


# -------------------------------------------------------------------------
# sample_bn: ancestral sampling using fitted CPTs
def sample_bn(G, cpts: Dict[int, Dict], n: int, rng) -> np.ndarray:
    """
    Returns (n, d) simulated integer data.
    """
    d = G.adj.shape[0]
    Xs = np.zeros((n, d), dtype=np.int64)
    order = _topo_order(G.adj)

    for j in order:
        pa = cpts[j]["parents"]
        theta = cpts[j]["theta"]  # (q x r)
        if not pa:
            # same distribution for all rows
            probs = theta[0]
            Xs[:, j] = rng.choice(len(probs), size=n, p=probs)
        else:
            strides = cpts[j]["strides"]
            pa_idx = _pa_index(Xs[:, pa], strides)  # (n,)
            # draw per-row using the matching row in theta
            rj = theta.shape[1]
            # vectorized categorical sampling via inverse CDF
            u = rng.random(n)
            cum = np.cumsum(theta[pa_idx], axis=1)  # (n, rj)
            # first index where CDF passes u
            Xs[:, j] = (u[:, None] > cum).sum(axis=1)
    return Xs


# -------------------------------------------------------------------------
# heldout_loglik: sum log P(X_te | CPTs, G)
def heldout_loglik(G, cpts: Dict[int, Dict], X_te: np.ndarray) -> float:
    """
    Computes total log-likelihood on held-out data.
    Uses smoothed CPTs, so no log(0).
    """
    n, d = X_te.shape
    ll = 0.0
    for j in range(d):
        pa = cpts[j]["parents"]
        theta = cpts[j]["theta"]
        if not pa:
            probs = theta[0][X_te[:, j]]  # pick P(x_j) per row
        else:
            strides = cpts[j]["strides"]
            pa_idx = _pa_index(X_te[:, pa], strides)
            probs = theta[pa_idx, X_te[:, j]]
        ll += np.log(probs).sum()
    return float(ll)


# -------------------------------------------------------------------------
# (optional) MMD with Hamming kernel: k(x,y)=1 - Hamming(x,y)/d = (1/d) * sum 1[x_j==y_j]
# Unbiased estimator using pair averages; you can subsample for speed.
def mmd_hamming(X: np.ndarray, Y: np.ndarray, max_pairs: int = 20000, rng=None) -> float:
    """
    Returns MMD^2(X,Y) under the Hamming kernel. O(max_pairs) sampling by default.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    d = X.shape[1]

    def _pair_score(A, B, npairs) -> float:
        ia = rng.integers(0, len(A), size=npairs)
        ib = rng.integers(0, len(B), size=npairs)
        eq = (A[ia] == B[ib]).mean(axis=1)  # fraction of equal coords
        return float(eq.mean())  # E[k(A,B)]

    # choose number of pairs per term
    n_pairs = min(max_pairs, max(len(X), len(Y)) * 4)

    exx = _pair_score(X, X, n_pairs)
    eyy = _pair_score(Y, Y, n_pairs)
    exy = _pair_score(X, Y, n_pairs)
    mmd2 = exx + eyy - 2.0 * exy
    return float(mmd2)


# -------------------------------------------------------------------------
# (optional) JS divergence over 1- and 2-way marginals (average of terms)
def js_div_marginals(X: np.ndarray, Y: np.ndarray, orders: Iterable[int] = (1, 2)) -> float:
    """
    Computes average Jensen–Shannon divergence across selected marginals.
    For order=1: per-variable marginals; for order=2: all pairs (can be many).
    Caps to reasonable sizes automatically for large d.
    """
    from math import log2
    d = X.shape[1]

    def _marginal_counts(Z: np.ndarray, cols: List[int]) -> np.ndarray:
        # map rows in Z[:, cols] to a flat index in 0..Q-1
        cards = [int(Z[:, c].max()) + 1 for c in cols]
        strides = np.concatenate(([1], np.cumprod(cards[:-1], dtype=np.int64)))
        idx = (Z[:, cols] * strides).sum(axis=1)
        Q = int(np.prod(cards))
        counts = np.bincount(idx, minlength=Q).astype(np.float64)
        probs = counts / counts.sum()
        return probs.reshape(tuple(cards))

    def _js(P: np.ndarray, Q: np.ndarray) -> float:
        P = P.ravel()
        Q = Q.ravel()
        M = 0.5 * (P + Q)
        # KL with safeguards (0 log 0/q = 0)

        def _kl(A, B):
            mask = (A > 0)
            return float((A[mask] * (np.log2(A[mask]) - np.log2(B[mask]))).sum())
        return 0.5 * _kl(P, M) + 0.5 * _kl(Q, M)

    js_vals: List[float] = []

    if 1 in orders:
        for j in range(d):
            P = _marginal_counts(X, [j])
            Q = _marginal_counts(Y, [j])
            js_vals.append(_js(P, Q))

    if 2 in orders:
        # limit number of pairs for large d
        max_pairs = 100  # keep cheap; adjust if needed
        pairs = []
        for i in range(d):
            for j in range(i + 1, d):
                pairs.append((i, j))
        if len(pairs) > max_pairs:
            rng = np.random.default_rng(0)
            pairs = list(rng.choice(pairs, size=max_pairs, replace=False))
        for (i, j) in pairs:
            P = _marginal_counts(X, [i, j])
            Q = _marginal_counts(Y, [i, j])
            js_vals.append(_js(P, Q))

    return float(np.mean(js_vals)) if js_vals else 0.0
## 2) Generative score (wrap chosen metrics)

# === 2) Generative score (wrapper + cache) ===
from typing import Optional, Callable, Dict, Any


class GraphCache:
    """Cache gen scores by adjacency bytes."""

    def __init__(self): self.store: Dict[bytes, Any] = {}
    def key(self, G) -> bytes: return G.adj.tobytes()
    def get(self, G): return self.store.get(self.key(G))
    def put(self, G, val): self.store[self.key(G)] = val


def gen_score(
    G,
    X_tr: np.ndarray,
    X_te: np.ndarray,
    Ns: int,
    rng: np.random.Generator,
    cache: Optional[GraphCache] = None,
    metric: str = "heldout_ll",   # 'heldout_ll' | 'mmd' | 'js' | 'combo'
    alpha_dirichlet: float = 1.0,
) -> float:
    """
    Learn CPTs on X_tr, simulate Ns samples, compare to X_te.
    Returns a scalar where **higher is better**.
    """
    # cache?
    if cache is not None:
        hit = cache.get(G)
        if hit is not None:
            return hit

    # fit + simulate
    cpts = fit_cpts(G, X_tr, alpha_dirichlet=alpha_dirichlet)
    Y = sample_bn(G, cpts, n=Ns, rng=rng)

    if metric == "heldout_ll":
        val = heldout_loglik(G, cpts, X_te)          # higher is better
    elif metric == "mmd":
        # smaller is better → negate
        val = -mmd_hamming(X_te[:min(len(X_te), Ns)], Y[:min(len(Y), Ns)])
    elif metric == "js":
        val = -js_div_marginals(X_te[:min(len(X_te), Ns)],
                                Y[:min(len(Y), Ns)], orders=(1, 2))
    elif metric == "combo":
        ll = heldout_loglik(G, cpts, X_te)
        mmd2 = mmd_hamming(X_te[:min(len(X_te), Ns)], Y[:min(len(Y), Ns)])
        js = js_div_marginals(
            X_te[:min(len(X_te), Ns)], Y[:min(len(Y), Ns)], orders=(1, 2))
        # simple combo: scale by Ns; tune weights later
        val = ll - 1000.0*mmd2 - 1000.0*js
    else:
        raise ValueError("unknown metric")

    if cache is not None:
        cache.put(G, val)
    return float(val)
## 3) Action representation & feasibility

# === 3) Actions: space, feasibility, apply ===
from copy import deepcopy
import numpy as np

# -------- Action space (index-based) --------


def action_space(d: int):
    """
    All raw actions ignoring feasibility.
    Returns tuples: ('add'|'del'|'rev', i, j) with i != j, 0-based indices.
    """
    acts = []
    for i in range(d):
        for j in range(d):
            if i == j:
                continue
            acts.append(('add', i, j))
            acts.append(('del', i, j))
            acts.append(('rev', i, j))
    return acts

# Optional convenience: name-based full space


def action_space_names(G):
    return [(op, G.vars[i], G.vars[j]) for (op, i, j) in action_space(G.d)]


# -------- Feasibility helpers --------
def _has_cycle_adj(adj: np.ndarray) -> bool:
    d = adj.shape[0]
    indeg = adj.sum(axis=0).astype(int).copy()
    q = [i for i in range(d) if indeg[i] == 0]
    seen = 0
    while q:
        u = q.pop()
        seen += 1
        for v in range(d):
            if adj[u, v]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
    return seen != d  # cycle if not all visited


def _idx_name(G, x):
    return x if isinstance(x, str) else G.vars[int(x)]


def _name_idx(G, x):
    return x if isinstance(x, int) else G.vars.index(x)


# -------- Feasible edits (name-based) --------
def feasible_edits(G):
    """
    Returns feasible actions as ('add'|'del'|'rev', u_name, v_name)
    Respects: acyclicity + max in-degree k. Assumes G.adj is 0/1, no self loops.
    """
    acts = []
    d = G.d
    A = G.adj
    for u in range(d):
        for v in range(d):
            if u == v:
                continue
            if A[u, v] == 1:
                # delete is always feasible
                acts.append(('del', G.vars[u], G.vars[v]))
                # reverse u->v to v->u if not present and still a DAG and indegree<=k
                if A[v, u] == 0:
                    B = A.copy()
                    B[u, v] = 0
                    B[v, u] = 1
                    if (B[:, u].sum() <= G.k) and (B[:, v].sum() <= G.k) and not _has_cycle_adj(B):
                        acts.append(('rev', G.vars[u], G.vars[v]))
            else:
                # add u->v if indegree ok and no cycle
                if A[:, v].sum() < G.k:
                    B = A.copy()
                    B[u, v] = 1
                    if not _has_cycle_adj(B):
                        acts.append(('add', G.vars[u], G.vars[v]))
    return acts


# -------- Apply edit (pure) --------
def apply_edit(G, action):
    """
    action: ('add'|'del'|'rev', u, v) where u,v can be names or indices.
    Returns a NEW DAG if feasible; raises ValueError otherwise.
    """
    op, u_raw, v_raw = action
    u = _name_idx(G, u_raw)
    v = _name_idx(G, v_raw)
    if u == v:
        raise ValueError("self-loop")

    A = G.adj.copy()

    if op == 'add':
        if A[u, v] == 1:
            raise ValueError("edge already exists")
        if A[:, v].sum() >= G.k:
            raise ValueError("max indegree exceeded")
        A[u, v] = 1
        if _has_cycle_adj(A):
            raise ValueError("edit creates cycle")

    elif op == 'del':
        if A[u, v] == 0:
            raise ValueError("edge not present")
        A[u, v] = 0  # deleting can’t create a cycle

    elif op == 'rev':
        if A[u, v] == 0 or A[v, u] == 1:
            raise ValueError(
                "cannot reverse (missing edge or opposite exists)")
        # simulate reverse
        A[u, v] = 0
        if A[:, u].sum() > G.k or A[:, v].sum() > G.k:
            raise ValueError(
                "indegree violated after delete (shouldn't happen)")
        A[v, u] = 1
        if A[:, u].sum() > G.k or A[:, v].sum() > G.k:
            raise ValueError("max indegree exceeded by reverse")
        if _has_cycle_adj(A):
            raise ValueError("reverse creates cycle")
    else:
        raise ValueError("unknown op")

    # Construct new DAG
    G2 = deepcopy(G)
    G2.adj = A
    return G2
## 4) Tiling helpers

# === 4) Tiling helpers ===

def tau(t: int, L: int) -> int:
    """
    Return step index within the tile.
    Example: if L=5 and t=7, tau=2.
    """
    return t % L


def is_generative(tau_idx: int, I_g: set[int]) -> bool:
    """
    Return True if tau index is in the generative set I_g.
    Example: I_g={2,4}; tau=2 -> True; tau=3 -> False.
    """
    return tau_idx in I_g
## 5) Reward functions

def hybrid_reward(
    G0, G1,
    tau_idx: int,
    X_tr, X_te,
    alpha: float, beta: float, Ns: int,
    I_g: set[int],
    rng=None,
    cache=None,
    metric: str = "heldout_ll",
) -> float:
    """
    If non-generative step:          reward = ΔBIC(G0->G1)
    If generative step (tau∈I_g):    reward = alpha*ΔBIC + beta*gen_score(G1)
    """
    d_bic = delta_bic(G0, G1, X_tr)
    if not is_generative(tau_idx, I_g):
        return float(d_bic)
    # generative step
    if rng is None:
        import numpy as _np
        rng = _np.random.default_rng(0)
    gval = gen_score(G1, X_tr, X_te, Ns=Ns, rng=rng,
                     cache=cache, metric=metric)
    return float(alpha * d_bic + beta * gval)


# ---- Alternative: score-and-difference style ----
def hybrid_score(
    G,
    X_tr, X_te,
    alpha: float, beta: float, Ns: int,
    use_gen: bool,
    rng=None,
    cache=None,
    metric: str = "heldout_ll",
) -> float:
    """
    Returns a single scalar 'score' for a graph.
    If use_gen=False: score = alpha * BIC(G)
    If use_gen=True :  score = alpha * BIC(G) + beta * gen_score(G)
    Reward can then be: score(G1) - score(G0)
    """
    # alpha * BIC(G)
    # (reuse delta_bic by differencing vs empty if you want, but simpler to call bic_score)
    from math import isnan
    b = bic_score(G, X_tr)
    s = alpha * b
    if use_gen:
        if rng is None:
            import numpy as _np
            rng = _np.random.default_rng(0)
        s += beta * gen_score(G, X_tr, X_te, Ns=Ns,
                              rng=rng, cache=cache, metric=metric)
    # guard: ensure it's a float
    return float(s)
## 6) Environment core

# --- BIC cache (reuse scorer + model builds) ---
class BicCache:
    def __init__(self, df):
        from pgmpy.estimators import BIC as _BIC
        self.scorer = _BIC(df)
        self._score = {}     # key: adj-bytes -> float

    def score(self, G):
        k = G.adj.tobytes()
        s = self._score.get(k)
        if s is None:
            s = float(self.scorer.score(G.to_pgmpy()))
            self._score[k] = s
        return s
# --- Generative cache  ---
class GenCache:
    def __init__(self):
        self.store = {}  # (adj_bytes, Ns, metric, alpha_dir) -> (cpts, Y, ll)

    def get(self, key):
        return self.store.get(key)

    def put(self, key, val):
        self.store[key] = val
# === RLiG Environment ===
import numpy as np
from copy import deepcopy
from typing import Optional, Tuple, Dict, Any
from dag import DAG
from pgmpy.estimators import HillClimbSearch
from pgmpy.estimators import BIC as _PGM_BIC


class RLiGEnv:
    """
    Reinforcement Learning environment for Bayesian Network structure learning (RLiG).

    The agent interacts with this environment by applying edit actions 
    (add, delete, reverse edges) to a DAG over variables. Rewards are computed
    using a hybrid of structural score (ΔBIC) and generative score 
    (simulation fidelity on held-out data). Generative evaluations are triggered 
    only at specific tile indices.

    Parameters
    ----------
    vars_ : list[str]
        List of variable names (nodes) in the Bayesian network.
    k : int
        Maximum in-degree constraint for each node.
    L : int
        Tile length; step counter resets modulo L.
    T : int
        Total edit budget (max steps per episode).
    I_g : set[int]
        Subset of {0,...,L-1} where generative evaluation is performed.
    alpha : float
        Weight for structural score (ΔBIC).
    beta : float
        Weight for generative score.
    Ns : int
        Number of samples drawn when computing generative score.
    X_tr : np.ndarray
        Training data (n × d, integer-coded).
    X_te : np.ndarray
        Held-out test data (n × d, integer-coded).
    rng_seed : int, default=0
        Seed for reproducible randomness.
    L_stall : int, optional
        Max number of consecutive non-improving steps before termination.
        Defaults to L if not provided.
    compute_bic_in_state : bool, default=False
        If True, state() also includes current BIC score.

    Notes
    -----
    - `reset()` initializes the graph (empty, random, or HillClimb warm start).
    - `step(action)` applies an edit and returns (state, reward, done, info).
    - `state()` returns a compact dict with adj matrix, tau index, is_gen flag, etc.
    - `features()` encodes adjacency + small context into a flat array for tabular/NN agents.
    - Tracks best graph found under current scoring scheme during an episode.
    """

    def __init__(
        self,
        vars_,
        k: int,
        L: int,
        T: int,
        I_g: set[int],
        alpha: float,
        beta: float,
        Ns: int,
        X_tr: np.ndarray,
        X_te: np.ndarray,
        rng_seed: int = 0,
        L_stall: Optional[int] = None,
        compute_bic_in_state: bool = False,
        gen_metric: str = "heldout_ll",
        alpha_dirichlet: float = 1.0,
        bic_per_sample: bool = True,
    ):
        self.vars = list(vars_)
        self.k, self.L, self.T = int(k), int(L), int(T)
        self.I_g = set(int(x) for x in I_g)
        self.alpha, self.beta, self.Ns = float(alpha), float(beta), int(Ns)
        self.X_tr, self.X_te = X_tr, X_te
        self.n_tr = int(X_tr.shape[0])                 # for per-sample scaling
        self.rng = np.random.default_rng(rng_seed)
        self.cache = GraphCache()                      # (you already had this)
        self._gen_cache = GenCache()                   # NEW
        self.L_stall = int(L if L_stall is None else L_stall)
        self.compute_bic_in_state = compute_bic_in_state

        self.gen_metric = str(gen_metric)
        self.alpha_dirichlet = float(alpha_dirichlet)
        self.bic_per_sample = bool(bic_per_sample)

        # One-time DF + BIC cache + HC warm start cache
        self._df_once = pd.DataFrame(self.X_tr, columns=self.vars)
        self._bic_cache = BicCache(self._df_once)      # NEW
        self._hc_warm: Optional[DAG] = None            # NEW

        # episode vars
        self.t = 0
        self.stall = 0
        self.G = DAG(self.vars, k=self.k)
        self.bestG = None
        self.best_score = -np.inf

    # ------------- internals -------------
    def _graph_hash(self, G: DAG) -> int:
        return hash(G.adj.tobytes())

        # --- cached HC warm start ---
    def _compute_hc_once(self) -> DAG:
        if self._hc_warm is not None:
            return self._hc_warm
        scorer = self._bic_cache.scorer
        hc = HillClimbSearch(self._df_once)
        model = hc.estimate(scoring_method=scorer,  # type: ignore
                            max_indegree=self.k)  # type: ignore
        G_hc = DAG(self.vars, k=self.k)
        name_to_idx = {n: i for i, n in enumerate(self.vars)}
        for u, v in model.edges():
            G_hc.adj[name_to_idx[u], name_to_idx[v]] = 1
        self._hc_warm = G_hc
        return self._hc_warm

        # --- cached generative evaluation ---
    def _gen_eval(self, G, Ns, metric=None, alpha_dirichlet: float | None = None) -> float:
        metric = self.gen_metric if metric is None else metric
        alpha_dirichlet = self.alpha_dirichlet if alpha_dirichlet is None else alpha_dirichlet

        key = (G.adj.tobytes(), Ns, metric, float(alpha_dirichlet))
        hit = self._gen_cache.get(key)
        if hit is None:
            cpts = fit_cpts(G, self.X_tr, alpha_dirichlet=alpha_dirichlet)
            Y = sample_bn(G, cpts, n=Ns, rng=self.rng)
            ll = heldout_loglik(G, cpts, self.X_te)
            hit = (cpts, Y, ll)
            self._gen_cache.put(key, hit)
        cpts, Y, ll = hit

        if metric == "heldout_ll":
            return ll
        if metric == "mmd":
            return -mmd_hamming(self.X_te[:min(len(self.X_te), Ns)], Y[:min(len(Y), Ns)], rng=self.rng)
        if metric == "js":
            return -js_div_marginals(self.X_te[:min(len(self.X_te), Ns)], Y[:min(len(Y), Ns)], orders=(1, 2))
        if metric == "combo":
            mmd2 = mmd_hamming(
                self.X_te[:min(len(self.X_te), Ns)], Y[:min(len(Y), Ns)], rng=self.rng)
            jsd = js_div_marginals(
                self.X_te[:min(len(self.X_te), Ns)], Y[:min(len(Y), Ns)], orders=(1, 2))
            return ll - 1000.0*mmd2 - 1000.0*jsd
        raise ValueError("unknown metric")

    def _bic(self, G: DAG) -> float:
        return self._bic_cache.score(G)

    def _hybrid_score_current_mode(self, G: DAG) -> float:
        """Score for 'bestG' tracking with the same mode as current tau."""
        tau_idx = tau(self.t, self.L)
        use_gen = is_generative(tau_idx, self.I_g)
        if not use_gen:
            # score = alpha * BIC only (cheap)
            return float(self.alpha * self._bic(G))
        # generative
        gval = gen_score(G, self.X_tr, self.X_te, Ns=self.Ns,
                         rng=self.rng, cache=self.cache, metric="heldout_ll")
        return float(self.alpha * self._bic(G) + self.beta * gval)

        # --- unified score used for reward (per-sample BIC scaling) ---
    def _hybrid_score_mode(self, G: DAG, use_gen: bool) -> float:
        b = self._bic(G)
        if self.bic_per_sample:
            b = b / max(1, self.n_tr)
        s = self.alpha * b
        if use_gen:
            s += self.beta * self._gen_eval(G, self.Ns)  # uses self.gen_metric
        return float(s)

    # ---- convenience setters ----

    def set_gen_metric(self, metric: str):
        self.gen_metric = metric

    def set_alpha_dirichlet(self, alpha: float):
        self.alpha_dirichlet = float(alpha)
        self._gen_cache.store.clear()  # CPTs change → invalidate cache

    def set_beta(self, beta: float):
        self.beta = float(beta)

    def set_bic_per_sample(self, flag: bool):
        self.bic_per_sample = bool(flag)

    # ------------- API -------------

    def reset(self, start: str = "random", G0: Optional[DAG] = None) -> Dict[str, Any]:
        """
        start: 'empty' | 'random' | 'hc'
        - empty : no edges
        - random: add random feasible edges until no more or small budget
        - hc    : pgmpy HillClimb warm start with BIC
        """
        # --- reset() using cached HC when requested ---

        self.t = 0
        self.stall = 0

        if G0 is not None:
            self.G = deepcopy(G0)
        elif start == "empty":
            self.G = DAG(self.vars, k=self.k)
        elif start == "random":
            self.G = DAG(self.vars, k=self.k)
            for _ in range(self.k * len(self.vars)):
                adds = [a for a in feasible_edits(self.G) if a[0] == 'add']
                if not adds:
                    break
                self.G = apply_edit(self.G, self.rng.choice(adds))
        elif start == "hc":
            self.G = deepcopy(self._compute_hc_once())   # cached HC graph
        else:
            raise ValueError(
                "start must be 'empty'|'random'|'hc' or provide G0")

        self.bestG = None
        self.best_score = -np.inf
        return self.state()

    def state(self) -> Dict[str, Any]:
        t_idx = tau(self.t, self.L)
        s = {
            "adj": self.G.adj.copy(),
            "tau": t_idx,
            "is_gen": is_generative(t_idx, self.I_g),
            "budget": self.T - self.t,
        }
        if self.compute_bic_in_state:
            s["bic"] = self._bic(self.G)
        return s

    def features(self) -> np.ndarray:
        A = self.G.adj.astype(np.float32).reshape(-1)
        t_idx = tau(self.t, self.L)
        ctx = np.array(
            [t_idx / self.L, float(is_generative(t_idx, self.I_g)),
             (self.T - self.t) / max(1, self.T)],
            dtype=np.float32,
        )
        return np.concatenate([A, ctx])

    def key(self) -> Tuple[int, bytes]:
        """Tabular key = (tau, adj-bytes)"""
        return tau(self.t, self.L), self.G.adj.tobytes()

    def done(self) -> bool:
        return (self.t >= self.T) or (self.stall >= self.L_stall)

    def step(self, action: Tuple[str, Any, Any]):
        if self.done():
            return self.state(), 0.0, True, {"reason": "already_done"}

        G_prev = self.G
        G_next = apply_edit(G_prev, action)

        tau_idx = tau(self.t, self.L)
        use_gen = is_generative(tau_idx, self.I_g)

        r = self._hybrid_score_mode(
            G_next, use_gen) - self._hybrid_score_mode(G_prev, use_gen)

        self.G = G_next
        self.t += 1
        self.stall = 0 if r > 0 else (self.stall + 1)

        cur_score = self._hybrid_score_mode(self.G, use_gen)
        if np.sum(self.G.adj) > 0 and cur_score > self.best_score:
            self.best_score = cur_score
            self.bestG = deepcopy(self.G)

        info = {
            "tau": tau_idx,
            "is_gen": use_gen,
            "feasible": feasible_edits(self.G),
            "reward": float(r),
            "best_score": self.best_score,
        }
        return self.state(), float(r), self.done(), info

    def best_bic(self) -> float:
        if self.bestG is None:
            return float("-inf")
        return self._bic(self.bestG)

    def best_bic_per_sample(self) -> float:
        return self.best_bic() / max(1, self.n_tr)
## 7) Baselines (for comparison)

# === 7) Baselines (HC / GES / PC) ===
import numpy as np
import pandas as pd
from typing import List
from dag import DAG

from pgmpy.estimators import HillClimbSearch, GES
from pgmpy.estimators import BIC
# PC may not be present in some installs; we'll gate it.
try:
    from pgmpy.estimators import PC
    _HAS_PC = True
except Exception:
    _HAS_PC = False


def _cat_df_from_X_named(X: np.ndarray, var_names: List[str]) -> pd.DataFrame:
    df = pd.DataFrame(X, columns=var_names)
    for c in var_names:
        cats = np.unique(df[c])
        df[c] = pd.Categorical(df[c], categories=cats, ordered=False)
    return df


def _dag_from_pgmpy_model(model, var_names: List[str], k: int) -> DAG:
    name_to_idx = {n: i for i, n in enumerate(var_names)}
    G = DAG(var_names, k=k)
    for u, v in model.edges():
        G.adj[name_to_idx[u], name_to_idx[v]] = 1
    return G


def hc_bic_named(X: np.ndarray, var_names: List[str], max_indegree: int) -> DAG:
    df_named = _cat_df_from_X_named(X, var_names)
    scorer = BIC(df_named)
    hc = HillClimbSearch(df_named)
    model = hc.estimate(scoring_method=scorer,  # type: ignore
                        max_indegree=max_indegree)  # type: ignore
    return _dag_from_pgmpy_model(model, var_names, k=max_indegree)


def ges_bic_named(X: np.ndarray, var_names: List[str], max_indegree: int) -> DAG:
    df_named = _cat_df_from_X_named(X, var_names)
    scorer = BIC(df_named)
    ges = GES(df_named)
    model = ges.estimate(scoring_method=scorer)  # type: ignore
    return _dag_from_pgmpy_model(model, var_names, k=max_indegree)


def pc_named(X: np.ndarray, var_names: List[str]):
    if not _HAS_PC:
        raise RuntimeError("pgmpy PC estimator not available.")
    df_named = _cat_df_from_X_named(X, var_names)
    pc = PC(df_named)  # type: ignore
    res = pc.estimate(significance_level=0.05)
    model = res[0] if isinstance(res, tuple) else res
    return _dag_from_pgmpy_model(model, var_names, k=2)
## 8) Evaluation metrics

# === 8) Evaluation metrics ===
import numpy as np
from typing import Set, Tuple, Dict, List

# directed edges of our DAG


def edges(G) -> Set[Tuple[str, str]]:
    return {(G.vars[i], G.vars[j]) for i in range(G.d) for j in range(G.d) if G.adj[i, j] == 1}

# SHD: adds/deletes on skeleton + orientation errors on common skeleton


def shd(G, true_edges: Set[Tuple[str, str]]) -> int:
    pred = edges(G)
    # skeletons (undirected)
    Sp = {frozenset(e) for e in pred}
    St = {frozenset(e) for e in true_edges}
    add_del = len(Sp ^ St)
    # orientation disagreements for edges whose endpoints match
    common = Sp & St
    flips = 0
    for s in common:
        u, v = tuple(s)
        if ((u, v) in pred) != ((u, v) in true_edges):
            flips += 1
    return add_del + flips


def precision_recall_f1(pred: Set[Tuple[str, str]], true: Set[Tuple[str, str]]):
    tp = len(pred & true)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(true) if true else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f1

# Simple posterior predictive checks: TV distance of 1-way & limited 2-way marginals


def posterior_checks(X_real: np.ndarray, X_sim: np.ndarray, max_pairs: int = 50) -> Dict:
    d = X_real.shape[1]

    def _cards(Z):
        return [int(Z[:, j].max()) + 1 for j in range(Z.shape[1])]

    def _tvd_1d(Z1, Z2, j):
        r = max(int(Z1[:, j].max()), int(Z2[:, j].max())) + 1
        p = np.bincount(Z1[:, j], minlength=r).astype(float)
        q = np.bincount(Z2[:, j], minlength=r).astype(float)
        p /= p.sum()
        q /= q.sum()
        return 0.5 * np.abs(p - q).sum()

    def _tvd_2d(Z1, Z2, i, j):
        r_i = max(int(Z1[:, i].max()), int(Z2[:, i].max())) + 1
        r_j = max(int(Z1[:, j].max()), int(Z2[:, j].max())) + 1
        idx1 = Z1[:, i] * r_j + Z1[:, j]
        idx2 = Z2[:, i] * r_j + Z2[:, j]
        p = np.bincount(idx1, minlength=r_i * r_j).astype(float)
        q = np.bincount(idx2, minlength=r_i * r_j).astype(float)
        p /= p.sum()
        q /= q.sum()
        return 0.5 * np.abs(p - q).sum()

    # 1-way TVDs
    tvd1 = [_tvd_1d(X_real, X_sim, j) for j in range(d)]
    tvd1_mean = float(np.mean(tvd1))

    # 2-way TVDs (sample pairs if many)
    pairs = [(i, j) for i in range(d) for j in range(i+1, d)]
    if len(pairs) > max_pairs:
        rng = np.random.default_rng(0)
        pairs = list(rng.choice(pairs, size=max_pairs, replace=False))
    tvd2 = [_tvd_2d(X_real, X_sim, i, j) for (i, j) in pairs] if pairs else []
    tvd2_mean = float(np.mean(tvd2)) if tvd2 else 0.0

    return {
        "tvd1_per_var": tvd1,          # list length d
        "tvd1_mean": tvd1_mean,        # scalar
        "tvd2_mean": tvd2_mean,        # scalar over sampled pairs
        "num_pairs_2d": len(pairs),
    }
## 9) Q learner

import numpy as np
from collections import defaultdict
# --- helpers to keep actions hashable ---


def _as_tuple(a):
    # turns e.g. np.array(['add','A','B'], dtype='<U3') into ('add','A','B')
    return tuple(a.tolist()) if hasattr(a, "tolist") else tuple(a)


def epsilon_greedy(Q, s_key, actions, eps, rng):
    if (rng.random() < eps) or (not actions):
        a = rng.choice(actions) if actions else None
        return _as_tuple(a) if a is not None else None
    vals = [Q[(s_key, _as_tuple(a))] for a in actions]
    return _as_tuple(actions[int(np.argmax(vals))])


def qlearn_update(Q, s_key, a, r, s_next_key, gamma, alpha_lr, A_next):
    a = _as_tuple(a)
    A_next_t = [_as_tuple(x) for x in A_next]
    qmax_next = max((Q[(s_next_key, a2)] for a2 in A_next_t), default=0.0)
    Q[(s_key, a)] += alpha_lr * (r + gamma * qmax_next - Q[(s_key, a)])


def run_episode(env, Q, eps, gamma=0.99, alpha_lr=0.25, rng=np.random.default_rng(0),
                start_mode="hc", warm_start_best=True):
    # Warm start
    if warm_start_best and (getattr(env, "bestG", None) is not None):
        s = env.reset(start="empty", G0=env.bestG)  # restart from best
    else:
        s = env.reset(start=start_mode)             # 'hc' | 'random' | 'empty'

    total_r, steps = 0.0, 0
    while not env.done():
        s_key = env.key()
        A = feasible_edits(env.G)
        a = epsilon_greedy(Q, s_key, A, eps, rng)
        if a is None:
            break
        s_next, r, done, info = env.step(a)
        total_r += r
        steps += 1
        s_next_key = env.key()
        A_next = feasible_edits(env.G) if not done else []
        qlearn_update(Q, s_key, a, r, s_next_key, gamma, alpha_lr, A_next)
        if done:
            break
    return {"return": total_r, "steps": steps}
import pandas as pd
import matplotlib.pyplot as plt


def greedy_policy(Q):
    """Return greedy policy (best action per state) from Q-table."""
    policy = {}
    for (s_key, a), q in Q.items():
        if s_key not in policy or q > Q[(s_key, policy[s_key])]:
            policy[s_key] = a
    return policy


def train_agent(env, num_episodes=1000, eps_start=0.9, eps_end=0.05, eps_decay=0.999,
                gamma=0.99, alpha_lr=0.25, rng_seed=0, snapshot_every=50,
                optimistic_q=1.0, start_mode="hc", warm_start_best=True):
    rng = np.random.default_rng(rng_seed)
    Q = defaultdict(lambda: optimistic_q)
    history, snapshots = [], []
    eps = eps_start

    best_bic_sofar = float("-inf")
    best_bic_ps_sofar = float("-inf")

    for ep in range(1, num_episodes+1):
        stats = run_episode(env, Q, eps, gamma, alpha_lr, rng,
                            start_mode=("hc" if ep == 1 else "random"),
                            warm_start_best=warm_start_best)

        # metrics this episode
        ret = stats["return"]
        steps = stats["steps"]
        cur_best_bic = env.best_bic()
        cur_best_bic_ps = env.best_bic_per_sample()

        # running maxima
        if cur_best_bic > best_bic_sofar:
            best_bic_sofar = cur_best_bic
            best_bic_ps_sofar = cur_best_bic_ps

        row = {
            "episode": ep,
            "return": ret,
            "steps": steps,
            "epsilon": eps,
            "best_bic_ep": cur_best_bic,            # best BIC found within this episode
            "best_bic_ps_ep": cur_best_bic_ps,      # per-sample
            "best_bic_sofar": best_bic_sofar,       # running max (raw)
            "best_bic_ps_sofar": best_bic_ps_sofar  # running max (per-sample)
        }
        history.append(row)

        eps = max(eps_end, eps * eps_decay)

        if ep % snapshot_every == 0:
            snapshots.append({"episode": ep, "policy": greedy_policy(Q)})
            print(f"ep {row['episode']:03d} | return={row['return']:.2f} | "
                  f"steps={row['steps']} | eps={row['epsilon']:.3f} | "
                  f"best_bic_ep={row['best_bic_ep']:.4f}")

    return Q, pd.DataFrame(history), snapshots


def plot_returns(history_df, window=20):
    """Visualize improvement in returns over time with optional moving average."""
    x = history_df["episode"]
    y = history_df["return"]
    plt.plot(x, y, alpha=0.4, label="Return")
    if window > 1 and len(y) >= window:
        y_ma = y.rolling(window).mean()
        plt.plot(x, y_ma, label=f"MA({window})")
    plt.xlabel("Episode")
    plt.ylabel("Return")
    plt.title("Training Performance")
    plt.legend()
    plt.show()


def plot_best_bic(history_df):
    x = history_df["episode"]
    y_sofar = history_df["best_bic_sofar"]
    y_ep = history_df["best_bic_ep"]

    plt.plot(x, y_sofar, label="Best BIC so far")
    plt.plot(x, y_ep, label="Best BIC of episode", alpha=0.6)
    plt.xlabel("Episode")
    plt.ylabel("BIC (higher is better)")
    plt.title("Best BIC Over Time")
    plt.legend()
    plt.show()


def plot_bic_over_time(history_df):
    x = history_df["episode"]
    y = history_df["best_bic_ep"]
    plt.plot(x, y, label="Best BIC of Episode")
    plt.xlabel("Episode")
    plt.ylabel("BIC")
    plt.title("BIC Progress Over Episodes")
    plt.legend()
    plt.show()
## 10)Budgeted RL

# budget_env.py
from copy import deepcopy
import numpy as np


class BudgetGateEnv:
    """
    Thin wrapper around your RLiGEnv that:
      - Adds a 'budget' of allowed generative triggers per episode (B).
      - Lets the caller choose use_gen in {0,1} each step.
      - Computes reward with env._hybrid_score_mode(G, use_gen).
      - Updates env state exactly like RLiGEnv.step but with chosen use_gen.
    """

    def __init__(self, base_env, B: int):
        self.base = base_env
        self.B = int(B)
        self.b_left = int(B)

    # ---- passthroughs ----
    @property
    def vars(self): return self.base.vars
    @property
    def T(self): return self.base.T
    @property
    def L_stall(self): return self.base.L_stall
    @L_stall.setter
    def L_stall(self, v): self.base.L_stall = v
    @property
    def G(self): return self.base.G
    @property
    def bestG(self): return self.base.bestG

    def features(self):
        return self.base.features()

    def done(self):
        return self.base.done()

    def reset(self, *args, **kwargs):
        self.b_left = self.B
        return self.base.reset(*args, **kwargs)

    def state(self):
        s = self.base.state()
        s["budget_left"] = self.b_left
        return s

    def key(self):
        # keep the same state key as the base env for Q over edits;
        # gating policy will use features() instead.
        return self.base.key()

    # ---- step with external gating ----
    def step_with_gate(self, action, use_gen: int):
        """
        action: ('add'|'del'|'rev', u, v)   # same as before
        use_gen: 0 or 1
        """
        if self.base.done():
            return self.state(), 0.0, True, {"reason": "already_done"}

        # apply edit (re-uses your apply_edit logic via base.step's pattern)
        from dag import DAG
        G_prev = self.base.G
        G_next = apply_edit(G_prev, action)

        # compute reward under chosen gating mode
        r = self.base._hybrid_score_mode(G_next, bool(use_gen)) - \
            self.base._hybrid_score_mode(G_prev, bool(use_gen))

        # update base env bookkeeping (tau, stall, best tracking) exactly like RLiGEnv.step
        self.base.G = G_next
        self.base.t += 1
        self.base.stall = 0 if r > 0 else (self.base.stall + 1)

        cur_score = self.base._hybrid_score_mode(self.base.G, bool(use_gen))
        if np.sum(self.base.G.adj) > 0 and cur_score > self.base.best_score:
            self.base.best_score = cur_score
            self.base.bestG = deepcopy(self.base.G)

        if use_gen == 1 and self.b_left > 0:
            self.b_left -= 1

        info = {
            "tau": tau(self.base.t-1, self.base.L),
            "is_gen": bool(use_gen),
            "budget_left": self.b_left,
            "feasible": feasible_edits(self.base.G),
            "reward": float(r),
            "best_score": self.base.best_score,
        }
        return self.state(), float(r), self.base.done(), info
# meta_controller.py
import numpy as np


class GatePolicy:
    """
    Simple logistic gating policy: π(g=1|x) = sigmoid(w·x + b).
    Trained with REINFORCE on episode returns-to-go.
    """

    def __init__(self, feat_dim: int, lr: float = 1e-2, entropy_coef: float = 1e-3):
        self.w = np.zeros(feat_dim, dtype=np.float64)
        self.b = 0.0
        self.lr = float(lr)
        self.entropy_coef = float(entropy_coef)
        self.baseline = 0.0  # moving baseline for variance reduction

    def _sigmoid(self, z): return 1.0 / (1.0 + np.exp(-z))

    def pi(self, x):
        z = float(np.dot(self.w, x) + self.b)
        p = self._sigmoid(z)
        # clamp for numerical stability
        return min(max(p, 1e-6), 1.0 - 1e-6)

    def sample(self, x, budget_left: int):
        p = self.pi(x)
        g = 1 if (np.random.rand() < p and budget_left > 0) else 0
        # store log-prob for REINFORCE
        logp = np.log(p) if g == 1 else np.log(1.0 - p)
        return g, p, logp

    def update(self, traj, gamma=1.0):
        """
        traj: list of dicts with keys:
              x, logp, R           (R can be return-to-go from that step)
        """
        # moving baseline
        meanR = np.mean([t["R"] for t in traj]) if traj else 0.0
        self.baseline = 0.9*self.baseline + 0.1*meanR

        grad_w = np.zeros_like(self.w)
        grad_b = 0.0
        entropy = 0.0

        for t in traj:
            x = t["x"]
            logp = t["logp"]
            R = t["R"]
            # recover p from logp safely
            p = self.pi(x)
            # for g in {0,1}, ∇ log π(g|x) = (g - p) * ∇z, where z = w·x + b
            # we stored logp but not g; reconstruct g from logp sign:
            # if logp == log(p)  -> g=1; else -> g=0
            g = 1 if np.isclose(logp, np.log(p), rtol=0, atol=1e-9) else 0
            adv = (R - self.baseline)

            grad_z = (g - p) * adv
            grad_w += grad_z * x
            grad_b += grad_z

            # entropy bonus: - (p log p + (1-p) log (1-p))
            entropy += - (p*np.log(p) + (1-p)*np.log(1-p))

        # gradient ascent
        self.w += self.lr * (grad_w + self.entropy_coef *
                             np.sign(self.w) * 0.0)  # L1=0 by default
        self.b += self.lr * (grad_b)
        return dict(baseline=self.baseline, entropy=float(entropy))
# gating_helpers.py
import numpy as np


def gate_features(env_gate: BudgetGateEnv):
    """
    Build a small, stable feature vector for gating.
    """
    base = env_gate.base
    L = max(1, base.L)
    T = max(1, base.T)
    Ls = max(1, base.L_stall)
    tau_idx = tau(base.t, base.L)
    steps_left = T - base.t
    feats = np.array([
        tau_idx / L,
        base.stall / Ls,
        env_gate.b_left / max(1, env_gate.B),
        (env_gate.b_left / max(1, env_gate.B)) *
        (steps_left / T),  # budget pacing
        steps_left / T,
    ], dtype=np.float32)
    return feats


def best_edit_greedy(env_gate: BudgetGateEnv, use_gen: int, rng=np.random.default_rng(0)):
    """
    Greedy inner controller: pick feasible edit with max Δ score under chosen gating.
    """
    feas = feasible_edits(env_gate.base.G)
    if not feas:
        return None, 0.0
    base = env_gate.base
    # Precompute current score once
    s_prev = base._hybrid_score_mode(base.G, bool(use_gen))
    best_a, best_r = None, -1e18
    for a in feas:
        G_next = apply_edit(base.G, a)
        r = base._hybrid_score_mode(G_next, bool(use_gen)) - s_prev
        if r > best_r + 1e-12:
            best_r, best_a = r, a
    if best_a is None:
        best_a = rng.choice(feas)
        best_r = 0.0
    return best_a, float(best_r)
# train_meta.py
import numpy as np
# from meta_controller import GatePolicy
# from budget_env import BudgetGateEnv
# from gating_helpers import gate_features, best_edit_greedy


def train_meta_controller(
    base_env,
    budget_B: int = 5,
    episodes: int = 1000,
    lambda_gate: float = 0.0,   # optional soft penalty per gen trigger
    rng_seed: int = 0,
    start_mode: str = "hc",
    log_every: int = 50
):
    rng = np.random.default_rng(rng_seed)
    envg = BudgetGateEnv(base_env, B=budget_B)

    feat_dim = len(gate_features(envg))
    policy = GatePolicy(feat_dim=feat_dim, lr=5e-3, entropy_coef=1e-3)

    history = []
    for ep in range(1, episodes+1):
        envg.reset(start=start_mode if ep == 1 else "random")
        traj = []      # for gating updates
        ep_ret = 0.0
        gen_used = 0

        # run episode
        while not envg.done():
            x = gate_features(envg)
            # obeys budget internally
            g, p, logp = policy.sample(x, envg.b_left)
            if g == 1:
                gen_used += 1

            a, _ = best_edit_greedy(envg, g, rng=rng)
            if a is None:
                break
            _, r, done, info = envg.step_with_gate(a, g)

            # optional soft cost for triggering gen
            r_adj = r - (lambda_gate if g == 1 else 0.0)

            traj.append(dict(x=x, logp=logp, r=r_adj))
            ep_ret += r_adj
            if done:
                break

        # compute returns-to-go for REINFORCE
        G = 0.0
        for t in reversed(traj):
            G = t["r"] + G    # gamma=1.0 by default; adjust if you want
            t["R"] = G

        policy.update(traj, gamma=1.0)

        history.append(dict(episode=ep, return_=ep_ret, gen_used=gen_used))
        if ep % log_every == 0:
            print(
                f"ep {ep:04d} | return={ep_ret:.3f} | gen_used={gen_used}/{budget_B}")

    return policy, history
