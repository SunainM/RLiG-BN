#!/usr/bin/env python3
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Iterable, Tuple, Set

from core import (
    RLiGEnv, train_agent, edges, bic_score,
    hc_bic_named, ges_bic_named, pc_named,  # baselines
    shd, precision_recall_f1,
)
# If your core exposes _HAS_PC, you can import it; else we’ll guard with try/except.
try:
    from core import _HAS_PC  # type: ignore
except Exception:
    _HAS_PC = False  # fallback

from config import (
    load_config,
    get_str, get_int, get_float, get_bool, get_set_of_ints,
)


def encode_df(df: pd.DataFrame) -> np.ndarray:
    return df.apply(lambda c: c.astype("category").cat.codes).to_numpy(dtype=int)


def _ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _draw_dag_png(var_names: Iterable[str], adj: np.ndarray, out_path: Path,
                  layout: str = "spring", figsize=(4, 4), k: float = 1.2, seed: int = 42):
    import networkx as nx
    G = nx.DiGraph()
    vars_list = list(var_names)
    G.add_nodes_from(vars_list)
    d = adj.shape[0]
    for i in range(d):
        for j in range(d):
            if adj[i, j] == 1:
                G.add_edge(vars_list[i], vars_list[j])

    if layout == "spring":
        pos = nx.spring_layout(G, seed=seed, k=(k if k is not None else None))
    elif layout == "circular":
        pos = nx.circular_layout(G)
    elif layout == "shell":
        pos = nx.shell_layout(G)
    elif layout == "spectral":
        pos = nx.spectral_layout(G)
    else:
        pos = nx.spring_layout(G, seed=seed)

    plt.figure(figsize=figsize)
    nx.draw(
        G, pos, with_labels=True,
        node_size=1500, node_color="lightblue",
        arrowsize=18, font_size=12
    )
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def _plot_returns_png(history_df: pd.DataFrame, out_path: Path, window: int = 5):
    x = history_df["episode"]
    y = history_df["return"]
    plt.figure()
    plt.plot(x, y, alpha=0.4, label="Return")
    if window > 1 and len(y) >= window:
        y_ma = y.rolling(window).mean()
        plt.plot(x, y_ma, label=f"MA({window})")
    plt.xlabel("Episode")
    plt.ylabel("Return")
    plt.title("Training Performance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def _plot_best_bic_png(history_df: pd.DataFrame, out_path: Path):
    x = history_df["episode"]
    y_sofar = history_df["best_bic_sofar"]
    y_ep = history_df["best_bic_ep"]
    plt.figure()
    plt.plot(x, y_sofar, label="Best BIC so far")
    plt.plot(x, y_ep, label="Best BIC of episode", alpha=0.6)
    plt.xlabel("Episode")
    plt.ylabel("BIC (higher is better)")
    plt.title("Best BIC Over Time")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def _load_true_edges_from_cfg(cfg) -> Set[Tuple[str, str]] | None:
    """
    Expect either:
      evaluation.true_edges:
        - [A, T]
        - [S, L]
      or a string path to a CSV/JSON/YAML file with rows of 2 strings.
    """
    val = cfg.get("evaluation", {}).get("true_edges", None)
    if val is None:
        return None
    edges_set: Set[Tuple[str, str]] = set()
    if isinstance(val, str):
        path = Path(val)
        if path.suffix.lower() in {".csv"}:
            df = pd.read_csv(path)
            # expect columns u,v
            for _, r in df.iterrows():
                edges_set.add((str(r[0]), str(r[1])))
        else:
            # try yaml/json via pandas
            try:
                df = pd.read_json(path)
                for _, r in df.iterrows():
                    edges_set.add((str(r[0]), str(r[1])))
            except Exception:
                import yaml
                with open(path, "r") as f:
                    data = yaml.safe_load(f)
                for item in data:
                    u, v = item
                    edges_set.add((str(u), str(v)))
    elif isinstance(val, list):
        for pair in val:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                edges_set.add((str(pair[0]), str(pair[1])))
    return edges_set


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="YAML config path")
    ap.add_argument(
        "--override",
        nargs="*",
        default=[],
        help="k=v overrides (dot.notation), e.g. data.train_frac=0.9 env.I_g=0,2",
    )
    args = ap.parse_args()

    cfg = load_config(args.config)

    # optional overrides
    for kv in args.override:
        if "=" not in kv:
            raise ValueError(f"override must be k=v, got: {kv}")
        k, v = kv.split("=", 1)
        keys = k.split(".")
        cur = cfg
        for key in keys[:-1]:
            if not isinstance(cur, dict):
                raise ValueError(
                    f"override path collides with non-dict at {key}")
            cur = cur.setdefault(key, {})
        v_lower = v.strip().lower()
        if v_lower in {"true", "false"}:
            val = (v_lower == "true")
        else:
            try:
                if "." in v or "e" in v_lower:
                    val = float(v)
                else:
                    val = int(v)
            except ValueError:
                val = v
        cur[keys[-1]] = val

    # ----- params -----
    csv_path = get_str(cfg, "data", "path")
    train_frac = get_float(cfg, "data", "train_frac", default=0.8)
    seed = get_int(cfg, "seed", default=42)

    env_k = get_int(cfg, "env", "k", default=2)
    env_L = get_int(cfg, "env", "L", default=4)
    env_T = get_int(cfg, "env", "T", default=20)
    I_g = get_set_of_ints(cfg, "env", "I_g", default="1,3")

    alpha = get_float(cfg, "score", "alpha", default=1.0)
    beta = get_float(cfg, "score", "beta", default=5e-2)
    Ns = get_int(cfg, "score", "Ns", default=1000)
    gen_metric = get_str(cfg, "score", "gen_metric", default="mmd")
    alpha_dir = get_float(cfg, "score", "alpha_dirichlet", default=1.0)
    bic_per_sample = get_bool(cfg, "score", "bic_per_sample", default=True)

    episodes = get_int(cfg, "qlearn", "episodes", default=3000)
    eps_start = get_float(cfg, "qlearn", "eps_start", default=1.0)
    eps_end = get_float(cfg, "qlearn", "eps_end", default=0.05)
    eps_decay = get_float(cfg, "qlearn", "eps_decay", default=0.995)
    gamma = get_float(cfg, "qlearn", "gamma", default=0.99)
    alpha_lr = get_float(cfg, "qlearn", "alpha_lr", default=0.25)
    optimistic_q = get_float(cfg, "qlearn", "optimistic_q", default=0.0)
    snapshot_every = get_int(cfg, "qlearn", "snapshot_every", default=100)
    start_mode = get_str(cfg, "qlearn", "start_mode", default="hc")
    warm_start_best = get_bool(cfg, "qlearn", "warm_start_best", default=True)

    out_hist = get_str(cfg, "outputs", "qlearn_history",
                       default="qlearn_history.csv")
    out_dir = Path(get_str(cfg, "outputs", "dir", default="outputs"))
    dag_png = _ensure_dir(out_dir / "dag.png")
    returns_png = _ensure_dir(out_dir / "returns.png")
    bestbic_png = _ensure_dir(out_dir / "best_bic.png")

    # optional ground truth edges
    TRUE_EDGES = _load_true_edges_from_cfg(cfg)

    # ----- data -----
    rng = np.random.default_rng(seed)
    df = pd.read_csv(csv_path)
    X_all = encode_df(df)
    n = len(X_all)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_tr = int(train_frac * n)
    X_tr, X_te = X_all[idx[:n_tr]], X_all[idx[n_tr:]]
    var_names = list(df.columns)

    # ----- env -----
    env = RLiGEnv(
        vars_=var_names,
        k=env_k, L=env_L, T=env_T, I_g=I_g,
        alpha=alpha, beta=beta, Ns=Ns,
        X_tr=X_tr, X_te=X_te,
        rng_seed=seed, L_stall=max(1, env_L),
        gen_metric=gen_metric, alpha_dirichlet=alpha_dir,
        bic_per_sample=bic_per_sample,
    )

    # ----- train -----
    Q, history_df, snapshots = train_agent(
        env,
        num_episodes=episodes, snapshot_every=snapshot_every,
        eps_start=eps_start, eps_end=eps_end, eps_decay=eps_decay,
        gamma=gamma, alpha_lr=alpha_lr, rng_seed=seed,
        optimistic_q=optimistic_q, start_mode=start_mode,
        warm_start_best=warm_start_best,
    )

    # ----- report core -----
    print("episodes:", len(history_df))
    if env.bestG is not None:
        print("best edges:", list(edges(env.bestG)))
        print("best BIC(train):", bic_score(env.bestG, X_tr))
    else:
        print("No best DAG recorded.")

    # ----- evaluation (optional TRUE_EDGES) -----
    if env.bestG is not None and TRUE_EDGES:
        rl_pred = edges(env.bestG)
        rl_shd = shd(env.bestG, TRUE_EDGES)
        rl_p, rl_r, rl_f1 = precision_recall_f1(rl_pred, TRUE_EDGES)

        # baselines
        hc_G = hc_bic_named(X_tr, var_names, max_indegree=env_k)
        ges_G = ges_bic_named(X_tr, var_names, max_indegree=env_k)
        pc_G = None
        if _HAS_PC:
            try:
                pc_G = pc_named(X_tr, var_names)  # type: ignore
            except Exception:
                pc_G = None

        def eval_G(G, name):
            pred = edges(G)
            s = shd(G, TRUE_EDGES)
            p, r, f1 = precision_recall_f1(pred, TRUE_EDGES)
            print(f"{name}: SHD={s}, Precision={p:.3f}, Recall={r:.3f}, F1={f1:.3f}")
            return [name, s, p, r, f1]

        rows = [
            eval_G(env.bestG, "RL Agent"),
            eval_G(hc_G, "HC"),
            eval_G(ges_G, "GES"),
        ]
        if pc_G is not None:
            rows.append(eval_G(pc_G, "PC"))

        results = pd.DataFrame(
            rows, columns=["Method", "SHD", "Precision", "Recall", "F1"])
        print("\nComparison:\n", results)
    else:
        if TRUE_EDGES is None:
            print("NOTE: no TRUE_EDGES in config; skipping SHD/PR metrics & baselines.")
        # else: no bestG -> already printed.

    # ----- save figures -----
    if env.bestG is not None:
        _draw_dag_png(env.vars, env.bestG.adj, dag_png,
                      layout="spring", figsize=(4, 4))

    _plot_returns_png(history_df, returns_png, window=5)
    _plot_best_bic_png(history_df, bestbic_png)

    print(f"Saved DAG plot -> {dag_png}")
    print(f"Saved returns plot -> {returns_png}")
    print(f"Saved best-BIC plot -> {bestbic_png}")

    # final BIC lines from history
    if not history_df.empty:
        print("Final best raw BIC:", history_df["best_bic_sofar"].iloc[-1])
        print("Final best BIC per-sample:",
              history_df["best_bic_ps_sofar"].iloc[-1])

    # ----- save history -----
    _ensure_dir(out_hist)
    history_df.to_csv(out_hist, index=False)
    print(f"Saved training history -> {out_hist}")


if __name__ == "__main__":
    main()
