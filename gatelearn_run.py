#!/usr/bin/env python3
import argparse
from pathlib import Path
from typing import Iterable, Tuple, Set

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from core import (
    RLiGEnv, BudgetGateEnv, gate_features, best_edit_greedy, train_meta_controller,
    edges, bic_score, hc_bic_named, ges_bic_named, pc_named, shd, precision_recall_f1,
)
try:
    from core import _HAS_PC  # optional flag exposed by your core
except Exception:
    _HAS_PC = False

from config import (
    load_config,
    get_str, get_int, get_float, get_bool,
)

# -------- helpers --------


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
    nx.draw(G, pos, with_labels=True, node_size=1500, node_color="lightblue",
            arrowsize=18, font_size=12)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def _plot_returns_png(history_df: pd.DataFrame, out_path: Path, window: int = 5):
    x = history_df["episode"]
    y = history_df["return_"]
    plt.figure()
    plt.plot(x, y, alpha=0.4, label="Return")
    if window > 1 and len(y) >= window:
        y_ma = y.rolling(window).mean()
        plt.plot(x, y_ma, label=f"MA({window})")
    plt.xlabel("Episode")
    plt.ylabel("Return")
    plt.title("Gating Training Performance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def _plot_gen_used_png(history_df: pd.DataFrame, out_path: Path):
    x = history_df["episode"]
    g = history_df["gen_used"]
    plt.figure()
    plt.plot(x, g, label="Generative triggers used")
    plt.xlabel("Episode")
    plt.ylabel("# gen used")
    plt.title("Gate Usage per Episode")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def _load_true_edges_from_cfg(cfg) -> Set[Tuple[str, str]] | None:
    val = cfg.get("evaluation", {}).get("true_edges", None)
    if val is None:
        return None
    edges_set: Set[Tuple[str, str]] = set()
    if isinstance(val, str):
        path = Path(val)
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
            for _, r in df.iterrows():
                edges_set.add((str(r[0]), str(r[1])))
        else:
            try:
                df = pd.read_json(path)
                for _, r in df.iterrows():
                    edges_set.add((str(r[0]), str(r[1])))
            except Exception:
                import yaml
                with open(path, "r") as f:
                    data = yaml.safe_load(f)
                for u, v in data:
                    edges_set.add((str(u), str(v)))
    elif isinstance(val, list):
        for pair in val:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                edges_set.add((str(pair[0]), str(pair[1])))
    return edges_set

# -------- main --------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="YAML config path")
    args = ap.parse_args()
    cfg = load_config(args.config)

    # params
    csv_path = get_str(cfg, "data", "path")
    train_frac = get_float(cfg, "data", "train_frac", default=0.8)
    seed = get_int(cfg, "seed", default=42)

    env_k = get_int(cfg, "env", "k", default=2)
    env_L = get_int(cfg, "env", "L", default=4)
    env_T = get_int(cfg, "env", "T", default=20)

    alpha = get_float(cfg, "score", "alpha", default=1.0)
    beta = get_float(cfg, "score", "beta", default=5e-2)
    Ns = get_int(cfg, "score", "Ns", default=1000)
    gen_metric = get_str(cfg, "score", "gen_metric", default="mmd")
    alpha_dir = get_float(cfg, "score", "alpha_dirichlet", default=1.0)
    bic_per_sample = get_bool(cfg, "score", "bic_per_sample", default=True)

    budget_B = get_int(cfg, "gate", "budget_B", default=5)
    episodes = get_int(cfg, "gate", "episodes", default=800)
    lambda_gate = get_float(cfg, "gate", "lambda_gate", default=0.0)
    start_mode = get_str(cfg, "gate", "start_mode", default="hc")
    log_every = get_int(cfg, "gate", "log_every", default=50)

    out_dir = Path(get_str(cfg, "outputs", "dir", default="outputs"))
    out_hist = get_str(cfg, "outputs", "gate_history",
                       default=str(out_dir / "gate_history.csv"))
    dag_png = _ensure_dir(out_dir / "dag.png")
    returns_png = _ensure_dir(out_dir / "returns.png")
    gen_used_png = _ensure_dir(out_dir / "gen_used.png")

    TRUE_EDGES = _load_true_edges_from_cfg(cfg)

    # data
    rng = np.random.default_rng(seed)
    df = pd.read_csv(csv_path)
    X_all = encode_df(df)
    n = len(X_all)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_tr = int(train_frac * n)
    X_tr, X_te = X_all[idx[:n_tr]], X_all[idx[n_tr:]]
    var_names = list(df.columns)

    # base env (no schedule; gate decides)
    env = RLiGEnv(
        vars_=var_names,
        k=env_k, L=env_L, T=env_T, I_g=set(),
        alpha=alpha, beta=beta, Ns=Ns,
        X_tr=X_tr, X_te=X_te,
        rng_seed=seed, L_stall=max(1, env_L),
        gen_metric=gen_metric, alpha_dirichlet=alpha_dir,
        bic_per_sample=bic_per_sample,
    )

    # train gate
    policy, history = train_meta_controller(
        base_env=env, budget_B=budget_B, episodes=episodes,
        lambda_gate=lambda_gate, rng_seed=seed, start_mode=start_mode,
        log_every=log_every
    )
    history_df = pd.DataFrame(history)
    history_df["episode"] = np.arange(1, len(history_df) + 1)

    # deterministic rollout
    envg = BudgetGateEnv(env, B=budget_B)
    envg.reset(start=start_mode)
    while not envg.done():
        x = gate_features(envg)
        g = 1 if (policy.pi(x) >= 0.5 and envg.b_left > 0) else 0
        a, _ = best_edit_greedy(envg, g)
        if a is None:
            break
        _, _, done, _ = envg.step_with_gate(a, g)
        if done:
            break

    bestG = envg.base.bestG
    if bestG is not None:
        print("best edges:", list(edges(bestG)))
        print("best BIC(train):", bic_score(bestG, X_tr))
    else:
        print("No best DAG recorded.")

    # evaluation (optional TRUE_EDGES)
    if bestG is not None and TRUE_EDGES:
        def eval_G(G, name):
            pred = edges(G)
            s = shd(G, TRUE_EDGES)
            p, r, f1 = precision_recall_f1(pred, TRUE_EDGES)
            print(f"{name}: SHD={s}, Precision={p:.3f}, Recall={r:.3f}, F1={f1:.3f}")
            return [name, s, p, r, f1]

        rows = [eval_G(bestG, "GateRL")]
        hc_G = hc_bic_named(X_tr, var_names, max_indegree=env_k)
        ges_G = ges_bic_named(X_tr, var_names, max_indegree=env_k)
        rows.append(eval_G(hc_G, "HC"))
        rows.append(eval_G(ges_G, "GES"))
        if _HAS_PC:
            try:
                pc_G = pc_named(X_tr, var_names)  # type: ignore
                rows.append(eval_G(pc_G, "PC"))
            except Exception:
                pass

        results = pd.DataFrame(
            rows, columns=["Method", "SHD", "Precision", "Recall", "F1"])
        print("\nComparison:\n", results)
    else:
        if TRUE_EDGES is None:
            print("NOTE: no TRUE_EDGES in config; skipping SHD/PR metrics & baselines.")

    # save figs (3 pngs)
    if bestG is not None:
        _draw_dag_png(env.vars, bestG.adj, dag_png,
                      layout="spring", figsize=(4, 4))
    if not history_df.empty:
        _plot_returns_png(history_df, returns_png, window=5)
        _plot_gen_used_png(history_df, gen_used_png)

    print(f"Saved DAG plot -> {dag_png}")
    print(f"Saved returns plot -> {returns_png}")
    print(f"Saved gen-used plot -> {gen_used_png}")

    # save history
    _ensure_dir(out_hist)
    history_df.to_csv(out_hist, index=False)
    print(f"Saved gating history -> {out_hist}")


if __name__ == "__main__":
    main()
