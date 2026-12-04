"""Part A of ../PRESPEC_task_extras.md: can awkwardness be read off the hidden state, beyond the text embeddings?

    cd ~/Documents/manyifeval_claude_code_starter
    for s in train test; do MIFE_K10_SPLIT=$s MIFE_K10_GENS=llama,gemma2b,gemma9b \
        PYTHONPATH=src:pilots/results_page_v2 .venv/bin/python pilots/k10_task_extras/code/decode_awk.py; done

Target: double-centred primary awkwardness r_A per (pool, configuration, task, rule) cell, on a seeded 20% of each
pool's configurations. Features: text = EP (prompt) + ER (rule); hidden = H at H2's layer, seeded Gaussian random
projection to 1,024, + ER. Ridge per rule type, penalty by pooled out-of-fold R2 (5 K10 folds); TEST uses the TRAIN
fit unchanged (coefficients and scalers saved by the TRAIN run).
"""
from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TABLES = ROOT / "tables"
STATE = ROOT / "state"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT.parent / "awkwardness" / "code"))
from extras import spec_ok  # noqa: E402

SEED = 20261202
FRAC = 0.2
LAYER = {"llama": 16, "gemma2b": 27, "gemma9b": 21}
LAMBDAS = [10.0 ** e for e in range(10)]  # deviation 2026-12-02: grid widened from 10^5 to 10^9
RP_DIM = 1024


def sample_rows(D: pd.DataFrame) -> pd.DataFrame:
    """A seeded 20% of each pool's configurations (all their cells)."""
    rng = np.random.default_rng(SEED)
    keep = []
    for g, cfgs in D.groupby("group_id").config_id.unique().sort_index().items():
        cfgs = np.sort(cfgs)
        n = max(1, int(round(FRAC * len(cfgs))))
        keep += [(g, c) for c in rng.choice(cfgs, size=n, replace=False)]
    K = pd.DataFrame(keep, columns=["group_id", "config_id"])
    return D.merge(K, on=["group_id", "config_id"])


def target_table(gen, split):
    import analysis as A
    from mife.k10paper.ev import matches
    from mife.k10paper.ev.common import GENS
    cells = A.load_cells(GENS)
    Aw = A.awk_table(cells, gen)
    C = A.cells_from_pairs(matches.load("task_pairs"))
    C["task_key"] = C.task_key.astype(int)
    D = C.merge(Aw[["group_id", "task_key", "rule_id", "type_id", "A_primary"]], on=["group_id", "task_key", "rule_id", "type_id"],
                how="inner", validate="many_to_one")
    from mife.k10paper import kdata
    allowed = kdata.allowed_ids(split)
    D = D[D.prompt_id.isin(allowed)]
    D = A.full_configs(D).copy()
    D["y"] = A.double_center(D, "A_primary")
    D = sample_rows(D)
    n_cfg = D.groupby("group_id").config_id.transform("nunique")
    n_cell = D.groupby(["group_id", "config_id"]).rule_id.transform("size")
    D["w"] = 1.0 / D.group_id.nunique() / n_cfg / n_cell
    return D.reset_index(drop=True)


def features(D, gen, split):
    from mife.k10paper import kdata
    from mife.k10paper.paths import FEAT
    sub = "" if split == "train" else "test"
    P = kdata.prompts(split)
    pix = pd.Series(np.arange(len(P)), index=P.prompt_id)
    rows = pix.reindex(D.prompt_id).to_numpy()
    assert not np.isnan(rows.astype(float)).any()
    EP = np.load(FEAT / "shared" / sub / "EP.npy", mmap_mode="r")
    ERk = pd.read_parquet(FEAT / "shared" / sub / "ER_keys.parquet")
    ER = np.load(FEAT / "shared" / sub / "ER.npy", mmap_mode="r")
    rix = pd.Series(np.arange(len(ERk)), index=ERk.rule_id).reindex(D.rule_id).to_numpy()
    assert not np.isnan(rix.astype(float)).any()
    H = np.load(FEAT / gen / sub / f"H{LAYER[gen]}.npy", mmap_mode="r")
    order = np.argsort(rows)
    up, inv = np.unique(rows[order], return_inverse=True)
    def gather(M):
        X = np.asarray(M[up], dtype=np.float32)[inv]
        out = np.empty_like(X)
        out[order] = X
        return out
    G = np.random.default_rng(SEED).normal(size=(H.shape[1], RP_DIM)).astype(np.float32) / np.sqrt(RP_DIM)
    Ep, Hh = gather(EP), gather(H) @ G
    Er = np.asarray(ER[rix], dtype=np.float32)
    return np.hstack([Ep, Er]), np.hstack([Hh, Er])


def standardise(X, key, gen, split):
    f = STATE / f"scaler_{gen}_{key}.npz"
    if split == "train":
        mu, sd = X.mean(0), X.std(0)
        sd[sd == 0] = 1
        np.savez(f, mu=mu, sd=sd)
    else:
        s = np.load(f)
        mu, sd = s["mu"], s["sd"]
    return (X - mu) / sd


def ridge_oof(X, y, w, fold):
    """Per-type ridge; returns OOF predictions for each lambda, and the chosen lambda (pooled OOF weighted R2)."""
    folds = np.unique(fold)
    preds = np.zeros((len(LAMBDAS), len(y)))
    for f in folds:
        tr, te = fold != f, fold == f
        Xt, yt = X[tr], y[tr]
        ym = yt.mean()
        G = Xt.T @ Xt
        b = Xt.T @ (yt - ym)
        ev, V = np.linalg.eigh(G)
        Vb = V.T @ b
        XV = X[te] @ V
        for i, lam in enumerate(LAMBDAS):
            preds[i, te] = XV @ (Vb / (ev + lam)) + ym
    return preds


def r2_sums(y, yhat, w, gi, G):
    S = np.zeros((G, 4))
    np.add.at(S[:, 0], gi, w * (y - yhat) ** 2)
    np.add.at(S[:, 1], gi, w * y ** 2)
    np.add.at(S[:, 2], gi, w * y)
    np.add.at(S[:, 3], gi, w)
    return S


def r2_from(S, W):
    T = W @ S
    sst = T[:, 1] - T[:, 2] ** 2 / T[:, 3]
    return 1 - T[:, 0] / sst


def run():
    from completion_a import boot_M
    from mife.k10paper import kdata
    from mife.k10paper.ev.common import GENS
    from mife.k10paper.ev.paths import SPLIT
    assert spec_ok(), "PRESPEC_task_extras.md changed since its sha256 was recorded"
    TABLES.mkdir(exist_ok=True)
    STATE.mkdir(exist_ok=True)
    if SPLIT == "test":
        assert (TABLES / "partA_decode_awk_train.csv").exists(), "run the TRAIN split first"
    fog = kdata.fold_of_group()
    out, chosen = [], []
    for gen in GENS:
        D = target_table(gen, SPLIT)
        Xt, Xh = features(D, gen, SPLIT)
        Xt, Xh = standardise(Xt, "text", gen, SPLIT), standardise(Xh, "hidden", gen, SPLIT)
        y, w = D.y.to_numpy(), D.w.to_numpy()
        groups = sorted(D.group_id.unique())
        gi = D.group_id.map({g: i for i, g in enumerate(groups)}).to_numpy()
        yhat = {"text": np.zeros(len(y)), "hidden": np.zeros(len(y))}
        for ty, idx in D.groupby("type_id").indices.items():
            for key, X in (("text", Xt), ("hidden", Xh)):
                if SPLIT == "train":
                    fold = D.group_id.iloc[idx].map(fog).to_numpy()
                    P = ridge_oof(X[idx], y[idx], w[idx], fold)
                    sc = [1 - np.sum(w[idx] * (y[idx] - p) ** 2) / np.sum(w[idx] * (y[idx] - np.average(y[idx], weights=w[idx])) ** 2) for p in P]
                    i = int(np.nanargmax(sc))
                    yhat[key][idx] = P[i]
                    Xa, ya = X[idx], y[idx]
                    ym = ya.mean()
                    beta = np.linalg.solve(Xa.T @ Xa + LAMBDAS[i] * np.eye(Xa.shape[1]), Xa.T @ (ya - ym))
                    np.savez(STATE / f"coef_{gen}_{key}_{ty.replace(':', '__')}.npz", beta=beta, intercept=ym, lam=LAMBDAS[i])
                    chosen.append(dict(generator=gen, type_id=ty, features=key, lam=LAMBDAS[i], oof_r2=float(sc[i]), n=len(idx)))
                else:
                    c = np.load(STATE / f"coef_{gen}_{key}_{ty.replace(':', '__')}.npz")
                    yhat[key][idx] = X[idx] @ c["beta"] + c["intercept"]
        St = r2_sums(y, yhat["text"], w, gi, len(groups))
        Sh = r2_sums(y, yhat["hidden"], w, gi, len(groups))
        M, one = boot_M(groups), np.ones((1, len(groups)))
        for name, fn in (("r2_text", lambda W: r2_from(St, W)), ("r2_hidden", lambda W: r2_from(Sh, W)),
                         ("r2_hidden_minus_text", lambda W: r2_from(Sh, W) - r2_from(St, W))):
            pt, bt = fn(one)[0], fn(M)
            bt = bt[np.isfinite(bt)]
            out.append(dict(split=SPLIT, generator=gen, metric=name, est=float(pt), lo=float(np.quantile(bt, .025)),
                            hi=float(np.quantile(bt, .975)), n_rows=len(D), n_pools=len(groups)))
        print(gen, "done", flush=True)
        del D, Xt, Xh
        gc.collect()
    pd.DataFrame(out).to_csv(TABLES / f"partA_decode_awk_{SPLIT}.csv", index=False)
    if chosen:
        pd.DataFrame(chosen).to_csv(TABLES / "partA_penalties_train.csv", index=False)
    print(pd.DataFrame(out).round(3).to_string(index=False))


if __name__ == "__main__":
    run()
