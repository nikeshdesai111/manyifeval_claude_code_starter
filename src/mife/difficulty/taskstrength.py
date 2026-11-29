"""Task-strength test analysis (configs/difficulty/task_strength_test.yaml), plus a free power check.

Per mechanism: logistic regression  violated ~ task level (easy/medium/hard) + rule-type FE + model FE
+ standardised prompt tokens + standardised response tokens.  Estimand: hard-minus-easy average marginal effect
(mean over the mechanism's responses of p(level = hard) - p(level = easy), covariates as observed).
Uncertainty: cluster bootstrap over seeds (percentile interval). Success: AME >= 5 pp and the 90% interval above 0.
statsmodels is not in the shared .venv, so the logit is fitted here by Newton-Raphson (tiny ridge for stability).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LEVELS = ("easy", "medium", "hard")


def design(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Columns: intercept, medium, hard, rule-type dummies, model dummies, z(prompt tokens), z(response tokens)."""
    X = [np.ones(len(df)), (df.tlev == "medium").to_numpy(float), (df.tlev == "hard").to_numpy(float)]
    names = ["const", "medium", "hard"]
    for col in ("type_id", "model_key"):
        cats = sorted(df[col].unique())
        for c in cats[1:]:
            X.append((df[col] == c).to_numpy(float))
            names.append(f"{col}={c}")
    for col in ("prompt_tokens", "response_tokens"):
        v = df[col].to_numpy(float)
        X.append((v - v.mean()) / (v.std() or 1.0))
        names.append(f"z_{col}")
    return np.column_stack(X), names


def fit_logit(X: np.ndarray, y: np.ndarray, ridge: float = 1e-4, iters: int = 50) -> np.ndarray:
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        g = X.T @ (y - p) - ridge * b
        H = (X * (p * (1 - p))[:, None]).T @ X + ridge * np.eye(len(b))
        step = np.linalg.solve(H, g)
        b += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return b


def ame_hard_minus_easy(df: pd.DataFrame) -> float:
    X, names = design(df)
    b = fit_logit(X, df.viol.to_numpy(float))
    Xe, Xh = X.copy(), X.copy()
    Xe[:, 1] = Xe[:, 2] = 0.0
    Xh[:, 1], Xh[:, 2] = 0.0, 1.0
    pe = 1 / (1 + np.exp(-(Xe @ b)))
    ph = 1 / (1 + np.exp(-(Xh @ b)))
    return float(np.mean(ph - pe))


def cluster_boot(df: pd.DataFrame, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    seeds = df.seed.unique()
    groups = {s: df[df.seed == s] for s in seeds}
    out = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.choice(seeds, len(seeds), replace=True)
        out[i] = ame_hard_minus_easy(pd.concat([groups[s] for s in pick], ignore_index=True))
    return out


def evaluate(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    est = ame_hard_minus_easy(df)
    b = cluster_boot(df, n_boot, rng)
    lo, hi = np.percentile(b, [5, 95])
    return {"ame": est, "ci90": [float(lo), float(hi)], "se": float(np.std(b, ddof=1)),
            "passes": bool(est >= 0.05 and lo > 0)}


def analyze_run(name: str = "taskstrength_v2", n_boot: int = 2000, label: str = "") -> dict:
    """The pre-registered analysis, run once on the Betty outputs of `name` (after pilot verify)."""
    import glob
    import json
    from .catalog import ROOT
    base = ROOT / "data" / "difficulty" / "pilot" / name
    V = pd.read_parquet(base / "verification.parquet")
    shards = glob.glob(str(base / "betty" / "generations" / "*" / "shard_*.parquet"))
    if shards:   # Betty vLLM run
        G = pd.concat([pd.read_parquet(f, columns=["prompt_id", "model_key", "sample_index", "n_output_tokens"])
                       for f in shards])
    else:        # Mac MLX run (a separate run folder; backends are never mixed)
        G = pd.concat([pd.read_json(f, lines=True)[["prompt_id", "model_key", "sample_index", "n_output_tokens"]]
                       for f in glob.glob(str(base / "generations" / "*_mlx.jsonl"))])
    tok = pd.concat([pd.read_parquet(base / "inputs" / f"tokenized_{m}.parquet", columns=["prompt_id", "n_input_tokens"])
                     .assign(model_key=m) for m in ("gemma2b", "llama", "gemma9b")])
    P = pd.read_parquet(base / "inputs" / "prompts.parquet")[["prompt_id", "seed_id", "mechanism", "task_level"]]
    D = (V.merge(G, on=["prompt_id", "model_key", "sample_index"]).merge(tok, on=["prompt_id", "model_key"])
          .merge(P, on="prompt_id"))
    D = D.assign(seed=D.seed_id, tlev=D.task_level, viol=(~D.passed).astype(float),
                 prompt_tokens=D.n_input_tokens, response_tokens=D.n_output_tokens)
    out = {"label": label or "pre-registered analysis", "models": sorted(D.model_key.unique()), "n_rows": len(D), "rows_by_cell": {f"{m}-{l}": int(n) for (m, l), n in D.groupby(["mechanism", "tlev"]).size().items()}}
    for mech in ("distractors", "reasoning"):
        d = D[D.mechanism == mech]
        r = evaluate(d, n_boot=n_boot, seed=2026112901)
        raw = {l: float(d[d.tlev == l].viol.mean()) for l in LEVELS}
        per_model = {}
        for m, dm in d.groupby("model_key"):
            rm = evaluate(dm, n_boot=n_boot, seed=2026112902)
            per_model[m] = {"ame_pp": round(100 * rm["ame"], 2), "ci90_pp": [round(100 * x, 2) for x in rm["ci90"]],
                            "raw_pp": {l: round(100 * float(dm[dm.tlev == l].viol.mean()), 1) for l in LEVELS}}
        out[mech] = {"adjusted_ame_pp": round(100 * r["ame"], 2), "ci90_pp": [round(100 * x, 2) for x in r["ci90"]],
                     "se_pp": round(100 * r["se"], 2), "passes": r["passes"],
                     "raw_viol_pp": {l: round(100 * v, 1) for l, v in raw.items()},
                     "raw_hard_minus_easy_pp": round(100 * (raw["hard"] - raw["easy"]), 2),
                     "raw_medium_minus_easy_pp": round(100 * (raw["medium"] - raw["easy"]), 2),
                     "per_model": per_model,
                     "mean_prompt_tokens": {l: round(float(d[d.tlev == l].prompt_tokens.mean()), 1) for l in LEVELS},
                     "mean_response_tokens": {l: round(float(d[d.tlev == l].response_tokens.mean()), 1) for l in LEVELS}}
    tag = f"_{label.split()[0].lower()}" if label else ""
    (ROOT / "results" / "difficulty" / f"{name}_analysis{tag}.json").write_text(json.dumps(out, indent=1))
    return out
