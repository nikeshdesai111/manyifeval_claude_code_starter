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
