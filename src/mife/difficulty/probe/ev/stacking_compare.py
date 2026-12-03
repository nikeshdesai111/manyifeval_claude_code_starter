"""TRAIN-only comparison of stacking variants for D4 / D6 (draft difficulty prespec, sections 4 and 7).

Why: as specified (per type, unpenalised logistic on logit(pred) + 8 design terms, out of fold), the recalibrated
predictors are WORSE out of fold than the raw predictions (B2c > B2, B2+D > B2c in NLL, all three models), because
calibration differs from pool to pool and 16 training pools do not pin down 10 coefficients per type.

Selection rule, fixed before looking at D4 / D6 under any variant: a variant is judged ONLY by the out-of-fold NLL of
its own stacked predictors, and must satisfy, in every model,
   (a) recalibration does not hurt: NLL(B2c) <= NLL(B2) and NLL(H2c) <= NLL(H2) (within 0.001 nats);
   (b) adding the design does not hurt: NLL(B2+D) <= NLL(B2c) and NLL(H2+D) <= NLL(H2c) (within 0.001 nats).
Among variants passing, prefer the one with the lowest mean NLL over the four stacked predictors and models. D4 and
D6 under each variant are reported for transparency, never used to choose.

Variants (all per rule type unless stated; all out of fold over the 5 TRAIN folds; every predictor stacked the same way):
  V0 spec      unpenalised: intercept + slope on logit(pred) [+ step(2) + level(2) + step x level(4)]
  V1 offset    slope fixed at 1 (logit(pred) as offset): "c" = raw prediction; "+D" = offset + intercept + 8 design terms
  V2 shared    one model over all types: intercept + slope [+ 8 design terms], common to every type
  V3 shrink    V0's terms, ridge toward the identity (intercept 0, slope 1, design 0); penalty chosen per outer fold by
               inner 4-fold CV on the training folds, same grid for every predictor
  V4 offset+shared  slope fixed at 1, one model over all types: "c" = raw; "+D" = offset + intercept + 8 design terms
Run: PYTHONPATH=src python -m mife.difficulty.probe.ev.stacking_compare
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import difficulty_tests as DT

GRID = (1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6)
TOL = 1e-3


def fit(X, v, n, off, lam=0.0, iters=100, tol=1e-10):
    """Binomial logistic with offset; ridge lam on every coefficient (toward 0 = toward the offset)."""
    p = X.shape[1]
    beta = np.zeros(p)
    pen = np.full(p, lam if lam > 0 else 1e-6)
    for _ in range(iters):
        eta = np.clip(off + X @ beta, -30, 30)
        mu = 1 / (1 + np.exp(-eta))
        g = X.T @ (v - n * mu) - pen * beta
        H = (X * (n * mu * (1 - mu))[:, None]).T @ X + np.diag(pen)
        step = np.linalg.solve(H, g)
        beta += step
        if np.max(np.abs(step)) < tol:
            break
    return beta


def design_terms(d):
    s12, s20 = d.task_level.eq("s12").to_numpy(float), d.task_level.eq("s20").to_numpy(float)
    med, hard = d.level.eq("medium").to_numpy(float), d.level.eq("hard").to_numpy(float)
    return np.stack([s12, s20, med, hard, s12 * med, s12 * hard, s20 * med, s20 * hard], 1)


def parts(d, pred, with_d, variant):
    """Returns X, offset for the variant."""
    z = DT._logit(d[pred].to_numpy())
    one = np.ones((len(d), 1))
    D = design_terms(d) if with_d else np.zeros((len(d), 0))
    if variant in ("V0", "V2"):
        return np.c_[one, z, D], np.zeros(len(d))
    if variant in ("V1", "V4"):
        return np.c_[one, D], z
    if variant == "V3":   # identity as offset, terms = intercept, (slope - 1), design: ridge shrinks to identity
        return np.c_[one, z, D], z
    raise ValueError(variant)


def nll_rows(p, v, n):
    p = np.clip(p, DT.EPS, 1 - DT.EPS)
    return -(v * np.log(p) + (n - v) * np.log1p(-p))


def predict_oof(d, pred, with_d, variant):
    if variant in ("V1", "V4") and not with_d:
        return d[pred].to_numpy(), {}
    out = np.full(len(d), np.nan)
    chosen = []
    groups = [("all", np.arange(len(d)))] if variant in ("V2", "V4") else list(d.groupby("type_id").indices.items())
    for _, idx in groups:
        s = d.iloc[idx]
        X, off = parts(s, pred, with_d, variant)
        v, n, f = s.v.to_numpy(float), s.n.to_numpy(float), s.fold.to_numpy()
        for k in np.unique(f):
            tr, te = f != k, f == k
            lam = 0.0
            if variant == "V3":   # inner CV over the training folds
                inner = [j for j in np.unique(f[tr])]
                best = None
                for L in GRID:
                    tot = 0.0
                    for j in inner:
                        a, b = tr & (f != j), f == j
                        beta = fit(X[a], v[a], n[a], off[a], L)
                        tot += nll_rows(1 / (1 + np.exp(-np.clip(off[b] + X[b] @ beta, -30, 30))), v[b], n[b]).sum()
                    if best is None or tot < best[0]:
                        best = (tot, L)
                lam = best[1]
                chosen.append(lam)
            beta = fit(X[tr], v[tr], n[tr], off[tr], lam)
            out[idx[te]] = 1 / (1 + np.exp(-np.clip(off[te] + X[te] @ beta, -30, 30)))
    assert np.isfinite(out).all()
    return out, ({"lambda_counts": pd.Series(chosen).value_counts().sort_index().to_dict()} if chosen else {})


def run():
    from .common import GENS
    from .paths import EVAL_DIR, SPLIT
    assert SPLIT == "train", "TRAIN only"
    T = EVAL_DIR / "tables"
    rows, sel, extra = [], [], {}
    for gen in GENS:
        d = DT.load(gen)
        R = DT.Resampler(d.group_id.unique())
        rawL = {p: DT.nll_pool_k(d, d[p].to_numpy(), R) for p in ("B2", "H2")}
        for var in ("V0", "V1", "V2", "V3", "V4"):
            t0 = time.time()
            P, info = {}, {}
            for name, (base, wd) in {"B2c": ("B2", False), "H2c": ("H2", False), "B2+D": ("B2", True), "H2+D": ("H2", True)}.items():
                P[name], info[name] = predict_oof(d, base, wd, var)
            L = {k: DT.nll_pool_k(d, p, R) for k, p in P.items()}
            L.update(rawL)
            m = {k: float(x.mean()) for k, x in L.items()}
            ok_a = m["B2c"] <= m["B2"] + TOL and m["H2c"] <= m["H2"] + TOL
            ok_b = m["B2+D"] <= m["B2c"] + TOL and m["H2+D"] <= m["H2c"] + TOL
            sel.append({"generator": gen, "variant": var, **{f"nll_{k}": v for k, v in m.items()},
                        "recal_ok": ok_a, "design_ok": ok_b,
                        "mean_nll_stacked": np.mean([m[k] for k in ("B2c", "H2c", "B2+D", "H2+D")])})
            mean = lambda x: (lambda W: (W @ x) / W.sum(1))
            den = float((L["B2c"] - L["H2c"]).mean())

            def share(W):
                num, dd = W @ (L["B2+D"] - L["H2+D"]), W @ (L["B2c"] - L["H2c"])
                with np.errstate(invalid="ignore", divide="ignore"):
                    return np.where(dd > 0, 1 - num / dd, np.nan)

            for stat, r in (("D4: B2+D - H2c", DT.run_stat(mean(L["B2+D"] - L["H2c"]), R, True)),
                            ("B2+D - H2+D", DT.run_stat(mean(L["B2+D"] - L["H2+D"]), R, True)),
                            ("B2c - H2c", DT.run_stat(mean(L["B2c"] - L["H2c"]), R, True)),
                            ("D6: overlap share", DT.run_stat(share, R, True, defined_fn=lambda _: den > 0))):
                rows.append({"generator": gen, "variant": var, "stat": stat, **r})
            if any(info.values()):
                extra[f"{gen}:{var}"] = info
            print(gen, var, round(time.time() - t0), "s", flush=True)
    S = pd.DataFrame(sel)
    S.to_csv(T / "dtest_stacking_selection_train.csv", index=False)
    pd.DataFrame(rows).to_csv(T / "dtest_stacking_variants_train.csv", index=False)
    (T / "dtest_stacking_meta_train.json").write_text(json.dumps({"rule": __doc__.split("Variants")[0], "extra": extra}, indent=1, default=str))
    return S


if __name__ == "__main__":
    S = run()
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(S.round(4))
