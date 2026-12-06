"""EXPLORATORY diagnostic (2026-12-06): the Gemma-9B quotation head of the all-training H2+O fit that reached the
solver's iteration cap. Same objective, penalties, features and standardisation as the frozen-recipe fit; only the
numerical optimisation is continued (exact float64 Hessian, higher iteration cap, warm start from the saved solution).
Nothing frozen is overwritten: outputs go to pilots/behaviour_factors/diag/.
  PYTHONPATH=src:pilots/behaviour_factors python pilots/behaviour_factors/bf_diag_head.py <model> <spec> <type> [continue]
"""
import json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
import bf_refit as BR
from mife.k10paper import cv
from mife.probing.v2 import ridge
OUT = HERE / "diag"; OUT.mkdir(exist_ok=True)


def main(model, name, t, cont):
    cv.Data = BR.BData
    E = cv.Engine(model, 1)
    S = dict(BR.specs_for(model))
    sel = BR.EF.selected(model)
    S["H2"] = (cv.Spec("H2", ((f"H{sel['H2']['hidden_row']}", "P"), ("ER", "R"), ("S", "S"))), BR.EF.parse(sel["H2"]["setting"]))
    spec, st = S[name]
    blocks = [b for b, _ in spec.blocks]; widths = E.D.widths(blocks)
    fit, _ = E.rows("final", t)
    Xf, _, mu, sd, weff, bases = E.prepare(blocks, widths, fit, np.zeros(0, int), ("final", t))
    lam = E.lam_vector(spec, st, weff)
    v, n = E.D.v[fit], E.D.n[fit]
    f = (HERE / "refits" / "models" / model / f"{name}.npz") if name != "H2" else (cv.RESULTS_V2 / "models" / model / "obj1" / "H2.npz")
    z = np.load(f)
    w, b = z[f"{t}__w"], float(z[f"{t}__b"])
    x, c = [], 0
    for V, wd in zip(bases, widths):          # saved coefficients -> the solver's coordinates
        a = w[c:c + wd]; x.append(a if V is None else V.T @ a); c += wd
    x = np.r_[np.concatenate(x), b]
    N = float(n.sum()); lam_n = lam / N; w_, y_ = n / N, v / N

    def state(x):
        zz = Xf @ x[:-1] + x[-1]
        p = ridge.expit(zz)
        loss = float((w_ * ridge.softplus(zz)).sum() - (y_ * zz).sum() + 0.5 * (lam_n * x[:-1] ** 2).sum())
        r = w_ * p - y_
        g = np.r_[Xf.T @ r + lam_n * x[:-1], r.sum()]
        return loss, float(np.abs(g).max()), p
    l0, g0, p0 = state(x)
    o = {"model": model, "spec": name, "type": t, "rows": int(len(fit)), "columns": int(Xf.shape[1]), "widths_effective": [int(a) for a in weff],
         "objective_saved": l0, "max_abs_gradient_saved": g0, "gtol": ridge.NEWTON_GTOL,
         "coef_norm": float(np.linalg.norm(x[:-1])), "pred_min": float(p0.min()), "pred_max": float(p0.max()), "pred_mean": float(p0.mean()),
         "min_scale": float(sd.min()), "n_scale_one_constant": int((sd == 1.0).sum())}
    if name.endswith("+O"):
        o["coef_norm_O_block"] = float(np.linalg.norm(x[-31:-1])); o["coef_maxabs_O_block"] = float(np.abs(x[-31:-1]).max())
    if cont:
        ridge.MAX_NEWTON = 400
        t0 = time.time()
        h = ridge.fit(Xf, v, n, lam, mu, sd, init=x, gram=lambda s: ridge._gram64(Xf, s))
        x1 = np.r_[h.w, h.b]
        l1, g1, p1 = state(x1)
        o.update({"continued_converged": bool(h.converged), "continued_n_iter_code": int(h.n_iter), "continued_wall_s": round(time.time() - t0, 1),
                  "objective_continued": l1, "objective_decrease": l0 - l1, "max_abs_gradient_continued": g1,
                  "coef_change_norm": float(np.linalg.norm(x1 - x)), "coef_change_rel": float(np.linalg.norm(x1 - x) / np.linalg.norm(x)),
                  "train_pred_max_abs_change": float(np.abs(p1 - p0).max()), "train_pred_rms_change": float(np.sqrt(((p1 - p0) ** 2).mean()))})
        wout, c = [], 0
        for V, we in zip(bases, weff):
            a = h.w[c:c + we]; wout.append(a if V is None else V @ a); c += we
        np.savez(OUT / f"head_{model}_{name}_{t.replace(':', '_')}_continued.npz", mean=mu, scale=sd, w=np.concatenate(wout), b=h.b)
    (OUT / f"head_{model}_{name}_{t.replace(':', '_')}.json").write_text(json.dumps(o, indent=1))
    print(json.dumps(o), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], len(sys.argv) > 4)
