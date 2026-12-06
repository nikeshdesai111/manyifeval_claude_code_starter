"""Other-model hidden-state predictors for the held-out comparison (PRESPEC_other_model). Two phases:
  fit    TRAINING POOLS ONLY: XH2_<src> (structure + <src> model's hidden state at its selected layer + instruction
         embedding) and XH2T_<src> (the same plus the existing structure table), fitted once on all 50 training pools to
         the TARGET model's violations with the target's selected H2 penalties (recorded recipe, no tuning). Heads saved
         under pilots/behaviour_factors/refits/models/<target>/.
  apply  held-out pools, only under the hashed specification (bf_guard, PRESPEC_other_model): saved heads applied to the
         22 held-out pools with <src>'s held-out hidden states for the same prompts.
  PYTHONPATH=src MIFE_V2_HESS=mps .venv/bin/python pilots/behaviour_factors/bf_xfit_test.py fit|apply <target> <name> [name ...]
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "results_page_v2"))
GENS = ("llama", "gemma2b", "gemma9b")


def specs(model):
    import explain_fit as EF
    from mife.k10paper import cv
    sel = {g: EF.selected(g) for g in GENS}
    st = EF.parse(sel[model]["H2"]["setting"])
    out = {}
    for src in GENS:
        if src != model:
            blk = f"X{src}:H{sel[src]['H2']['hidden_row']}"
            out[f"XH2_{src}"] = (cv.Spec(f"XH2_{src}", ((blk, "P"), ("ER", "R"), ("S", "S"))), st, src, sel[src]["H2"]["hidden_row"])
            out[f"XH2T_{src}"] = (cv.Spec(f"XH2T_{src}", ((blk, "P"), ("ER", "R"), ("S", "S"), ("T", "S"))), st, src, sel[src]["H2"]["hidden_row"])
    return out


def fit(model, names):
    import explain_fit as EF
    from mife.k10paper import cv
    from mife.probing.v2 import ridge
    cv.Data = EF.XData
    E = cv.Engine(model, 1)
    S = specs(model)
    mdir = HERE / "refits" / "models" / model; mdir.mkdir(parents=True, exist_ok=True)
    for name in names:
        if (mdir / f"{name}.npz").exists():
            print(model, name, "exists", flush=True); continue
        spec, st, src, row = S[name]
        blocks = [b for b, _ in spec.blocks]; widths = E.D.widths(blocks)
        t0, nconv, save = time.time(), [], {}
        for t in E.units():
            fr, _ = E.rows("final", t)
            if E.fallback[("final", t)][0]:
                _, v, n = E.fallback[("final", t)]; save[f"{t}__p"] = (v + 0.5) / (n + 1); continue
            Xf, _, mu, sd, weff, bases = E.prepare(blocks, widths, fr, np.zeros(0, int), ("final", t))
            h = ridge.fit(Xf, E.D.v[fr], E.D.n[fr], E.lam_vector(spec, st, weff), mu, sd)
            del Xf
            w, c = [], 0
            for V, we in zip(bases, weff):
                a = h.w[c:c + we]; w.append(a if V is None else V @ a); c += we
            if not h.converged: nconv.append(t)
            save.update({f"{t}__mean": mu, f"{t}__scale": sd, f"{t}__w": np.concatenate(w), f"{t}__b": h.b})
        np.savez(mdir / f"{name}.npz", **{k: np.asarray(v) for k, v in save.items()})
        (mdir / f"{name}.json").write_text(json.dumps({"model": model, "spec": name, "source_model": src, "source_row": row, "blocks": [list(b) for b in spec.blocks],
                                                       "setting": st, "n_fitting_groups": 50, "not_converged": nconv, "wall_s": round(time.time() - t0, 1)}))
        print(model, name, "fitted; not converged:", nconv, "wall_s", round(time.time() - t0, 1), flush=True)
        E.D.drop(keep={"S", "T", "ER"})


def apply(model, names):
    import bf_guard2
    bf_guard2.require_named("test", "PRESPEC_other_model")
    import explain_fit as EF
    from mife.k10paper import predict
    from mife.k10paper import features as F
    from mife.probing.v2 import ridge
    B = predict.TestBlocks(model)
    Ttest = None
    types = B.PR["type_id"].values
    mdir, pdir = HERE / "refits" / "models" / model, HERE / "refits" / "predictions_test" / model
    pdir.mkdir(parents=True, exist_ok=True)
    for name in names:
        meta = json.loads((mdir / f"{name}.json").read_text()); blocks = [b for b, _ in meta["blocks"]]
        Hs = np.load(F.d(meta["source_model"], "test") / f"H{meta['source_row']}.npy", mmap_mode="r")
        assert Hs.shape[0] == len(B.P)   # the held-out prompts are identical in text and order for every model
        if "T" in blocks and Ttest is None:
            Ttest = np.asarray(EF.build_T("test")); assert Ttest.shape[0] == len(B.PR)
        def rows_of(bl, r):
            if bl.startswith("X"): return np.asarray(Hs[B.pix[r]], dtype=np.float64)
            if bl == "T": return np.asarray(Ttest[r], dtype=np.float64)
            return B.rows(bl, r)
        z = np.load(mdir / f"{name}.npz")
        p = np.full(len(B.PR), np.nan)
        for t in np.unique(types):
            rows = np.nonzero(types == t)[0]
            if f"{t}__p" in z:
                p[rows] = float(z[f"{t}__p"]); continue
            mu, sd, w, b = z[f"{t}__mean"], z[f"{t}__scale"], z[f"{t}__w"], float(z[f"{t}__b"])
            for s in range(0, len(rows), predict.CH):
                r = rows[s:s + predict.CH]
                p[r] = ridge.expit(((np.concatenate([rows_of(bl, r) for bl in blocks], 1) - mu) / sd) @ w + b)
        assert np.isfinite(p).all()
        df = B.PR[["prompt_id", "position", "rule_id", "type_id"]].copy(); df["selected"] = p
        df.to_parquet(pdir / f"{name}.parquet")
        print(model, name, "applied", flush=True)


if __name__ == "__main__":
    {"fit": fit, "apply": apply}[sys.argv[1]](sys.argv[2], sys.argv[3:])
