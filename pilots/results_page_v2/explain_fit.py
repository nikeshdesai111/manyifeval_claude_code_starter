"""E1 and E3 refits of PRESPEC_explain_gain (DRAFT; TRAIN out-of-fold only until the spec is frozen).

New predictors, each fitted per TRAIN fold with the recorded K10 recipe and NO tuning:
  T          S + T                      type-level table (structure penalty for both blocks)
  B2+T       S + T + EP + ER            B2's selected penalties
  H2+T       S + T + H(own, selected layer) + ER     H2's selected penalties
  XH2_<src>  S + H(<src> model, its selected layer) + ER    the TARGET's H2 penalties
Check: REF_structure is refitted through the same path and must reproduce the saved out-of-fold predictions.

Run one model at a time (one MPS job at a time):
  PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_fit.py <model> [spec ...]
Writes results/k10_paper/explain/predictions/<model>/<spec>.parquet (prompt_id, position, rule_id, fold, selected) and
its point cache under results/k10_paper/explain/cv/. The frozen results/k10_paper/v2 tree is read, never written.
Nothing is extracted: the T block is computed from the prompt manifest; hidden states come from the existing caches.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from mife.k10paper import cv, kdata
from mife.k10paper import features as F
from mife.k10paper.paths import OUT

EXPL = OUT / "explain"
CACHE = EXPL / "cache"
GENS = ("llama", "gemma2b", "gemma9b")
K_MAX = 10


# ------------------------------------------------------------------------------------------------ T block
def t_columns() -> list[str]:
    c = [f"slot{s}_of_k{k}" for k in range(1, K_MAX + 1) for s in range(1, k + 1)]
    c += ["is_first", "is_last"]
    c += [f"last_type:{t}" for t in F.TYPES]
    c += [f"prev_type:{t}" for t in F.TYPES] + [f"next_type:{t}" for t in F.TYPES]
    c += [f"before:{t}" for t in F.TYPES] + [f"after:{t}" for t in F.TYPES]
    return c


def build_T(split: str = "train") -> np.ndarray:
    """Rows = kdata.prompt_rules(split). Type-level design terms only (no exact-instruction or task identifiers)."""
    f = CACHE / f"T_{split}.npy"
    cols = t_columns()
    if f.exists():
        a = np.load(f, mmap_mode="r")
        assert a.shape[1] == len(cols)
        return a
    PR = kdata.prompt_rules(split)[["prompt_id", "position", "k", "type_id"]].reset_index(drop=True)
    P = kdata.prompts(split)[["prompt_id", "ordered_type_ids"]]
    ot = dict(zip(P.prompt_id, P.ordered_type_ids))
    ci = {c: i for i, c in enumerate(cols)}
    tix = {t: i for i, t in enumerate(F.TYPES)}
    base = {n: ci[f"{n}:{F.TYPES[0]}"] for n in ("last_type", "prev_type", "next_type", "before", "after")}
    slot0 = {}
    for k in range(1, K_MAX + 1):
        slot0[k] = ci[f"slot1_of_k{k}"]
    T = np.zeros((len(PR), len(cols)), dtype=np.float32)
    pid, pos, kk = PR.prompt_id.values, PR.position.values, PR.k.values
    for r in range(len(PR)):
        types = ot[pid[r]]
        k, s = int(kk[r]), int(pos[r])
        assert len(types) == k and types[s - 1] == PR.type_id.values[r] if r < 1000 else True
        T[r, slot0[k] + s - 1] = 1
        T[r, ci["is_first"]] = s == 1
        T[r, ci["is_last"]] = s == k
        T[r, base["last_type"] + tix[types[-1]]] = 1
        if s > 1:
            T[r, base["prev_type"] + tix[types[s - 2]]] = 1
        if s < k:
            T[r, base["next_type"] + tix[types[s]]] = 1
        for j, t in enumerate(types):
            if j < s - 1:
                T[r, base["before"] + tix[t]] = 1
            elif j > s - 1:
                T[r, base["after"] + tix[t]] = 1
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(f, T)
    (CACHE / f"T_{split}.columns.json").write_text(json.dumps(cols))
    return np.load(f, mmap_mode="r")


# ------------------------------------------------------------------------------------------------ data
class XData(cv.Data):
    """cv.Data plus the T block (rule-row aligned) and another model's hidden state ("X<src>:H<row>")."""

    def _prompt_block(self, name: str) -> np.ndarray:
        if name in self._b:
            return self._b[name]
        if name == "T":
            a = build_T("train")
            assert a.shape[0] == len(self.v)
        elif name.startswith("X") and ":" in name:
            src, blk = name[1:].split(":")
            a = F.load_model_block(src, blk)
        else:
            return super()._prompt_block(name)
        self._b[name] = a
        return a

    def block_rows(self, b: str, rows: np.ndarray, out=None) -> np.ndarray:
        if b == "T":
            x = self._prompt_block(b)[rows]
            if out is None:
                return np.asarray(x, dtype=np.float64)
            out[...] = x
            return out
        return super().block_rows(b, rows, out)


def selected(model: str) -> dict:
    return json.loads((cv.RESULTS_V2 / "cv" / model / "obj1" / "selection.json").read_text())["selected"]


def parse(setting: str) -> dict:
    return {} if setting == "none" else {k: float(v) for k, v in (kv.split("=") for kv in setting.split(","))}


def specs_for(model: str) -> dict:
    sel = {g: selected(g) for g in GENS}
    row = sel[model]["H2"]["hidden_row"]
    out = {
        "REF_check": (cv.Spec("REF_check", (("S", "S"),)), {}),
        "T": (cv.Spec("T", (("S", "S"), ("T", "S"))), {}),
        "B2+T": (cv.Spec("B2+T", (("EP", "P"), ("ER", "R"), ("S", "S"), ("T", "S"))), parse(sel[model]["B2"]["setting"])),
        "H2+T": (cv.Spec("H2+T", ((f"H{row}", "P"), ("ER", "R"), ("S", "S"), ("T", "S"))), parse(sel[model]["H2"]["setting"])),
    }
    for src in GENS:
        if src != model:
            srow = sel[src]["H2"]["hidden_row"]
            out[f"XH2_{src}"] = (cv.Spec(f"XH2_{src}", ((f"X{src}:H{srow}", "P"), ("ER", "R"), ("S", "S"))),
                                 parse(sel[model]["H2"]["setting"]))
    return out


def main(model: str, names: list[str]):
    cv.Data = XData  # the engine builds its data through this name
    E = cv.Engine(model, 1)
    E.root = EXPL / "cv" / model / "obj1"
    E.root.mkdir(parents=True, exist_ok=True)
    S = specs_for(model)
    out = EXPL / "predictions" / model
    out.mkdir(parents=True, exist_ok=True)
    for name in names or list(S):
        spec, st = S[name]
        if (out / f"{name}.parquet").exists():
            print(model, name, "exists", flush=True)
            continue
        t0 = time.time()
        E.evaluate(spec, [st])
        p = E.oof(spec, st)
        df = E.D.U[["prompt_id", "position", "rule_id", "type_id"]].copy()
        df["fold"] = E.D.fold
        df["selected"] = p
        loss = E.score(p)
        if name == "REF_check":
            ref = pd.read_parquet(cv.RESULTS_V2 / "predictions" / model / "obj1" / "REF_structure.parquet",
                                  columns=["prompt_id", "position", "rule_id", "selected"])
            m = df.merge(ref, on=["prompt_id", "position", "rule_id"], validate="one_to_one", suffixes=("", "_saved"))
            dmax = float(np.abs(m.selected - m.selected_saved).max())
            print(model, "REF_check max |diff| vs saved OOF:", dmax, flush=True)
            assert len(m) == len(df) and dmax < 1e-6, "the refit path does not reproduce the saved structure-only OOF"
        df.to_parquet(out / f"{name}.parquet")
        (out / f"{name}.json").write_text(json.dumps({"model": model, "spec": name, "blocks": spec.blocks, "setting": st,
                                                      "oof_loss": loss, "wall_s": round(time.time() - t0, 1),
                                                      "prespec": "PRESPEC_explain_gain_DRAFT.md (TRAIN development)"}))
        print(model, name, "loss", round(loss, 5), "wall_s", round(time.time() - t0, 1), flush=True)
        E.D.drop(keep={"S", "T", "ER", "EP"})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
