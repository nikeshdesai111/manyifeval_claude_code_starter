#!/usr/bin/env bash
# K10 TEST scoring (Nicky, project thread 2026-11-29 16:22 UTC) under K10_TEST_PRESPEC.md and, for the third generator,
# K10_TEST_PRESPEC_ADDENDUM_gemma9b.md. Stage 1 after llama freezes: verify hashes, predict gemma2b + llama, ev.run_all on
# both. Stage 2 after the gemma9b TEST features: verify the addendum, predict gemma9b, ev.run_all on all three.
cd /Users/nickydesai/Documents/manyifeval_claude_code_starter || exit 1
D=pilots/high_k/data; A=$D/alerts.log; L=$D/test_scoring.log; PY=.venv/bin/python; P=results/k10_paper/prespec
fail() { echo "$(date '+%F %T') ALERT TEST scoring: $1" >> $A; echo "FAIL $1" >> $L; exit 1; }
sha_ok() { [ "$(shasum -a 256 $P/$1.md | cut -d' ' -f1)" = "$(head -1 $P/$1.sha256 | cut -d' ' -f1)" ]; }
until [ -f results/k10_paper/v2/models/llama/obj1/HASHES.json ] && grep -q "llama: DONE" $D/k10fit.log; do sleep 300; done
echo "=== $(date '+%F %T') stage 1 start" >> $L
[ "$(shasum -a 256 $P/K10_TEST_PRESPEC.md | cut -d' ' -f1)" = a42cbbd99205eb2e74324b4821befc67f4d911aff7b6de50f026b793f54eeb74 ] || fail "prespec sha256 mismatch"
$PY - >> $L 2>&1 <<'PY' || fail "frozen model hash check failed (see test_scoring.log)"
import hashlib, json, pathlib, sys
ok = True
for m in ("llama", "gemma2b", "gemma9b"):
    d = pathlib.Path(f"results/k10_paper/v2/models/{m}/obj1"); h = json.loads((d / "HASHES.json").read_text())
    files = {k: v for k, v in h.items() if k.endswith(".npz")}
    bad = [k for k, v in files.items() if hashlib.sha256((d / k).read_bytes()).hexdigest() != v]
    print(m, "frozen npz", len(files), "hash mismatches", bad); ok &= (not bad) and len(files) > 0
sys.exit(0 if ok else 1)
PY
echo "$(date '+%F %T') TEST scoring stage 1 started: prespec + 3 frozen-model hash sets verified; predicting gemma2b, llama" >> $A
have_preds() { [ "$(ls results/k10_paper/test/predictions/$1/obj1/*.parquet 2>/dev/null | wc -l)" -ge 10 ]; }
for m in gemma2b llama; do have_preds $m && { echo "predict $m: already present, reused" >> $L; continue; }; S=$(date +%s); PYTHONPATH=src $PY -m mife.k10paper.predict $m >> $L 2>&1 || fail "predict $m failed"; echo "predict $m $(( $(date +%s)-S ))s" >> $L; done
S=$(date +%s); MIFE_K10_SPLIT=test MIFE_K10_GENS=llama,gemma2b PYTHONPATH=src $PY -m mife.k10paper.ev.run_all >> $L 2>&1 || fail "ev.run_all (llama, gemma2b) failed"
echo "ev_stage1_s $(( $(date +%s)-S ))" >> $L
echo "$(date '+%F %T') DONE TEST scoring stage 1 (llama, gemma2b) -> results/k10_paper/test/tables" >> $A
until [ -f results/k10_paper/logs/features_test_gemma9b.done ]; do grep -q "gemma9b TEST .* FAILED" $A && fail "gemma9b TEST features failed"; sleep 300; done
echo "=== $(date '+%F %T') stage 2 start" >> $L
sha_ok K10_TEST_PRESPEC_ADDENDUM_gemma9b || fail "gemma9b addendum sha256 mismatch"
S=$(date +%s); have_preds gemma9b || PYTHONPATH=src $PY -m mife.k10paper.predict gemma9b >> $L 2>&1 || fail "predict gemma9b failed"; echo "predict gemma9b $(( $(date +%s)-S ))s" >> $L
S=$(date +%s); MIFE_K10_SPLIT=test MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src $PY -m mife.k10paper.ev.run_all >> $L 2>&1 || fail "ev.run_all (all three) failed"
echo "ev_stage2_s $(( $(date +%s)-S ))" >> $L
echo "$(date '+%F %T') DONE TEST scoring (llama, gemma2b, gemma9b) -> results/k10_paper/test/tables" >> $A
