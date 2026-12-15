#!/usr/bin/env bash
# Martin: originality checks. Run from the repo root:  ./verify.sh          (quick checks, about 2 minutes)
#                                                       ./verify.sh --tune   (also re-runs the hand-eval tune, ~10 min)
# Needs: bash, git, g++ (C++20), python3. Check 4 also needs PyTorch (CPU is fine); check 6 needs numpy + scipy.
set -uo pipefail
cd "$(dirname "$0")"
ROOT=$(pwd); W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
PASS=0; FAIL=0; SKIP=0
ok()   { echo "  PASS  $*"; PASS=$((PASS+1)); }
bad()  { echo "  FAIL  $*"; FAIL=$((FAIL+1)); }
skip() { echo "  SKIP  $*"; SKIP=$((SKIP+1)); }
same() { cmp -s "$1" "$2"; }

echo "1. Provenance ledger: hash chain intact (no entry edited, deleted or reordered)"
if python3 tools/prov.py verify > "$W/verify.txt" 2>&1; then ok "$(tail -1 "$W/verify.txt")"; else bad "see: python3 tools/prov.py verify"; fi

echo "2. The uploaded file builds with the tournament's compiler flags and plays"
if g++ -std=c++20 -O2 submission/backup/joseph.cpp -o "$W/martin" 2> "$W/gcc.txt"; then
    out=$(printf 'uci\nisready\nposition startpos\ngo wtime 10000 btime 10000 winc 100 binc 100\n' | timeout 5 "$W/martin" 2>/dev/null)
    if grep -q '^id name Martin' <<<"$out" && grep -q '^bestmove [a-h][1-8][a-h][1-8]' <<<"$out"; then
        ok "id name Martin, $(grep '^bestmove' <<<"$out" | head -1), $(stat -c %s submission/backup/joseph.cpp) bytes (limit 65,536)"
    else bad "engine did not answer uci/go"; fi
else bad "compile failed: $(head -3 "$W/gcc.txt")"; fi

echo "3. Upload #2 (Martin) = upload #1 + the SPSA-tuned search settings + the name, nothing else"
sed -e 's/int RFP = 90, FUT = 120, LMPB = 3, SEEM = 100, NMPB = 3, NMPD = 6, LMRB = 75, LMRD = 225, ASPW = 30, SEM = 20,/int RFP = 94, FUT = 120, LMPB = 3, SEEM = 102, NMPB = 2, NMPD = 6, LMRB = 82, LMRD = 197, ASPW = 25, SEM = 20,/' \
    -e 's/    TMDIV = 30, TMINC = 75, TMSOFT = 50, TMHARD = 3, STUP = 160, STD4 = 50, STD2 = 75;/    TMDIV = 18, TMINC = 80, TMSOFT = 53, TMHARD = 3, STUP = 164, STD4 = 55, STD2 = 75;/' \
    -e 's/id name QuailChess/id name Martin/' submission/joseph.cpp.bak > "$W/u2.cpp"
if same "$W/u2.cpp" submission/backup/joseph.cpp; then ok "byte-identical"; else bad "differs"; fi
tail -1 provenance/repro/spsa_anna_nnue/spsa_anna_nnue.log | cut -c1-200 | sed 's/^/        SPSA log, last line: /'

echo "4. Upload #1 = the engine source in git (branch 'mirror') + the trained network netM.pt, exported"
git clone -q history/cpp_nnue.bundle "$W/cpp_nnue" 2>/dev/null
if ! python3 -c 'import torch' 2>/dev/null; then skip "PyTorch not installed (pip install torch)"
elif git -C "$W/cpp_nnue" show origin/mirror:quail.cpp > "$W/tmpl.cpp" 2>/dev/null; then
    (cd cpp_nnue && python3 nnue/export.py nets/netM.pt --cpp "$W/tmpl.cpp" > /dev/null && python3 nnue/make_submission.py "$W/tmpl.cpp" "$W/u1.cpp" > /dev/null) 2>/dev/null
    if same "$W/u1.cpp" submission/joseph.cpp.bak; then ok "byte-identical (git commit $(git -C "$W/cpp_nnue" rev-parse --short origin/mirror) + netM.pt)"; else bad "differs"; fi
else bad "could not read branch mirror from history/cpp_nnue.bundle"; fi

if [[ " $* " != *" --skip-data "* ]]; then echo "5. Training data regenerates from its seed (generator binary that ran on Monash M3, seed 1001, 60 s)"
want=$(python3 - <<'PY'
import json
for l in open('provenance/ledger.jsonl'):
    e = json.loads(l)
    if 'm3/nnue/quail_gen' in (e.get('files') or {}): print(e['files']['m3/nnue/quail_gen']['sha256']); break
PY
)
if [ "$(sha256sum m3/nnue/quail_gen | cut -d' ' -f1)" != "$want" ]; then bad "m3/nnue/quail_gen hash differs from the ledger"
else
    chmod +x m3/nnue/quail_gen
    (cd "$W" && printf "gendata gd.txt 1000000 5000 1001\nquit\n" | timeout 60s "$ROOT/m3/nnue/quail_gen" > /dev/null 2>&1)
    n=$(wc -l < "$W/gd.txt"); n=$((n > 23464 ? 23464 : n)); n=$((n - 1))
    if [ "$n" -gt 1000 ] && cmp -s <(head -n "$n" "$W/gd.txt") <(head -n "$n" provenance/repro/regen_seed1001_23464.txt); then
        ok "first $n positions identical to provenance/repro/regen_seed1001_23464.txt (= lines 12,044,047+ of the M3 run's output)"
    else bad "regenerated positions differ ($n compared)"; fi
fi
fi

if [[ " $* " == *" --tune "* ]]; then
    echo "6. Hand-written eval weights re-tuned from the public Zurichess data, starting from plain material values"
    mkdir -p data_tune/zurichess
    [ -f data_tune/zurichess/quiet-labeled.v7.epd.gz ] || curl -sSL -o data_tune/zurichess/quiet-labeled.v7.epd.gz \
        https://bitbucket.org/zurichess/tuner/downloads/quiet-labeled.v7.epd.gz
    if [ "$(sha256sum data_tune/zurichess/quiet-labeled.v7.epd.gz | cut -d' ' -f1)" != 174a3d090e3cd5e29f4b312b19ae0d7876dd66e3c7aeb621a00eb5f594336667 ]; then
        bad "downloaded Zurichess file has a different hash"
    else
        gunzip -kf data_tune/zurichess/quiet-labeled.v7.epd.gz
        python3 tools/zurichess_to_txt.py data_tune/zurichess/quiet-labeled.v7.epd data_tune/zurichess.txt
        python3 tools/tune.py data_tune/zurichess.txt --start data_tune/weights_scratch_start.json --K 1.5 --l2 0 \
            --freeze 528-549 --iters 5000 --out "$W/scratch.json" > "$W/tune.txt" 2>&1
        if python3 -c "import json,sys;a,b=(json.load(open(p)) for p in sys.argv[1:]);sys.exit(not(a['mg']==b['mg'] and a['eg']==b['eg']))" "$W/scratch.json" data_tune/weights_scratch.json
        then ok "identical to data_tune/weights_scratch.json (its first 528 numbers are the eval inside the M3 data generator)"
        else cp "$W/tune.txt" tune_failed.log; bad "weights differ or tune failed (log: tune_failed.log)"; fi
    fi
fi

echo; echo "passed $PASS, failed $FAIL, skipped $SKIP"
[ "$FAIL" -eq 0 ]
