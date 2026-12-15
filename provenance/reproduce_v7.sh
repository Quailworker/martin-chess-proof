#!/usr/bin/env bash
# Rebuild the engine at commit 357b45a (v7 features, new weights = 0) and re-run the v7 Texel tune on the public
# Zurichess data. --l2 0: the original run used no L2 pull (today's default is 1e-7) (found by provenance/probe_settings.py).
# tune.py has no randomness (full-batch Adam, fixed held-out split), so the result must equal
# data_tune/weights_v7.json, which is what engine/src/params.rs on master (v9) contains.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
W=$ROOT/provenance/repro/work
rm -rf "$W"; mkdir -p "$W/tools"
git -C "$ROOT/engine" worktree add --detach "$W/engine" 357b45a
trap 'git -C "$ROOT/engine" worktree remove --force "$W/engine"' EXIT
(cd "$W/engine" && "${CARGO:-$HOME/.cargo/bin/cargo}" build --release -q)
cp "$ROOT/tools/tune.py" "$W/tools/"
sed 's/^N_PARAMS = .*/N_PARAMS = 528/' "$ROOT/tools/gen_params.py" > "$W/tools/gen_params.py"
"$ROOT/.venv/bin/python" "$W/tools/tune.py" "$ROOT/data_tune/zurichess.txt" --iters 2000 --l2 0 \
    --out "$ROOT/provenance/repro/weights_v7_repro.json"
"$ROOT/.venv/bin/python" - "$ROOT" <<'PY'
import json, sys
r = sys.argv[1]
a = json.load(open(f"{r}/provenance/repro/weights_v7_repro.json"))
b = json.load(open(f"{r}/data_tune/weights_v7.json"))
same = a["mg"] == b["mg"] and a["eg"] == b["eg"]
diff = sum(x != y for x, y in zip(a["mg"] + a["eg"], b["mg"] + b["eg"]))
print(f"REPRODUCED: {'IDENTICAL' if same else 'DIFFERENT'} weights ({diff} of {len(a['mg']) * 2} differ)")
PY
