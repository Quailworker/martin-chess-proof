"""Texel tuning of the full eval's weights (engine/src/params.rs).

Model: eval_white = (X @ mg * phase + X @ eg * (24 - phase)) / 24,
       P(white wins) = 1 / (1 + 10^(-K * eval / 400)),
       minimise mean squared error against game results (1 / 0.5 / 0).
Optimiser: Adam, full batch, starting from the current weights. 10% of positions held out.

Usage: python tune.py data_tune/selfplay_v3.txt --out data_tune/weights_v4.json [--iters 3000]
Then:  python gen_params.py data_tune/weights_v4.json && cargo build --release
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from gen_params import N_PARAMS  # noqa: E402

ENGINE = ROOT / "engine/target/release/engine"


def load(path, max_rows=None):
    fens, ys, seen = [], [], set()
    with open(path) as f:
        for line in f:
            if "|" not in line:
                continue
            fen, r = line.rsplit("|", 1)
            fen = fen.strip()
            key = " ".join(fen.split()[:4])
            if key in seen:
                continue
            seen.add(key)
            fens.append(fen)
            ys.append(float(r))
            if max_rows and len(fens) >= max_rows:
                break
    return fens, np.array(ys, dtype=np.float64)


def featurize(fens, tmpdir):
    inp, outp = tmpdir / "tune_in.txt", tmpdir / "tune_out.txt"
    inp.write_text("\n".join(fens) + "\n")
    p = subprocess.run([str(ENGINE)], input=f"featurize {inp} {outp}\nquit\n", text=True, capture_output=True)
    assert "featurized" in p.stdout, p.stdout + p.stderr
    rows, cols, vals, phase = [], [], [], []
    with open(outp) as f:
        for r, line in enumerate(f):
            t = line.split()
            phase.append(int(t[0]))
            for kv in t[1:]:
                i, c = kv.split(":")
                rows.append(r)
                cols.append(int(i))
                vals.append(int(c))
    X = sp.csr_matrix((np.array(vals, dtype=np.float64), (rows, cols)), shape=(len(phase), N_PARAMS))
    return X, np.array(phase, dtype=np.float64)


def current_weights():
    src = (ROOT / "engine/src/params.rs").read_text()

    def grab(name):
        body = src.split(f"pub const {name}: [i32; N_PARAMS] = [")[1].split("];")[0]
        return np.array([int(x) for x in body.replace("\n", " ").split(",") if x.strip()], dtype=np.float64)

    return grab("MG"), grab("EG")


def evals(X, ph, mg, eg):
    return (X @ mg * ph + X @ eg * (24 - ph)) / 24


def mse(e, y, K):
    p = 1 / (1 + 10 ** (-K * e / 400))
    return float(np.mean((p - y) ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1.0)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--pst-only", action="store_true", help="tune only piece-square tables (+values), others fixed at 0")
    ap.add_argument("--start", default=None, help="start from this weights JSON instead of params.rs")
    ap.add_argument("--freeze", default="", help="comma-separated index ranges kept at 0, e.g. 536-544,547")
    ap.add_argument("--K", type=float, default=None, help="fix the scaling constant instead of fitting it")
    ap.add_argument("--l2", type=float, default=1e-7, help="pull towards the starting weights (per cp^2)")
    a = ap.parse_args()

    t0 = time.time()
    fens, y = load(a.data, a.max_rows)
    print(f"{len(fens)} unique positions ({time.time() - t0:.0f}s)", flush=True)
    X, ph = featurize(fens, Path(a.out).parent)
    if a.pst_only:
        keep = np.zeros(N_PARAMS)
        keep[:384] = 1
        X = (X @ sp.diags(keep)).tocsr()
    frozen = []
    for part in filter(None, a.freeze.split(",")):
        lo, _, hi = part.partition("-")
        frozen += list(range(int(lo), int(hi or lo) + 1))
    if frozen:
        keep = np.ones(N_PARAMS)
        keep[frozen] = 0
        X = (X @ sp.diags(keep)).tocsr()
    print(f"features {X.shape}, nnz {X.nnz} ({time.time() - t0:.0f}s)", flush=True)

    # positions of one game are stored contiguously: hold out the last 10% of the file
    # (a split by game, so validation positions never share a game with training ones)
    n_val = len(y) // 10
    tr, val = np.arange(len(y) - n_val), np.arange(len(y) - n_val, len(y))
    Xt, pht, yt = X[tr], ph[tr], y[tr]
    Xv, phv, yv = X[val], ph[val], y[val]

    mg, eg = current_weights()
    if a.start:
        w0 = json.loads(Path(a.start).read_text())
        mg, eg = np.array(w0["mg"], dtype=np.float64), np.array(w0["eg"], dtype=np.float64)
    if a.pst_only:
        mg[384:] = 0
        eg[384:] = 0
    mg[frozen] = 0
    eg[frozen] = 0
    mg0, eg0 = mg.copy(), eg.copy()
    # 1. scaling constant K for the current weights
    e0 = evals(Xt, pht, mg, eg)
    Ks = np.linspace(0.3, 2.5, 45)
    K = a.K if a.K else float(Ks[np.argmin([mse(e0, yt, k) for k in Ks])])
    base_val = mse(evals(Xv, phv, mg, eg), yv, K)
    print(f"K = {K:.3f}  start: train {mse(e0, yt, K):.6f}  val {base_val:.6f}", flush=True)

    # 2. Adam on all weights; king-square/rank-1/8-pawn features that never occur keep their value
    XtT = Xt.T.tocsr()
    m1 = np.zeros((2, N_PARAMS))
    m2 = np.zeros((2, N_PARAMS))
    b1, b2, eps = 0.9, 0.999, 1e-8
    c = np.log(10) * K / 400
    best_val, best = base_val, (mg.copy(), eg.copy())
    for it in range(1, a.iters + 1):
        e = evals(Xt, pht, mg, eg)
        p = 1 / (1 + 10 ** (-K * e / 400))
        g = 2 * (p - yt) * c * p * (1 - p) / len(yt)
        gmg = XtT @ (g * pht / 24)
        geg = XtT @ (g * (24 - pht) / 24)
        G = np.vstack([gmg + 2 * a.l2 * (mg - mg0), geg + 2 * a.l2 * (eg - eg0)])
        m1 = b1 * m1 + (1 - b1) * G
        m2 = b2 * m2 + (1 - b2) * G * G
        step = a.lr * (m1 / (1 - b1 ** it)) / (np.sqrt(m2 / (1 - b2 ** it)) + eps)
        mg -= step[0]
        eg -= step[1]
        if it % 100 == 0 or it == a.iters:
            v = mse(evals(Xv, phv, mg, eg), yv, K)
            print(f"iter {it:5d}  train {mse(e, yt, K):.6f}  val {v:.6f}", flush=True)
            if v < best_val:
                best_val, best = v, (mg.copy(), eg.copy())
    mg, eg = best
    Path(a.out).write_text(json.dumps({"K": K, "val_mse_start": base_val, "val_mse": best_val,
                                       "mg": [round(x) for x in mg], "eg": [round(x) for x in eg]}))
    print(f"saved {a.out}: val mse {base_val:.6f} -> {best_val:.6f}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
