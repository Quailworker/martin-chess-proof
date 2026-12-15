"""Find the tune.py settings the original v7 run used: replay 100 Adam iterations from the v7 start weights for several
(lr, l2) settings on the already-featurized data, and compare with the original log (iter 100: val 0.053009)."""
import subprocess, sys
from pathlib import Path
import numpy as np, scipy.sparse as sp
ROOT = Path(__file__).resolve().parent.parent
N = 528
rows, cols, vals, ph = [], [], [], []
with open(ROOT / "provenance/repro/tune_out.txt") as f:
    for r, line in enumerate(f):
        t = line.split(); ph.append(int(t[0]))
        for kv in t[1:]:
            i, c = kv.split(":"); rows.append(r); cols.append(int(i)); vals.append(int(c))
X = sp.csr_matrix((np.array(vals, float), (rows, cols)), shape=(len(ph), N)); ph = np.array(ph, float)
fens = (ROOT / "provenance/repro/tune_in.txt").read_text().splitlines()
res = {}
for line in open(ROOT / "data_tune/zurichess.txt"):
    if "|" in line:
        fen, r = line.rsplit("|", 1); res.setdefault(fen.strip(), float(r))
y = np.array([res[f] for f in fens])
src = subprocess.run(["git", "-C", str(ROOT / "engine"), "show", "357b45a:src/params.rs"], capture_output=True, text=True).stdout
grab = lambda n: np.array([int(x) for x in src.split(f"pub const {n}: [i32; N_PARAMS] = [")[1].split("];")[0].replace("\n", " ").split(",") if x.strip()], float)
mg0, eg0 = grab("MG"), grab("EG")
nv = len(y) // 10; Xt, pt, yt = X[:-nv], ph[:-nv], y[:-nv]; Xv, pv, yv = X[-nv:], ph[-nv:], y[-nv:]
K = 1.5; c = np.log(10) * K / 400; XtT = Xt.T.tocsr()
ev = lambda X, p, m, e: (X @ m * p + X @ e * (24 - p)) / 24
mse = lambda e, y: float(np.mean((1 / (1 + 10 ** (-K * e / 400)) - y) ** 2))
print("start val", round(mse(ev(Xv, pv, mg0, eg0), yv), 6), "(original 0.054223)", flush=True)
for lr, l2 in [(1, 0), (1, 1e-7), (1, 1e-8), (2, 0), (0.5, 0), (1, 1e-6)]:
    mg, eg = mg0.copy(), eg0.copy(); m1 = np.zeros((2, N)); m2 = np.zeros((2, N))
    for it in range(1, 101):
        e = ev(Xt, pt, mg, eg); p = 1 / (1 + 10 ** (-K * e / 400)); g = 2 * (p - yt) * c * p * (1 - p) / len(yt)
        G = np.vstack([XtT @ (g * pt / 24) + 2 * l2 * (mg - mg0), XtT @ (g * (24 - pt) / 24) + 2 * l2 * (eg - eg0)])
        m1 = .9 * m1 + .1 * G; m2 = .999 * m2 + .001 * G * G
        s = lr * (m1 / (1 - .9 ** it)) / (np.sqrt(m2 / (1 - .999 ** it)) + 1e-8); mg -= s[0]; eg -= s[1]
    print(f"lr {lr:<4} l2 {l2:<6g} iter 100 val {mse(ev(Xv, pv, mg, eg), yv):.6f}   (original 0.053009)", flush=True)
