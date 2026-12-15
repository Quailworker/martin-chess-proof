"""Write a trained net into quail.cpp (between //@NET-BEGIN and //@NET-END) and print reference evals.

W1 is stored one char per weight (91 printable chars: no quote, backslash or question mark), skipping the pawn rows for
ranks 1 and 8. The reference evals use the same integer arithmetic as quail.cpp, so `eval` in the engine
must print exactly these numbers.
"""
import argparse
import re
import sys

import numpy as np
import torch

S1, S2, QMIN, QMAX = 64, 512, -46, 44
ALPHA = [chr(c) for c in range(33, 127) if chr(c) not in '"?\\']  # no quote, backslash or ? (trigraphs)
assert len(ALPHA) == QMAX - QMIN + 1


def quantise(sd):
    w1 = (sd["w1"] * sd["mask"]).numpy()
    q1 = np.clip(np.round(w1 * S1), QMIN, QMAX).astype(np.int64)
    b1 = np.round(sd["b1"].numpy() * S1).astype(np.int64)
    w2 = np.round(sd["w2"].numpy() * S2).astype(np.int64)  # [8, 2H]
    b2 = np.round(sd["b2"].numpy() * S2 * S1 * S1).astype(np.int64)  # [8]
    return q1, b1, w2, b2


def stored_rows():
    return [i for i in range(768) if not (i // 64 % 6 == 0 and (i % 64 < 8 or i % 64 >= 56))]


def eval_fen(fen, q1, b1, w2, b2):
    board, stm = fen.split()[:2]
    pieces, sq = [], 56
    for ch in board:
        if ch == "/":
            sq -= 16
        elif ch.isdigit():
            sq += int(ch)
        else:
            i = "PNBRQKpnbrqk".index(ch)
            pieces.append((i % 6, i // 6, sq))
            sq += 1
    kings = {c: s for p, c, s in pieces if p == 5}
    mir = [7 if kings[v] % 8 < 4 else 0 for v in (0, 1)]
    acc = [b1.copy(), b1.copy()]  # bias added up front here; quail.cpp adds it at eval time (same sum)
    for p, c, s in pieces:
        acc[0] = acc[0] + q1[c * 384 + p * 64 + (s ^ mir[0])]
        acc[1] = acc[1] + q1[(c ^ 1) * 384 + p * 64 + (s ^ 56 ^ mir[1])]
    us = 1 if stm == "b" else 0
    h = len(b1)
    bk = (len(pieces) - 2) // 4
    s = int(b2[bk])
    for k, a in enumerate([acc[us], acc[us ^ 1]]):
        v = np.clip(a, 0, S1)
        s += int((w2[bk, k * h:(k + 1) * h] * v * v).sum())
    return int(np.trunc(s * 400 / (S2 * S1 * S1))) if s >= 0 else -int(np.trunc(-s * 400 / (S2 * S1 * S1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("net")
    ap.add_argument("--cpp", default="quail.cpp")
    ap.add_argument("--fens", help="file of FENs to print reference evals for")
    args = ap.parse_args()
    sd = torch.load(args.net)
    h = sd["hidden"]
    q1, b1, w2, b2 = quantise(sd)
    assert np.abs(w2).max() <= 4140, "W2 out of the 2-char range"
    chars = "".join(ALPHA[v - QMIN] for i in stored_rows() for v in q1[i])
    lines = [chars[i:i + 1000] for i in range(0, len(chars), 1000)]
    block = (f"const int NH = {h};\n"
             "const char *NETW =\n" + "\n".join(f'\"{ln}\"' for ln in lines) + ";\n"
             f"const int NB1[NH] = {{{','.join(map(str, b1))}}};\n"
             f"const char *NW2S = \"{''.join(ALPHA[(v + 4140) // 91] + ALPHA[(v + 4140) % 91] for v in w2.ravel())}\";\n"
             f"const long long NB2[8] = {{{','.join(map(str, b2))}}};\n")
    src = open(args.cpp).read()
    new, k = re.subn(r"//@NET-BEGIN\n.*//@NET-END", lambda m: "//@NET-BEGIN\n" + block + "//@NET-END", src, flags=re.S)
    if k != 1:
        sys.exit("markers not found")
    open(args.cpp, "w").write(new)
    print(f"wrote net H={h}: {len(chars)} weight chars, W2 range [{w2.min()}, {w2.max()}], "
          f"W1 at limits {np.mean((q1 == QMIN) | (q1 == QMAX)) * 100:.2f}%", file=sys.stderr)
    if args.fens:
        for fen in open(args.fens):
            fen = fen.strip()
            if fen:
                print(eval_fen(fen, q1, b1, w2, b2), fen)


if __name__ == "__main__":
    main()
