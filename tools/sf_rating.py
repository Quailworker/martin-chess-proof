"""Rating from games against capped Stockfish: maximum-likelihood fit of one Elo number to several levels.

usage: python tools/sf_rating.py results/match_nnue1_vs_sf2600.txt results/match_nnue1_vs_sf2800.txt
The Stockfish level is read from the file name (..._sfNNNN.txt); the last "+W =D -L" line of each file is used.
Model: expected score = 1 / (1 + 10^((level - R) / 400)), draws count as half a win (Bernoulli quasi-likelihood).
95% interval: where the log-likelihood falls 1.92 below its maximum. Treating draws as half wins makes this
interval slightly wider than the true one (conservative).
"""
import math
import re
import sys


def load(path):
    level = int(re.search(r"sf(\d+)", path).group(1))
    w = d = l = None
    for line in open(path, errors="replace"):
        m = re.search(r"\+(\d+) =(\d+) -(\d+)", line)
        if m:
            w, d, l = map(int, m.groups())
    return level, w, d, l


def loglik(r, data):
    total = 0.0
    for level, w, d, l in data:
        p = 1 / (1 + 10 ** ((level - r) / 400))
        s, n = w + d / 2, w + d + l
        total += s * math.log(p) + (n - s) * math.log(1 - p)
    return total


def main():
    data = [load(p) for p in sys.argv[1:]]
    for level, w, d, l in data:
        n = w + d + l
        print(f"vs Stockfish {level}: +{w} ={d} -{l}  ({n} games, {(w + d / 2) / n * 100:.1f}%)")
    grid = [x / 2 for x in range(2000 * 2, 3600 * 2)]
    ll = [loglik(r, data) for r in grid]
    best = max(range(len(grid)), key=lambda i: ll[i])
    inside = [grid[i] for i in range(len(grid)) if ll[i] >= ll[best] - 1.92]
    print(f"rating {grid[best]:.0f}  (95% {min(inside):.0f}-{max(inside):.0f})")


if __name__ == "__main__":
    main()
