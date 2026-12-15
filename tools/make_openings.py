"""Generate balanced, varied opening positions for engine testing.

Each position: 8 plies where every move is picked at random among the moves within
MARGIN centipawns of the best (scored by our engine at a shallow depth), then kept only
if the final position is roughly balanced.
Usage: python make_openings.py --n 300 --out tools/openings.epd
"""
import argparse
import random
import subprocess
from pathlib import Path

import chess

ENGINE = str(Path(__file__).resolve().parent.parent / "engine/target/release/engine")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--plies", type=int, default=8)
    ap.add_argument("--margin", type=int, default=40)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--max-eval", type=int, default=60)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    p = subprocess.Popen([ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def score(moves):
        p.stdin.write(f"ucinewgame\nposition startpos moves {' '.join(moves)}\nscoremoves depth {a.depth}\n".replace("moves \n", "\n"))
        p.stdin.flush()
        out = []
        while True:
            l = p.stdout.readline().split()
            if l and l[0] == "done":
                return out
            if l and l[0] == "move":
                out.append((l[1], int(l[3])))

    seen, fens = set(), []
    while len(fens) < a.n:
        moves = []
        ok = True
        for _ in range(a.plies):
            sc = score(moves)
            if not sc:
                ok = False
                break
            best = sc[0][1]
            cands = [m for m, s in sc if s >= best - a.margin]
            moves.append(rng.choice(cands))
        if not ok:
            continue
        final = score(moves)
        if not final or abs(final[0][1]) > a.max_eval:
            continue
        b = chess.Board()
        for m in moves:
            b.push_uci(m)
        key = b.epd()
        if key not in seen:
            seen.add(key)
            fens.append(key)
            if len(fens) % 50 == 0:
                print(len(fens), flush=True)
    Path(a.out).write_text("\n".join(fens) + "\n")
    p.kill()


if __name__ == "__main__":
    main()
