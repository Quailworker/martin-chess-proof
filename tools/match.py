"""Engine-vs-engine match runner with a real game clock.

Each opening is played twice (colours swapped). Clock is enforced by the runner:
an engine whose move takes longer than its remaining time loses on time.

Usage:
  python match.py --a "path/to/new" --b "path/to/base" --tc 10+0.1 --games 200 --conc 14
  Engine spec: "cmd[;Option=Value;Option=Value]"
Output: W/D/L for A, Elo difference with a 95% interval, losses on time.
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import random
import shlex
import time
from pathlib import Path

import chess
import chess.engine
import chess.pgn

OPENINGS = Path(__file__).resolve().parent / "openings.epd"


def open_engine(spec: str) -> chess.engine.SimpleEngine:
    parts = spec.split(";")
    eng = chess.engine.SimpleEngine.popen_uci(shlex.split(parts[0]))
    opts = {}
    for kv in parts[1:]:
        k, v = kv.split("=", 1)
        opts[k] = v
    if opts:
        eng.configure(opts)
    return eng


def play_game(args):
    spec_white, spec_black, epd, base, inc, a_is_white = args
    board = chess.Board()
    board.set_epd(epd)
    start_fen = board.fen()
    clocks = []
    engines = {chess.WHITE: open_engine(spec_white), chess.BLACK: open_engine(spec_black)}
    clock = {chess.WHITE: base, chess.BLACK: base}
    result, reason = None, ""
    try:
        while not board.is_game_over(claim_draw=True):
            if board.ply() > 400:
                result, reason = "1/2-1/2", "move cap"
                break
            side = board.turn
            limit = chess.engine.Limit(white_clock=clock[chess.WHITE], black_clock=clock[chess.BLACK],
                                       white_inc=inc, black_inc=inc)
            t0 = time.perf_counter()
            try:
                r = engines[side].play(board, limit)
            except (chess.engine.EngineError, chess.engine.EngineTerminatedError):
                result, reason = ("0-1" if side == chess.WHITE else "1-0"), "crash"
                break
            used = time.perf_counter() - t0
            clock[side] -= used
            if clock[side] < 0:
                result, reason = ("0-1" if side == chess.WHITE else "1-0"), "time"
                break
            clock[side] += inc
            clocks.append(clock[side])
            if r.move is None or r.move not in board.legal_moves:
                result, reason = ("0-1" if side == chess.WHITE else "1-0"), "illegal"
                break
            board.push(r.move)
        if result is None:
            result = board.result(claim_draw=True)
            reason = board.outcome(claim_draw=True).termination.name.lower()
    finally:
        for e in engines.values():
            try:
                e.quit()
            except Exception:
                pass
    # score from A's perspective
    if result == "1/2-1/2":
        s = 0.5
    else:
        white_won = result == "1-0"
        s = 1.0 if white_won == a_is_white else 0.0
    # PGN with each side's clock after every move, so losses can be analysed later
    g = chess.pgn.Game()
    g.setup(chess.Board(start_fen))
    g.headers["White"], g.headers["Black"] = spec_white, spec_black
    g.headers["Result"], g.headers["Termination"] = result, reason
    node = g
    for mv, ck in zip(board.move_stack, clocks):
        node = node.add_variation(mv)
        node.comment = f"[%clk {ck:.2f}]"
    return s, reason, str(g)


def elo(score: float) -> float:
    score = min(max(score, 1e-6), 1 - 1e-6)
    return -400 * math.log10(1 / score - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--tc", default="10+0.1")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--conc", type=int, default=14)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pgn", default=None, help="append every game to this PGN file")
    a = ap.parse_args()
    base, inc = (float(x) for x in a.tc.split("+"))
    ops = OPENINGS.read_text().split("\n")
    ops = [o for o in ops if o.strip()]
    random.Random(a.seed).shuffle(ops)
    tasks = []
    for i in range(a.games // 2):
        epd = ops[i % len(ops)]
        tasks.append((a.a, a.b, epd, base, inc, True))
        tasks.append((a.b, a.a, epd, base, inc, False))
    w = d = l = 0
    reasons: dict[str, int] = {}
    t0 = time.time()
    with mp.Pool(a.conc) as pool:
        for i, (s, why, pgn) in enumerate(pool.imap_unordered(play_game, tasks), 1):
            if a.pgn:
                with open(a.pgn, "a") as f:
                    f.write(pgn + "\n\n")
            if s == 1:
                w += 1
            elif s == 0:
                l += 1
            else:
                d += 1
            if why in ("time", "crash", "illegal"):
                key = f"{why}:{'A' if s == 0 else 'B'}"
                reasons[key] = reasons.get(key, 0) + 1
            if i % 20 == 0 or i == len(tasks):
                n = w + d + l
                sc = (w + d / 2) / n
                var = (w * (1 - sc) ** 2 + d * (0.5 - sc) ** 2 + l * (0 - sc) ** 2) / n
                se = math.sqrt(var / n)
                lo, hi = elo(sc - 1.96 * se), elo(sc + 1.96 * se)
                print(f"[{time.time() - t0:5.0f}s] {n:4d} games  A: +{w} ={d} -{l}  score {sc:.3f}  "
                      f"Elo {elo(sc):+6.1f} [{lo:+.0f},{hi:+.0f}]  {reasons}", flush=True)


if __name__ == "__main__":
    main()
