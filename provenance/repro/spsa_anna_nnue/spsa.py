#!/usr/bin/env python3
"""SPSA tuning of quail's search/time settings by self-play at the tournament time control.

Each step: draw a random +-1 direction for every setting, play a game pair (same opening,
colours swapped) between engine(theta + c*delta) and engine(theta - c*delta), then move
theta towards the winner: theta += r * c * (score_plus - score_minus) * delta.
Pairs run in parallel (asynchronous updates). State is checkpointed and resumable.

Usage: spsa.py --engine ./quail --openings openings.epd --workers 60 --pairs 40000 --state state.json
"""
import argparse
import json
import os
import random
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import chess

# name: (start, min, max, c)
PARAMS = {
    "RFP": (90, 40, 200, 10), "FUT": (120, 50, 250, 12), "LMPB": (3, 1, 8, 1), "SEEM": (100, 40, 200, 10),
    "NMPB": (3, 1, 5, 0.5), "NMPD": (6, 3, 12, 1), "LMRB": (75, 1, 200, 10), "LMRD": (225, 150, 400, 15),
    "ASPW": (30, 10, 80, 4), "SEM": (20, 5, 50, 3), "TMDIV": (30, 15, 60, 3), "TMINC": (75, 30, 100, 6),
    "TMSOFT": (50, 25, 90, 5), "TMHARD": (3, 2, 6, 0.5), "STUP": (160, 100, 250, 12), "STD4": (50, 20, 100, 6),
    "STD2": (75, 40, 100, 6),
}
FIXED = {"Hash": 16, "MopUp": "true"}


class Engine:
    """UCI engine with a reader thread (portable: works on Linux and Windows pipes)."""

    def __init__(self, path, settings):
        self.p = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.q = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        self.send("uci")
        self.wait_for("uciok", 10)
        for k, v in {**FIXED, **settings}.items():
            self.send(f"setoption name {k} value {v}")

    def _read(self):
        for line in self.p.stdout:
            self.q.put(line)
        self.q.put(None)

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def wait_for(self, token, timeout):
        """Return the line starting with token, or None on timeout / exit."""
        end = time.perf_counter() + timeout
        while True:
            try:
                line = self.q.get(timeout=max(end - time.perf_counter(), 0.001))
            except queue.Empty:
                return None
            if line is None:
                return None
            if line.startswith(token):
                return line

    def new_game(self):
        self.send("ucinewgame")
        self.send("isready")
        return self.wait_for("readyok", 10) is not None

    def quit(self):
        try:
            self.send("quit")
            self.p.wait(2)
        except Exception:
            self.p.kill()


def play(engines, start_fen, base=10.0, inc=0.1):
    """engines = {WHITE: e, BLACK: e}. Returns (result for white 1/0.5/0, reason)."""
    board = chess.Board(start_fen)
    clock = {chess.WHITE: base, chess.BLACK: base}
    moves = []
    for e in engines.values():
        if not e.new_game():
            return 0.5, "setup"
    while not board.is_game_over(claim_draw=True):
        if board.ply() > 400:
            return 0.5, "cap"
        side = board.turn
        e = engines[side]
        e.send(f"position fen {start_fen}" + (" moves " + " ".join(moves) if moves else ""))
        wt, bt = int(clock[chess.WHITE] * 1000), int(clock[chess.BLACK] * 1000)
        t0 = time.perf_counter()
        e.send(f"go wtime {wt} btime {bt} winc {int(inc * 1000)} binc {int(inc * 1000)}")
        line = e.wait_for("bestmove", clock[side] + 1.0)
        clock[side] -= time.perf_counter() - t0
        lose = 0.0 if side == chess.WHITE else 1.0
        if line is None:
            return lose, "timeout/crash"
        if clock[side] < 0:
            return lose, "time"
        clock[side] += inc
        try:
            mv = chess.Move.from_uci(line.split()[1])
        except Exception:
            return lose, "illegal"
        if mv not in board.legal_moves:
            return lose, "illegal"
        board.push(mv)
        moves.append(mv.uci())
    r = board.result(claim_draw=True)
    return {"1-0": 1.0, "0-1": 0.0}.get(r, 0.5), "normal"


def play_pair(args):
    """Two games between plus and minus settings; returns plus's score (0..2) and abnormal endings."""
    engine, plus, minus, fen = args
    ep, em = Engine(engine, plus), Engine(engine, minus)
    try:
        s1, r1 = play({chess.WHITE: ep, chess.BLACK: em}, fen)
        s2, r2 = play({chess.WHITE: em, chess.BLACK: ep}, fen)
    finally:
        ep.quit()
        em.quit()
    return s1 + (1 - s2), [r for r in (r1, r2) if r != "normal"]


def as_settings(theta):
    return {k: int(round(min(max(v, PARAMS[k][1]), PARAMS[k][2]))) for k, v in theta.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--openings", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--pairs", type=int, default=40000)
    ap.add_argument("--r", type=float, default=0.005, help="learning rate: theta += r * c * result * delta")
    ap.add_argument("--state", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hours", type=float, default=1e9, help="stop submitting new pairs after this long")
    a = ap.parse_args()

    fens = []
    for line in open(a.openings):
        parts = line.split()
        if len(parts) >= 4:
            fens.append(" ".join(parts[:4]) + " 0 1")
    if os.path.exists(a.state):
        st = json.load(open(a.state))
        print(f"resuming at pair {st['pairs']}", flush=True)
    else:
        st = {"pairs": 0, "theta": {k: float(v[0]) for k, v in PARAMS.items()}, "abnormal": {}, "score_plus": 0.0}
    rng = random.Random(st["pairs"] * 7919 + 1 + a.seed)
    t_start = time.time()
    pending = {}

    def submit(ex):
        delta = {k: rng.choice((-1, 1)) for k in PARAMS}
        th = st["theta"]
        plus = as_settings({k: th[k] + PARAMS[k][3] * delta[k] for k in PARAMS})
        minus = as_settings({k: th[k] - PARAMS[k][3] * delta[k] for k in PARAMS})
        f = ex.submit(play_pair, (a.engine, plus, minus, rng.choice(fens)))
        pending[f] = delta

    with ProcessPoolExecutor(a.workers) as ex:
        submitted = st["pairs"]
        for _ in range(a.workers):
            submit(ex)
            submitted += 1
        while pending:
            done, _ = wait(list(pending), return_when=FIRST_COMPLETED)
            for f in done:
                delta = pending.pop(f)
                try:
                    score_plus, abnormal = f.result()
                except Exception as e:  # a crashed worker must not kill the run
                    print(f"pair failed: {e!r}", flush=True)
                    score_plus, abnormal = 1.0, ["worker-error"]
                result = score_plus - (2 - score_plus)
                for k in PARAMS:
                    lo, hi, c = PARAMS[k][1], PARAMS[k][2], PARAMS[k][3]
                    st["theta"][k] = min(max(st["theta"][k] + a.r * c * result * delta[k], lo), hi)
                st["pairs"] += 1
                st["score_plus"] += score_plus
                for r in abnormal:
                    st["abnormal"][r] = st["abnormal"].get(r, 0) + 1
                if st["pairs"] % 50 == 0:
                    json.dump(st, open(a.state + ".tmp", "w"))
                    os.replace(a.state + ".tmp", a.state)
                    el = time.time() - t_start
                    print(f"[{el / 3600:5.2f}h] pairs {st['pairs']}  abnormal {st['abnormal']}  "
                          + " ".join(f"{k}={v:.1f}" for k, v in st["theta"].items()), flush=True)
                if submitted < a.pairs and time.time() - t_start < a.hours * 3600:
                    submit(ex)
                    submitted += 1
    json.dump(st, open(a.state, "w"))
    print("final " + json.dumps(as_settings(st["theta"])), flush=True)


if __name__ == "__main__":
    sys.exit(main())
