#!/bin/bash
# Stockfish 19 rating test for NNUE net1 (after the net1-vs-hand-eval match, pid 1299458)
cd ~/Projects/chessbot
while kill -0 1299458 2>/dev/null; do sleep 10; done
SF="dl/stockfish/stockfish-linux-x86-64-universal;Threads=1;Hash=16;UCI_LimitStrength=true"
for elo in 2600 2800; do
  nice -n 5 .venv/bin/python tools/match.py --a "bins/nnue1;MopUp=true" --b "$SF;UCI_Elo=$elo" --tc 10+0.1 --games 100 --conc 7 --seed 51 --pgn results/games_nnue1_vs_sf$elo.pgn > results/match_nnue1_vs_sf$elo.txt 2>&1
done
echo done
