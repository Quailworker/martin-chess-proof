#!/bin/bash
# like-for-like: hand eval vs Stockfish 2800 (100 games) after the net2-vs-net1 match
cd ~/Projects/chessbot
while pgrep -f "run_after_sf.sh" >/dev/null; do sleep 15; done
SF="dl/stockfish/stockfish-linux-x86-64-universal;Threads=1;Hash=16;UCI_LimitStrength=true"
nice -n 5 .venv/bin/python tools/match.py --a "bins/cpp_w2;MopUp=true" --b "$SF;UCI_Elo=2800" --tc 10+0.1 --games 100 --conc 7 --seed 51 --pgn results/games_hce_vs_sf2800.pgn > results/match_hce_vs_sf2800.txt 2>&1
