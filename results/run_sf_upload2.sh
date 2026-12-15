#!/bin/bash
# Stockfish 19 rating test for upload #2 (netM + SPSA settings, id name Martin). Same seed and levels as the netM test.
cd ~/Projects/chessbot
SF="dl/stockfish/stockfish-linux-x86-64-universal;Threads=1;Hash=16;UCI_LimitStrength=true"
for elo in 2600 2800 3000; do
  nice -n 5 .venv/bin/python tools/match.py --a "bins/upload2" --b "$SF;UCI_Elo=$elo" --tc 10+0.1 --games 100 --conc 7 --seed 51 --pgn results/games_upload2_vs_sf$elo.pgn > results/match_upload2_vs_sf$elo.txt 2>&1
done
.venv/bin/python tools/sf_rating.py results/match_upload2_vs_sf2600.txt results/match_upload2_vs_sf2800.txt results/match_upload2_vs_sf3000.txt
echo done
