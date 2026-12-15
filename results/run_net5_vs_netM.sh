#!/bin/bash
# net5 vs netM, both with Anna's SPSA settings compiled in (candidate_net5_spsaA.cpp vs candidate_spsaA.cpp)
cd ~/Projects/chessbot
nice -n 5 .venv/bin/python tools/match.py --a "bins/net5_spsaA" --b "bins/joseph_spsaA" --tc 10+0.1 --games 400 --conc 6 --seed 91 --pgn results/games_net5_vs_netM.pgn > results/match_net5_vs_netM.txt 2>&1
echo done
