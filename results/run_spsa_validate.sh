#!/bin/bash
# Validate Anna's SPSA result (tuned on the netM build) against defaults: same uploaded binary, settings via setoption.
cd ~/Projects/chessbot
T="bins/joseph --tune;RFP=94;FUT=120;LMPB=3;SEEM=102;NMPB=2;NMPD=6;LMRB=82;LMRD=197;ASPW=25;SEM=20;TMDIV=18;TMINC=80;TMSOFT=53;TMHARD=3;STUP=164;STD4=55;STD2=75"
nice -n 5 .venv/bin/python tools/match.py --a "$T" --b "bins/joseph" --tc 10+0.1 --games 400 --conc 6 --seed 61 --pgn results/games_spsaA_vs_def.pgn > results/match_spsaA_vs_def.txt 2>&1
echo done
