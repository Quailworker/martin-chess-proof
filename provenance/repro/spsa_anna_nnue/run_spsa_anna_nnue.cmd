@echo off
rem SPSA tuning run on Anna for the NNUE engine (resumable: run again to continue from state_anna_nnue.json)
cd /d "C:\Users\pc\Joseph AI\chessbot"
set PYTHONPATH=C:\Users\pc\Joseph AI\chessbot\pylib
"C:\Users\pc\Joseph AI\drone-tracker\.venv\Scripts\python.exe" spsa.py --engine quail_nnue.exe --openings openings.epd --workers 16 --hours 8 --seed 23456 --state state_anna_nnue.json >> spsa_anna_nnue.log 2>&1
