@echo off
rem Reproducibility check: re-run netM training exactly as train_netM.cmd, writing netM_repro.pt (original netM.pt untouched)
cd /d "C:\Users\pc\Joseph AI\chessbot\nnue"
"C:\Users\pc\Joseph AI\drone-tracker\.venv\Scripts\python.exe" train_m.py m3_1.bin m3_2.bin --epochs 20 --hidden 32 --seed 4 --out netM_repro.pt > train_netM_repro.log 2>&1
