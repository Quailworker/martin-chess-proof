@echo off
rem net5: netM design, trained on m3_1 + m3_2 + m3_3 (adds 70M netM self-play positions)
cd /d "C:\Users\pc\Joseph AI\chessbot\nnue"
"C:\Users\pc\Joseph AI\drone-tracker\.venv\Scripts\python.exe" train_m.py m3_1.bin m3_2.bin m3_3.bin --epochs 20 --hidden 32 --seed 4 --out net5.pt > train_net5.log 2>&1
