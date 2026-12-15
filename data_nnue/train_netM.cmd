@echo off
rem netM: mirroring + 8 output buckets, same data/settings as net4
cd /d "C:\Users\pc\Joseph AI\chessbot\nnue"
"C:\Users\pc\Joseph AI\drone-tracker\.venv\Scripts\python.exe" train_m.py m3_1.bin m3_2.bin --epochs 20 --hidden 32 --seed 4 --out netM.pt > train_netM.log 2>&1
