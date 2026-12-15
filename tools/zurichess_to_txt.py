"""Convert the public Zurichess quiet-labeled.v7.epd into tools/tune.py's 'FEN | result' format."""
import sys
R = {'"1-0";': '1.0', '"0-1";': '0.0', '"1/2-1/2";': '0.5'}
src, dst = sys.argv[1], sys.argv[2]
with open(src) as f, open(dst, 'w') as o:
    for line in f:
        p = line.split()
        if len(p) < 6: continue
        o.write(f"{' '.join(p[:4])} 0 1 | {R[p[5]]}\n")
