"""Write engine/src/params.rs (the full eval's weight table) from a JSON weights file,
or from the hand-set defaults when no file is given.

Layout (index: meaning, coefficient per side, white +, black -):
  0..383   piece-square incl. piece value: piece*64 + square (a8-first, from that side's view)
  384      bishop pair
  385      doubled pawns (extra pawns on a file)
  386      isolated pawns
  387..394 passed pawn by relative rank 0..7
  395      rook on open file
  396      rook on semi-open file
  397..400 mobility N, B, R, Q (reachable safe squares minus a typical count)
  401      king attack: min(units^2, 250) (only with queen and >= 2 attackers)
  402      tempo (side to move)
  403      king pawn shield (own pawns 1-2 ranks in front of king, 3 files)
  404-406  pawn attacks enemy minor / rook / queen
  407      knight/bishop attacks enemy rook or queen (per attacked piece)
  408      rook on the 7th rank
  409      pawn defended by a pawn
  410      pawn with a pawn beside it (phalanx)
  411      passed pawn blocked by an enemy piece
  412      own king on a file without own pawns
  413-478  mobility tables N 0..8, B 0..13, R 0..14, Q 0..27
  479/480  knight / bishop outpost
  481      hanging pieces (attacked, undefended, not pawn/king)
  482-485  safe checking squares reachable by N, B, R, Q
  486/487  own / enemy king distance to each passed pawn's front square
  488-527  king attack units table 0..39
  528-535  passed pawn with empty path, by relative rank
  536      bad bishop (own pawns on the bishop's colour)
  537-544  enemy pawns near our king (3 files), by relative rank
  545/546  knights x own pawns, rooks x own pawns
  547      space (centre files, ranks 2-4, safe from enemy pawns)
  548      backward pawn
  549      bishop seeing 2+ centre squares through pawns
Usage: python gen_params.py [weights.json]
"""
import json
import sys
from pathlib import Path

N_PARAMS = 550
OUT = Path(__file__).resolve().parent.parent / "engine/src/params.rs"

MG_VALUE = [82, 337, 365, 477, 1025, 0]
EG_VALUE = [94, 281, 297, 512, 936, 0]
# PeSTO tables, a8..h8 first
MG = [
    [0] * 8 + [98, 134, 61, 95, 68, 126, 34, -11, -6, 7, 26, 31, 65, 56, 25, -20, -14, 13, 6, 21, 23, 12, 17, -23,
               -27, -2, -5, 12, 17, 6, 10, -25, -26, -4, -4, -10, 3, 3, 33, -12, -35, -1, -20, -23, -15, 24, 38, -22] + [0] * 8,
    [-167, -89, -34, -49, 61, -97, -15, -107, -73, -41, 72, 36, 23, 62, 7, -17, -47, 60, 37, 65, 84, 129, 73, 44,
     -9, 17, 19, 53, 37, 69, 18, 22, -13, 4, 16, 13, 28, 19, 21, -8, -23, -9, 12, 10, 19, 17, 25, -16,
     -29, -53, -12, -3, -1, 18, -14, -19, -105, -21, -58, -33, -17, -28, -19, -23],
    [-29, 4, -82, -37, -25, -42, 7, -8, -26, 16, -18, -13, 30, 59, 18, -47, -16, 37, 43, 40, 35, 50, 37, -2,
     -4, 5, 19, 50, 37, 37, 7, -2, -6, 13, 13, 26, 34, 12, 10, 4, 0, 15, 15, 15, 14, 27, 18, 10,
     4, 15, 16, 0, 7, 21, 33, 1, -33, -3, -14, -21, -13, -12, -39, -21],
    [32, 42, 32, 51, 63, 9, 31, 43, 27, 32, 58, 62, 80, 67, 26, 44, -5, 19, 26, 36, 17, 45, 61, 16,
     -24, -11, 7, 26, 24, 35, -8, -20, -36, -26, -12, -1, 9, -7, 6, -23, -45, -25, -16, -17, 3, 0, -5, -33,
     -44, -16, -20, -9, -1, 11, -6, -71, -19, -13, 1, 17, 16, 7, -37, -26],
    [-28, 0, 29, 12, 59, 44, 43, 45, -24, -39, -5, 1, -16, 57, 28, 54, -13, -17, 7, 8, 29, 56, 47, 57,
     -27, -27, -16, -16, -1, 17, -2, 1, -9, -26, -9, -10, -2, -4, 3, -3, -14, 2, -11, -2, -5, 2, 14, 5,
     -35, -8, 11, 2, 8, 15, -3, 1, -1, -18, -9, 10, -15, -25, -31, -50],
    [-65, 23, 16, -15, -56, -34, 2, 13, 29, -1, -20, -7, -8, -4, -38, -29, -9, 24, 2, -16, -20, 6, 22, -22,
     -17, -20, -12, -27, -30, -25, -14, -36, -49, -1, -27, -39, -46, -44, -33, -51, -14, -14, -22, -46, -44, -30, -15, -27,
     1, 7, -8, -64, -43, -16, 9, 8, -15, 36, 12, -54, 8, -28, 24, 14],
]
EG = [
    [0] * 8 + [178, 173, 158, 134, 147, 132, 165, 187, 94, 100, 85, 67, 56, 53, 82, 84, 32, 24, 13, 5, -2, 4, 17, 17,
               13, 9, -3, -7, -7, -8, 3, -1, 4, 7, -6, 1, 0, -5, -1, -8, 13, 8, 8, 10, 13, 0, 2, -7] + [0] * 8,
    [-58, -38, -13, -28, -31, -27, -63, -99, -25, -8, -25, -2, -9, -25, -24, -52, -24, -20, 10, 9, -1, -9, -19, -41,
     -17, 3, 22, 22, 22, 11, 8, -18, -18, -6, 16, 25, 16, 17, 4, -18, -23, -3, -1, 15, 10, -3, -20, -22,
     -42, -20, -10, -5, -2, -20, -23, -44, -29, -51, -23, -15, -22, -18, -50, -64],
    [-14, -21, -11, -8, -7, -9, -17, -24, -8, -4, 7, -12, -3, -13, -4, -14, 2, -8, 0, -1, -2, 6, 0, 4,
     -3, 9, 12, 9, 14, 10, 3, 2, -6, 3, 13, 19, 7, 10, -3, -9, -12, -3, 8, 10, 13, 3, -7, -15,
     -14, -18, -7, -1, 4, -9, -15, -27, -23, -9, -23, -5, -9, -16, -5, -17],
    [13, 10, 18, 15, 12, 12, 8, 5, 11, 13, 13, 11, -3, 3, 8, 3, 7, 7, 7, 5, 4, -3, -5, -3,
     4, 3, 13, 1, 2, 1, -1, 2, 3, 5, 8, 4, -5, -6, -8, -11, -4, 0, -5, -1, -7, -12, -8, -16,
     -6, -6, 0, 2, -9, -9, -11, -3, -9, 2, 3, -1, -5, -13, 4, -20],
    [-9, 22, 22, 27, 27, 19, 10, 20, -17, 20, 32, 41, 58, 25, 30, 0, -20, 6, 9, 49, 47, 35, 19, 9,
     3, 22, 24, 45, 57, 40, 57, 36, -18, 28, 19, 47, 31, 34, 39, 23, -16, -27, 15, 6, 9, 17, 10, 5,
     -22, -23, -30, -16, -16, -23, -36, -32, -33, -28, -22, -43, -5, -32, -20, -41],
    [-74, -35, -18, -18, -11, 15, 4, -17, -12, 17, 14, 17, 17, 38, 23, 11, 10, 17, 23, 15, 20, 45, 44, 13,
     -8, 22, 24, 27, 26, 33, 26, 3, -18, -4, 21, 24, 27, 23, 9, -11, -19, -3, 11, 21, 23, 16, 7, -9,
     -27, -11, 4, 13, 14, 4, -5, -17, -53, -34, -21, -11, -28, -14, -24, -43],
]


def defaults():
    mg, eg = [0] * N_PARAMS, [0] * N_PARAMS
    for p in range(6):
        for i in range(64):
            mg[p * 64 + i] = MG_VALUE[p] + MG[p][i]
            eg[p * 64 + i] = EG_VALUE[p] + EG[p][i]
    extra = {
        384: (30, 50), 385: (-10, -20), 386: (-10, -12),
        395: (20, 10), 396: (10, 5),
        397: (4, 4), 398: (5, 5), 399: (2, 4), 400: (1, 2),
        401: (2, 0), 402: (10, 10),
    }
    passed_mg = [0, 2, 5, 10, 20, 35, 55, 0]
    passed_eg = [0, 8, 12, 20, 35, 60, 95, 0]
    for r in range(8):
        extra[387 + r] = (passed_mg[r], passed_eg[r])
    for k, (a, b) in extra.items():
        mg[k], eg[k] = a, b
    return mg, eg


def main():
    if len(sys.argv) > 1:
        w = json.loads(Path(sys.argv[1]).read_text())
        mg, eg = [int(round(x)) for x in w["mg"]], [int(round(x)) for x in w["eg"]]
        mg += [0] * (N_PARAMS - len(mg))  # new features start at 0
        eg += [0] * (N_PARAMS - len(eg))
        src = sys.argv[1]
    else:
        mg, eg = defaults()
        src = "hand-set defaults (PeSTO + v3 terms)"

    def arr(v):
        lines = []
        for i in range(0, len(v), 16):
            lines.append("    " + ", ".join(f"{x}" for x in v[i:i + 16]) + ",")
        return "\n".join(lines)

    OUT.write_text(
        f"// Generated by tools/gen_params.py from {src}. Do not edit by hand.\n"
        f"pub const N_PARAMS: usize = {N_PARAMS};\n"
        f"#[rustfmt::skip]\npub const MG: [i32; N_PARAMS] = [\n{arr(mg)}\n];\n"
        f"#[rustfmt::skip]\npub const EG: [i32; N_PARAMS] = [\n{arr(eg)}\n];\n"
    )
    print("wrote", OUT)


if __name__ == "__main__":
    main()
