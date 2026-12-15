// QuailChess: a from-scratch UCI chess engine in one C++20 file.
// Build: g++ -std=c++20 -O2 quail.cpp -o quail
//
// Board: bitboards + mailbox, copy-make. Sliding attacks: magic bitboards whose
// magic numbers are searched at startup. Search: iterative deepening, PVS,
// aspiration windows, transposition table, quiescence with SEE, null move,
// late move reductions/pruning, futility, singular extensions, killers,
// counter moves, history + continuation history. Eval: tapered, Texel-tuned
// weights (MG/EG tables below).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
using namespace std;
typedef uint64_t U64;
typedef uint16_t Move;  // from | to << 6 | promo << 12 (promo: 1 N, 2 B, 3 R, 4 Q)

enum { P, N, B, R, Q, K, NONE };
const U64 FA = 0x0101010101010101ULL, FH = FA << 7;
// g++ builtins: same code as std::popcount/countr_zero, but they also compile when g++ defaults to C++17
static inline int lsb(U64 b) { return b ? __builtin_ctzll(b) : 64; }
static inline int cnt(U64 b) { return __builtin_popcountll(b); }
static inline U64 bit(int s) { return 1ULL << s; }
template <class T> static inline T clampv(T v, T lo, T hi) { return v < lo ? lo : v > hi ? hi : v; }
static inline int mfrom(Move m) { return m & 63; }
static inline int mto(Move m) { return (m >> 6) & 63; }
static inline int mpromo(Move m) { return m >> 12; }

// ================================================================ attack tables
U64 KN[64], KG[64], PA[2][64], LINE[64][64], BETW[64][64];
struct Magic {
    U64 mask, magic, *att;
    int shift;
};
Magic RM[64], BM[64];
U64 RT[102400], BT[5248];
const int RD[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}}, BD[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};

U64 rng = 0x51A1C0FFEE123457ULL;
U64 rnd() {  // xorshift64
    rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17;
    return rng;
}

// Slow ray walk, used only to build the tables.
U64 slide(int s, U64 occ, const int d[4][2]) {
    U64 a = 0;
    for (int i = 0; i < 4; i++)
        for (int f = s % 8 + d[i][0], r = s / 8 + d[i][1]; f >= 0 && f < 8 && r >= 0 && r < 8; f += d[i][0], r += d[i][1]) {
            a |= bit(r * 8 + f);
            if (occ & bit(r * 8 + f)) break;
        }
    return a;
}

inline U64 ratt(int s, U64 o) { const Magic &m = RM[s]; return m.att[((o & m.mask) * m.magic) >> m.shift]; }
inline U64 batt(int s, U64 o) { const Magic &m = BM[s]; return m.att[((o & m.mask) * m.magic) >> m.shift]; }

// Magic multipliers: found by the trial search below (run once, then stored so startup is instant).
// If a stored number ever fails the check, the search runs again for that square.
//@MAGICS-BEGIN
const U64 RMAGIC[64] = {
    0x8080002080400012ULL,0x40001000402000ULL,0x10800c2000801000ULL,0x880100108000480ULL,
    0x1480080004000280ULL,0x200048802000110ULL,0x2080210040800200ULL,0x200110400204082ULL,
    0x2000802080004000ULL,0x2400120025000ULL,0x802000801000ULL,0x841000821031001ULL,
    0x8801000408010010ULL,0x11a000510020008ULL,0x901000100020004ULL,0x803080014b00ULL,
    0x2000888000400021ULL,0x4090014002200040ULL,0x4100828010026000ULL,0x8028048010008009ULL,
    0x1001010008020410ULL,0x22808004000200ULL,0x1000040010812208ULL,0x8020000488124ULL,
    0x88a802080144000ULL,0x400080200080ULL,0x8000100080802000ULL,0x1010900201001ULL,
    0x888050100100800ULL,0x5404004040020100ULL,0x3000100400810228ULL,0x104100010004807aULL,
    0x45400024800080ULL,0x200208101004000ULL,0x848200441001100ULL,0x21800802801000ULL,
    0x410080082800400ULL,0xc182040080800200ULL,0x10020001010004ULL,0x220c008042000401ULL,
    0x3004400c82298000ULL,0x8000200040008080ULL,0x46001080420022ULL,0x800100008008080ULL,
    0x8204080004008080ULL,0x8a02000400808002ULL,0x185900122440008ULL,0x4100820004ULL,
    0x200024800c410100ULL,0x400200040088480ULL,0x802008048201200ULL,0x40900081080280ULL,
    0xc0040080080080ULL,0x4012001004090200ULL,0x800011008621400ULL,0x401800041000080ULL,
    0x506580024101ULL,0x4021008498400061ULL,0x2000400b0013ULL,0x1e01944a0100101ULL,
    0x203000402080011ULL,0x8003000400088261ULL,0x4860288a0801100cULL,0x8004c3040c8822ULL};
const U64 BMAGIC[64] = {
    0x704010218020080ULL,0x320010202044480ULL,0x104086085021000ULL,0x4404080262004ULL,
    0x401104010800050ULL,0x8221010000200ULL,0x8080820842400088ULL,0x800a191801900504ULL,
    0x822040080224004aULL,0x5000041882040a20ULL,0x82214002500ULL,0x8009140d000020ULL,
    0x146040420002c00ULL,0x290120501008ULL,0x10000c0118421200ULL,0xd00109218020200ULL,
    0x4a0800a02442808ULL,0x860001082420040ULL,0x42061000801100ULL,0x448040104190020ULL,
    0x1001011190401803ULL,0x14801808900802ULL,0x1004088044148402ULL,0x2004022110420ULL,
    0x20081205d00402ULL,0x382040a5113200ULL,0x401500008012840ULL,0x20104008004040ULL,
    0x421001001004008ULL,0x2001210002004100ULL,0x2520410480200ULL,0x20010201b0404400ULL,
    0x198422a00c01801ULL,0x840880900208200ULL,0x4040108809d00040ULL,0x400600500080090ULL,
    0x4408020400401010ULL,0x8260060880104804ULL,0x4090040468808210ULL,0x510200a202002212ULL,
    0x1208042b88002002ULL,0x42011082000800ULL,0x8310803003800ULL,0x48802093018801ULL,
    0x408a080100401400ULL,0x2082500a02000021ULL,0x488010810910218ULL,0x491140102580200ULL,
    0x1000880109200800ULL,0x404210906020ULL,0x80410080900808ULL,0x480801442020000ULL,
    0x18a00405040840ULL,0x280200430008208ULL,0x8050841004204200ULL,0x4805301400408000ULL,
    0x80420880801100cULL,0x106000a10c101501ULL,0x5222d1000ULL,0x40180148420220ULL,
    0x2801003010220220ULL,0xc89084024080231ULL,0xc010082008420040ULL,0x8421002082100ULL};
//@MAGICS-END
void initMagics(Magic *M, U64 *table, const int d[4][2], const U64 *known) {
    static U64 occ[4096], ref[4096];
    static int used[4096], epoch = 0;
    U64 *p = table;
    for (int s = 0; s < 64; s++) {
        U64 edges = ((FA | FH) & ~(FA << (s % 8))) | ((0xFFULL | 0xFFULL << 56) & ~(0xFFULL << (s / 8 * 8)));
        Magic &m = M[s];
        m.mask = slide(s, 0, d) & ~edges;
        m.shift = 64 - cnt(m.mask);
        m.att = p;
        int n = 0;
        U64 b = 0;
        do ref[n] = slide(s, b, d), occ[n++] = b, b = (b - m.mask) & m.mask;
        while (b);
        for (bool ok = false, first = true; !ok; first = false) {
            m.magic = first && known[s] ? known[s] : rnd() & rnd() & rnd();
            if (cnt((m.mask * m.magic) >> 56) < 6) continue;
            epoch++, ok = true;
            for (int i = 0; i < n && ok; i++) {
                U64 idx = (occ[i] * m.magic) >> m.shift;
                if (used[idx] != epoch) used[idx] = epoch, p[idx] = ref[i];
                else if (p[idx] != ref[i]) ok = false;
            }
        }
        p += n;
    }
}

U64 ZP[2][6][64], ZS, ZC[16], ZE[8];
int CRM[64];  // castling rights kept when a move touches this square

void initTables() {
    for (int s = 0; s < 64; s++) {
        int f = s % 8, r = s / 8;
        const int kn[8][2] = {{1, 2}, {2, 1}, {2, -1}, {1, -2}, {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}};
        for (auto &d : kn)
            if (f + d[0] >= 0 && f + d[0] < 8 && r + d[1] >= 0 && r + d[1] < 8) KN[s] |= bit((r + d[1]) * 8 + f + d[0]);
        for (int df = -1; df <= 1; df++)
            for (int dr = -1; dr <= 1; dr++)
                if ((df || dr) && f + df >= 0 && f + df < 8 && r + dr >= 0 && r + dr < 8) KG[s] |= bit((r + dr) * 8 + f + df);
        if (r < 7) PA[0][s] = (f > 0 ? bit(s + 7) : 0) | (f < 7 ? bit(s + 9) : 0);
        if (r > 0) PA[1][s] = (f > 0 ? bit(s - 9) : 0) | (f < 7 ? bit(s - 7) : 0);
        CRM[s] = 15;
    }
    CRM[0] = 13, CRM[4] = 12, CRM[7] = 14, CRM[56] = 7, CRM[60] = 3, CRM[63] = 11;
    initMagics(RM, RT, RD, RMAGIC);
    initMagics(BM, BT, BD, BMAGIC);
    for (int a = 0; a < 64; a++)
        for (int b = 0; b < 64; b++)
            for (auto d : {RD, BD})
                if (a != b && (slide(a, 0, d) & bit(b))) {
                    LINE[a][b] = (slide(a, 0, d) & slide(b, 0, d)) | bit(a) | bit(b);
                    BETW[a][b] = slide(a, bit(b), d) & slide(b, bit(a), d);
                }
    for (auto &c : ZP)
        for (auto &p : c)
            for (auto &z : p) z = rnd();
    ZS = rnd();
    for (auto &z : ZC) z = rnd();
    for (auto &z : ZE) z = rnd();
}

// ================================================================ board
struct Board {
    U64 bb[6], cb[2], key;
    uint8_t mb[64];
    int stm, ep, cr, half;  // side to move (0 white), en-passant square or -1, castling rights (1 K 2 Q 4 k 8 q)

    U64 occ() const { return cb[0] | cb[1]; }
    U64 pcs(int p, int c) const { return bb[p] & cb[c]; }
    int ksq(int c) const { return lsb(pcs(K, c)); }
    int colorOn(int s) const { return (cb[0] >> s) & 1 ? 0 : 1; }
    U64 attackersTo(int s, U64 o) const {
        return ((KN[s] & bb[N]) | (KG[s] & bb[K]) | (batt(s, o) & (bb[B] | bb[Q])) | (ratt(s, o) & (bb[R] | bb[Q])) |
                (PA[1][s] & bb[P] & cb[0]) | (PA[0][s] & bb[P] & cb[1])) & o;
    }
    bool attacked(int s, int by, U64 o) const { return attackersTo(s, o) & cb[by]; }
    bool inCheck() const { return attacked(ksq(stm), stm ^ 1, occ()); }
    void put(int p, int c, int s) { bb[p] |= bit(s), cb[c] |= bit(s), mb[s] = p, key ^= ZP[c][p][s]; }
    void rem(int s) {
        int p = mb[s], c = colorOn(s);
        bb[p] ^= bit(s), cb[c] ^= bit(s), mb[s] = NONE, key ^= ZP[c][p][s];
    }
    void setEp(int e) {  // only when a pawn can actually capture there (keeps the hash exact)
        ep = -1;
        if (e >= 0 && (PA[stm ^ 1][e] & pcs(P, stm))) ep = e, key ^= ZE[e & 7];
    }
    void make(Move m) {
        int f = mfrom(m), t = mto(m), pr = mpromo(m), p = mb[f], c = stm;
        if (ep >= 0) key ^= ZE[ep & 7];
        half++;
        if (mb[t] != NONE) rem(t), half = 0;
        if (p == P) {
            half = 0;
            if (t == ep && (f & 7) != (t & 7)) rem(t ^ 8);
        }
        rem(f);
        put(pr ? pr : p, c, t);
        if (p == K && abs(t - f) == 2) {
            rem(t > f ? t + 1 : t - 2);
            put(R, c, t > f ? t - 1 : t + 1);
        }
        key ^= ZC[cr], cr &= CRM[f] & CRM[t], key ^= ZC[cr];
        stm ^= 1, key ^= ZS;
        setEp(p == P && abs(t - f) == 16 ? (f + t) / 2 : -1);
    }
    void makeNull() {
        if (ep >= 0) key ^= ZE[ep & 7];
        ep = -1, stm ^= 1, key ^= ZS;
    }
};

const string START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

int sqOf(const string &s) {
    if (s.size() < 2 || s[0] < 'a' || s[0] > 'h' || s[1] < '1' || s[1] > '8') return -1;
    return (s[1] - '1') * 8 + s[0] - 'a';
}

bool setFen(Board &out, const string &fen) {
    istringstream ss(fen);
    string pl, st = "w", ca = "-", eps = "-";
    int half = 0;
    ss >> pl >> st >> ca >> eps >> half;
    Board b;
    memset(&b, 0, sizeof b);
    memset(b.mb, NONE, 64);
    int s = 56;
    for (char ch : pl) {
        if (ch == '/') s -= 16;
        else if (ch >= '1' && ch <= '8') s += ch - '0';
        else {
            const char *pc = strchr("PNBRQKpnbrqk", ch);
            if (!pc || s < 0 || s > 63) return false;
            int i = pc - "PNBRQKpnbrqk";
            b.put(i % 6, i / 6, s++);
        }
    }
    if (cnt(b.pcs(K, 0)) != 1 || cnt(b.pcs(K, 1)) != 1 || (b.bb[P] & 0xFF000000000000FFULL)) return false;
    b.stm = st == "b";
    if (b.stm) b.key ^= ZS;
    for (char ch : ca) {
        const char *c = strchr("KQkq", ch);
        if (!c) continue;
        int i = c - "KQkq", ks = i < 2 ? 4 : 60, rs = (i < 2 ? 0 : 56) + (i % 2 ? 0 : 7);
        if (b.mb[ks] == K && b.colorOn(ks) == i / 2 && b.mb[rs] == R && b.colorOn(rs) == i / 2) b.cr |= 1 << i;
    }
    b.key ^= ZC[b.cr];
    b.half = max(half, 0);
    b.setEp(sqOf(eps));
    if (b.attacked(b.ksq(b.stm ^ 1), b.stm, b.occ())) return false;  // side not to move is in check
    out = b;
    return true;
}

string moveStr(Move m) {
    string s = {char('a' + mfrom(m) % 8), char('1' + mfrom(m) / 8), char('a' + mto(m) % 8), char('1' + mto(m) / 8)};
    if (mpromo(m)) s += "nbrq"[mpromo(m) - 1];
    return s;
}

// ================================================================ move generation
struct MoveList {
    Move m[256];
    int s[256], n = 0;
    void add(int f, int t, int pr = 0) { m[n++] = Move(f | t << 6 | pr << 12); }
};

// Legal moves. qs = captures (incl. EP, all promotions) + quiet queen promotions only.
void genMoves(const Board &b, MoveList &ml, bool qs) {
    MoveList pl;
    int c = b.stm, ks = b.ksq(c);
    U64 us = b.cb[c], them = b.cb[c ^ 1], occ = us | them, target = qs ? them : ~us;
    for (U64 x = b.pcs(P, c); x; x &= x - 1) {
        int s = lsb(x), up = c ? -8 : 8, t = s + up, rel = c ? 7 - s / 8 : s / 8;
        if (!(occ & bit(t))) {
            if (rel == 6) {
                for (int pr = qs ? 4 : 1; pr <= 4; pr++) pl.add(s, t, pr);
            } else if (!qs) {
                pl.add(s, t);
                if (rel == 1 && !(occ & bit(t + up))) pl.add(s, t + up);
            }
        }
        for (U64 a = PA[c][s] & them; a; a &= a - 1) {
            if (rel == 6)
                for (int pr = 1; pr <= 4; pr++) pl.add(s, lsb(a), pr);
            else pl.add(s, lsb(a));
        }
        if (b.ep >= 0 && (PA[c][s] & bit(b.ep))) pl.add(s, b.ep);
    }
    for (int p = N; p <= K; p++)
        for (U64 x = b.pcs(p, c); x; x &= x - 1) {
            int s = lsb(x);
            U64 a = p == N ? KN[s] : p == B ? batt(s, occ) : p == R ? ratt(s, occ) : p == Q ? batt(s, occ) | ratt(s, occ) : KG[s];
            for (a &= target; a; a &= a - 1) pl.add(s, lsb(a));
        }
    if (!qs) {
        int base = c ? 56 : 0;
        auto safe = [&](int s) { return !b.attacked(base + s, c ^ 1, occ); };
        if ((b.cr & (c ? 4 : 1)) && !(occ & (bit(base + 5) | bit(base + 6))) && safe(4) && safe(5) && safe(6)) pl.add(base + 4, base + 6);
        if ((b.cr & (c ? 8 : 2)) && !(occ & (bit(base + 1) | bit(base + 2) | bit(base + 3))) && safe(4) && safe(3) && safe(2))
            pl.add(base + 4, base + 2);
    }
    // legality filter: pins, king moves, and a full test when in check or for en passant
    bool chk = b.attacked(ks, c ^ 1, occ);
    U64 pinned = 0;
    for (U64 sn = ((ratt(ks, them) & (b.bb[R] | b.bb[Q])) | (batt(ks, them) & (b.bb[B] | b.bb[Q]))) & them; sn; sn &= sn - 1) {
        U64 btw = BETW[ks][lsb(sn)] & occ;
        if (cnt(btw) == 1) pinned |= btw & us;
    }
    for (int i = 0; i < pl.n; i++) {
        Move m = pl.m[i];
        int f = mfrom(m), t = mto(m);
        bool ok;
        if (f == ks) ok = abs(t - f) == 2 || !b.attacked(t, c ^ 1, occ ^ bit(f));
        else if (chk || (t == b.ep && b.mb[f] == P)) {
            Board x = b;
            x.make(m);
            ok = !x.attacked(ks, c ^ 1, x.occ());
        } else ok = !(pinned & bit(f)) || (LINE[f][ks] & bit(t));
        if (ok) ml.m[ml.n++] = m;
    }
}

U64 perft(const Board &b, int d) {
    MoveList ml;
    genMoves(b, ml, false);
    if (d <= 1) return d == 1 ? ml.n : 1;
    U64 n = 0;
    for (int i = 0; i < ml.n; i++) {
        Board c = b;
        c.make(ml.m[i]);
        n += perft(c, d - 1);
    }
    return n;
}

// ================================================================ evaluation
// Texel-tuned weights (tuned from plain material values on the public Zurichess quiet-labeled set). Index layout: 0-383 piece-square incl. piece values (a8 first, white reads sq^56),
// 384 bishop pair, 385 doubled, 386 isolated, 387-394 passed by rank, 395/396 rook open/semi-open,
// 397-400 linear mobility, 401 king attack, 402 tempo, 403 king shield, 404-406 pawn threats,
// 407 minor threatens major, 408 rook on 7th, 409 supported pawn, 410 phalanx, 411 blocked passer,
// 412 king on open file, 413-478 mobility tables, 479/480 outposts, 481 hanging, 482-485 safe checks,
// 486/487 passer king distances, 488-527 king attack units.
//@PARAMS-BEGIN
const int MG[528] = {
100,100,100,100,100,100,100,100,181,100,112,154,160,160,66,67,117,114,140,123,147,198,136,105,105,98,103,113,116,124,93,89,
89,81,104,117,111,112,89,88,81,78,91,87,96,87,104,85,85,89,93,100,94,128,124,90,100,100,100,100,100,100,100,100,
159,280,303,276,385,243,212,241,307,316,402,363,458,398,388,344,345,357,367,406,391,476,389,376,375,381,369,408,376,395,365,403,
369,380,385,386,401,403,390,371,349,363,375,388,393,385,396,358,355,339,367,385,387,373,376,377,336,357,342,376,370,373,354,334,
341,334,335,257,268,321,371,348,330,336,348,345,318,435,327,389,356,348,397,354,418,429,404,384,342,376,362,397,389,371,387,370,
371,360,377,388,402,373,383,373,384,394,385,377,386,393,386,390,362,394,387,377,389,402,418,391,378,375,373,375,373,359,379,381,
575,601,616,615,642,674,646,580,505,496,529,553,516,577,590,549,579,564,566,590,619,626,646,598,542,569,569,597,568,589,596,589,
544,544,544,557,560,559,582,565,546,558,565,575,579,571,594,565,539,558,559,572,575,578,584,520,564,573,582,588,595,594,559,568,
1005,1019,1079,1078,1063,1063,1058,1043,1034,1014,1023,1000,962,1053,1024,1157,1048,1040,1065,1059,1095,1067,1121,1049,1054,1069,1052,1041,1061,1057,1069,1073,
1061,1060,1066,1054,1073,1071,1084,1075,1061,1071,1066,1075,1075,1083,1095,1089,1070,1079,1083,1090,1095,1107,1109,1084,1074,1077,1090,1090,1090,1080,1073,1081,
103,74,118,57,98,126,42,35,45,143,106,85,56,121,33,-27,63,191,97,133,56,125,130,-7,14,69,80,46,28,47,41,-24,
5,63,49,-29,12,-22,-2,-66,3,55,-7,-20,-16,-9,16,-34,23,-16,-6,-54,-37,-17,18,4,-72,1,-17,-64,-13,-47,5,-4,
30,-1,-13,0,30,21,3,21,11,34,0,42,13,-5,-15,-6,-6,0,42,13,62,67,52,41,57,18,7,-17,-22,39,73,92,
105,120,131,142,155,167,-2,27,55,79,102,121,139,160,178,201,214,253,204,286,36,56,66,77,83,95,104,112,122,130,137,146,
163,155,211,234,249,258,266,273,281,288,294,303,314,318,326,335,343,353,352,357,368,377,393,403,433,415,582,552,369,634,355,37,
47,-24,103,27,74,36,6,-10,0,0,6,0,24,3,26,9,-1,30,32,50,49,59,91,46,137,83,94,268,117,172,267,257,
474,138,149,943,381,759,416,382,491,574,940,275,604,-70,1,294};
const int EG[528] = {
100,100,100,100,100,100,100,100,186,207,196,163,155,166,212,193,107,105,93,73,66,64,86,96,95,91,84,73,75,76,91,85,
83,87,72,68,71,72,81,73,79,78,77,82,82,81,70,70,83,83,85,82,88,80,69,69,100,100,100,100,100,100,100,100,
273,244,264,280,260,269,270,220,267,282,263,277,253,260,258,252,263,272,299,291,284,271,262,258,276,280,300,298,304,293,286,260,
270,276,298,297,300,284,267,274,264,282,283,296,295,276,262,264,263,275,271,275,273,278,267,258,244,263,278,280,273,276,266,274,
282,279,278,297,289,283,277,285,281,296,283,279,292,270,295,253,285,290,286,298,284,290,283,278,288,286,293,296,296,292,274,275,
274,285,296,291,292,295,274,276,268,282,289,293,294,286,276,270,281,268,274,284,282,274,269,264,267,278,280,281,284,287,268,274,
504,492,490,487,483,472,484,494,503,516,505,498,503,493,485,490,498,505,499,495,486,489,482,486,504,493,501,491,497,496,489,488,
498,499,503,501,499,494,483,484,491,489,485,487,483,482,471,479,492,489,498,486,485,483,482,490,492,487,485,486,476,477,488,470,
908,911,884,907,905,921,872,920,896,909,917,963,958,969,935,819,867,895,911,910,930,916,884,903,877,900,905,946,933,933,903,889,
883,895,905,927,912,898,897,885,846,874,904,888,896,885,892,861,881,872,869,878,871,825,821,862,857,861,858,851,863,843,845,845,
-51,-22,-30,-15,-18,-13,-7,-36,-19,-12,-12,-12,-4,1,17,9,-21,-14,-7,-15,1,6,10,11,-26,-11,-3,3,5,9,8,4,
-24,-11,3,16,12,18,7,5,-15,-8,11,17,18,18,7,6,-13,7,11,24,23,22,11,-2,-4,-6,7,10,-4,15,-9,-32,
52,-14,-2,0,-38,-21,14,45,115,89,0,-7,10,1,5,2,0,0,25,-7,7,-33,-19,7,1,12,3,-35,1,-99,-58,-37,
-32,-34,-28,-32,-37,-57,-43,-29,-21,-18,-18,-15,-13,-21,-23,-35,-37,-57,-25,-74,-45,-28,-25,-22,-16,-14,-12,-9,-9,-8,-7,-5,
-5,-6,-31,-113,-102,-96,-83,-70,-42,-37,-16,-16,-11,-1,6,1,10,8,16,22,16,14,6,-1,-17,-25,-118,-108,-16,-167,-34,14,
-6,-12,-6,13,-6,3,-12,19,0,0,0,-17,-5,5,-10,9,2,-4,14,-6,-15,-17,-10,5,-30,23,-44,-146,-7,-51,-98,-53,
-291,-26,199,-647,267,-469,368,116,-247,323,-707,194,122,1,265,166};
//@PARAMS-END

const int PHASE[6] = {0, 1, 1, 2, 4, 0}, MOBC[4] = {4, 6, 6, 12}, KAW[4] = {2, 2, 3, 5}, MOBMAX[4] = {8, 13, 14, 27},
          IMOB[4] = {413, 422, 436, 451};

// Search and time-management settings (tunable with setoption for SPSA; defaults = v9).
int RFP = 90, FUT = 120, LMPB = 3, SEEM = 100, NMPB = 3, NMPD = 6, LMRB = 75, LMRD = 225, ASPW = 30, SEM = 20,
    TMDIV = 30, TMINC = 75, TMSOFT = 50, TMHARD = 3, STUP = 160, STD4 = 50, STD2 = 75;
struct Tunable {
    const char *name;
    int *v;
} TUNE[] = {{"RFP", &RFP},     {"FUT", &FUT},       {"LMPB", &LMPB},     {"SEEM", &SEEM},     {"NMPB", &NMPB},   {"NMPD", &NMPD},
            {"LMRB", &LMRB},   {"LMRD", &LMRD},     {"ASPW", &ASPW},     {"SEM", &SEM},       {"TMDIV", &TMDIV}, {"TMINC", &TMINC},
            {"TMSOFT", &TMSOFT}, {"TMHARD", &TMHARD}, {"STUP", &STUP},     {"STD4", &STD4},     {"STD2", &STD2}};

int optContempt = 0;  // draws count as -optContempt for the side we play
bool optMopUp = false, optScale = false;

U64 pawnAtt(U64 p, bool white) {
    return white ? ((p & ~FA) << 7) | ((p & ~FH) << 9) : ((p & ~FA) >> 9) | ((p & ~FH) >> 7);
}
U64 adjFiles(int f) { return (f > 0 ? FA << (f - 1) : 0) | (f < 7 ? FA << (f + 1) : 0); }
int cheb(int a, int b) { return max(abs(a % 8 - b % 8), abs(a / 8 - b / 8)); }

U64 attackMap(const Board &b, int c, U64 occ) {
    U64 us = b.cb[c], a = pawnAtt(b.bb[P] & us, c == 0) | KG[b.ksq(c)];
    for (U64 x = b.bb[N] & us; x; x &= x - 1) a |= KN[lsb(x)];
    for (U64 x = (b.bb[B] | b.bb[Q]) & us; x; x &= x - 1) a |= batt(lsb(x), occ);
    for (U64 x = (b.bb[R] | b.bb[Q]) & us; x; x &= x - 1) a |= ratt(lsb(x), occ);
    return a;
}

// Score from the side to move's point of view, in centipawns.
int evaluate(const Board &b) {
    int mg = 0, eg = 0, phase = 0;
    auto add = [&](int i, int c) { mg += MG[i] * c, eg += EG[i] * c; };
    U64 occ = b.occ(), pawns = b.bb[P], am[2] = {attackMap(b, 0, occ), attackMap(b, 1, occ)};
    for (int c = 0; c < 2; c++) {
        int sign = c ? -1 : 1;
        bool white = !c;
        U64 ourAtt = am[c], theirAtt = am[c ^ 1], us = b.cb[c], them = b.cb[c ^ 1], op = pawns & us, tp = pawns & them;

        for (int p = 0; p < 6; p++)  // piece-square + material
            for (U64 x = b.bb[p] & us; x; x &= x - 1) add(p * 64 + (white ? lsb(x) ^ 56 : lsb(x)), sign), phase += PHASE[p];
        if (cnt(b.bb[B] & us) >= 2) add(384, sign);

        for (int f = 0; f < 8; f++) {  // doubled / isolated
            int n = cnt(op & (FA << f));
            if (n > 1) add(385, sign * (n - 1));
            if (n > 0 && !(op & adjFiles(f))) add(386, sign * n);
        }
        int ok = b.ksq(c), tk = b.ksq(c ^ 1);
        for (U64 x = op; x; x &= x - 1) {  // passed pawns
            int sq = lsb(x), f = sq % 8, r = sq / 8;
            U64 ahead = white ? (r < 7 ? ~0ULL << (8 * (r + 1)) : 0) : (1ULL << (8 * r)) - 1;
            if (tp & ((FA << f) | adjFiles(f)) & ahead) continue;
            add(387 + (white ? r : 7 - r), sign);
            int front = white ? sq + 8 : sq - 8;
            if (front >= 0 && front < 64) {
                if (them & bit(front)) add(411, sign);
                add(486, sign * cheb(ok, front));
                add(487, sign * cheb(tk, front));
            }
        }
        U64 opa = pawnAtt(op, white);
        add(409, sign * cnt(op & opa));
        add(410, sign * cnt(op & (((op & ~FH) << 1) | ((op & ~FA) >> 1))));
        U64 tMinors = (b.bb[N] | b.bb[B]) & them, tRooks = b.bb[R] & them, tQueens = b.bb[Q] & them;
        add(404, sign * cnt(opa & tMinors));
        add(405, sign * cnt(opa & tRooks));
        add(406, sign * cnt(opa & tQueens));

        int kf = ok % 8, kr = ok / 8;  // own king: pawn shield, open file
        U64 shield = 0;
        for (int df = -1; df <= 1; df++)
            for (int dr = 1; dr <= 2; dr++) {
                int f = kf + df, r = white ? kr + dr : kr - dr;
                if (f >= 0 && f < 8 && r >= 0 && r < 8) shield |= bit(r * 8 + f);
            }
        add(403, sign * cnt(op & shield));
        if (!(op & (FA << kf))) add(412, sign);

        for (U64 x = b.bb[R] & us; x; x &= x - 1) {  // rooks
            int s = lsb(x), f = s % 8;
            if ((white ? s / 8 : 7 - s / 8) == 6) add(408, sign);
            if (!(pawns & (FA << f))) add(395, sign);
            else if (!(op & (FA << f))) add(396, sign);
        }
        for (int p = N; p <= B; p++)  // outposts
            for (U64 x = b.bb[p] & us & opa; x; x &= x - 1) {
                int sq = lsb(x), f = sq % 8, r = sq / 8, rel = white ? r : 7 - r;
                if (rel < 3 || rel > 5) continue;
                U64 ahead = white ? ~0ULL << (8 * (r + 1)) : (1ULL << (8 * r)) - 1;
                if (!(tp & adjFiles(f) & ahead)) add(p == N ? 479 : 480, sign);
            }
        add(481, sign * cnt(us & ~pawns & ~b.bb[K] & theirAtt & ~ourAtt));  // hanging

        // mobility, threats, safe checks, king attack
        U64 theirK = b.bb[K] & them, checkSafe = ~us & ~theirAtt, zone = KG[tk] | theirK, safe = ~(us | pawnAtt(tp, !white));
        U64 cs[4] = {KN[tk], batt(tk, occ), ratt(tk, occ), batt(tk, occ) | ratt(tk, occ)};
        int attackers = 0, units = 0;
        for (int i = 0; i < 4; i++)
            for (U64 x = b.bb[N + i] & us; x; x &= x - 1) {
                int s = lsb(x);
                U64 a = i == 0 ? KN[s] : i == 1 ? batt(s, occ) : i == 2 ? ratt(s, occ) : batt(s, occ) | ratt(s, occ);
                int mob = cnt(a & safe);
                add(397 + i, sign * (mob - MOBC[i]));
                add(IMOB[i] + min(mob, MOBMAX[i]), sign);
                if (i < 2) add(407, sign * cnt(a & (tRooks | tQueens)));
                int sc = cnt(a & cs[i] & checkSafe);
                if (sc) add(482 + i, sign * sc);
                int z = cnt(a & zone);
                if (z) attackers++, units += KAW[i] * z;
            }
        if (attackers >= 2 && (b.bb[Q] & us)) add(401, sign * min(units * units, 250));
        if (attackers >= 1) add(488 + min(units, 39), sign);
    }
    add(402, b.stm == 0 ? 1 : -1);
    phase = min(phase, 24);
    int w = (mg * phase + eg * (24 - phase)) / 24;
    // mop-up: against a bare king, drive it to the edge and bring our king closer, so the mate actually happens
    for (int c = 0; c < 2 && optMopUp; c++)
        if (b.cb[c ^ 1] == b.pcs(K, c ^ 1) && (b.pcs(R, c) | b.pcs(Q, c) || cnt(b.pcs(B, c) | b.pcs(N, c)) >= 2)) {
            int lk = b.ksq(c ^ 1), wk = b.ksq(c), lf = lk % 8, lr = lk / 8;
            int edge = max(3 - lf, lf - 4) + max(3 - lr, lr - 4), near = 14 - abs(lf - wk % 8) - abs(lr - wk / 8);
            w += (c ? -1 : 1) * (200 + 20 * edge + 6 * near);
        }
    if (optScale && w) {  // being ahead is worth less when the extra material cannot win
        int st = w > 0 ? 0 : 1, wk = st ^ 1;
        auto npm = [&](int c) { return 320 * cnt(b.pcs(N, c)) + 330 * cnt(b.pcs(B, c)) + 500 * cnt(b.pcs(R, c)) + 900 * cnt(b.pcs(Q, c)); };
        U64 light = 0x55AA55AA55AA55AAULL;
        if (!b.pcs(P, st) && b.cb[wk] == b.pcs(K, wk) && b.cb[st] == (b.pcs(K, st) | b.pcs(N, st)))
            w /= 16;  // knights alone cannot force mate
        else if (!b.pcs(P, st) && npm(st) - npm(wk) <= 330)
            w /= 4;  // no pawns and at most a minor piece up: usually a draw
        else if (!(b.bb[N] | b.bb[R] | b.bb[Q]) && cnt(b.pcs(B, 0)) == 1 && cnt(b.pcs(B, 1)) == 1 &&
                 !(b.pcs(B, 0) & light) != !(b.pcs(B, 1) & light))
            w /= 2;  // opposite-coloured bishops
    }
    return b.stm == 0 ? w : -w;
}

// Dead draws: K v K, K+minor v K.
bool insufficient(const Board &b) { return !(b.bb[P] | b.bb[R] | b.bb[Q]) && cnt(b.bb[N] | b.bb[B]) <= 1; }

bool nonPawn(const Board &b) { return b.cb[b.stm] & (b.bb[N] | b.bb[B] | b.bb[R] | b.bb[Q]); }

// ================================================================ search
const int INF = 32000, MATE = 30000, MAXPLY = 128, VAL[6] = {100, 320, 330, 500, 900, 0},
          SEEV[6] = {100, 320, 330, 500, 900, 20000};
enum { EXACT = 1, LOWER = 2, UPPER = 3 };
struct TTE {
    U64 key;
    Move mv;
    int16_t score;
    int8_t depth;
    uint8_t bound;  // 0 = empty
};
TTE *tt;
U64 ttMask, ttMb = 64;
void ttResize(long long mb) {  // calloc: the OS hands out zeroed pages lazily, so this is instant
    size_t n = 1024;
    while (n * 2 * sizeof(TTE) <= (size_t)max(mb, 1LL) << 20) n *= 2;
    free(tt);
    tt = (TTE *)calloc(n, sizeof(TTE));
    ttMask = n - 1, ttMb = mb;
}

struct ECE {
    U64 k;
    int v;
};
vector<ECE> ecache(1 << 18);
Move killers[MAXPLY][2], counterMv[64][64], excluded[MAXPLY];
int hist[64][64], lmrT[64][64];
vector<int> cont(768 * 384);
vector<U64> rep;  // hashes since the last irreversible move: game history + search path
size_t repFloor;
U64 nodes, limNodes;
int limDepth;
long long softMs, hardMs;
bool stopped;
chrono::steady_clock::time_point t0;

long long elapsed() { return chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now() - t0).count(); }

void clearAll() {
    ttResize(ttMb);
    fill(ecache.begin(), ecache.end(), ECE{});
    fill(cont.begin(), cont.end(), 0);
    memset(killers, 0, sizeof killers), memset(counterMv, 0, sizeof counterMv), memset(hist, 0, sizeof hist);
}

int staticEval(const Board &b) {
    ECE &e = ecache[b.key & (ecache.size() - 1)];
    if (e.k != b.key) e = {b.key, evaluate(b)};
    return e.v;
}

bool timeUp() {
    if ((nodes & 1023) == 0 && (nodes >= limNodes || elapsed() >= hardMs)) stopped = true;
    return stopped;
}

bool isRep(U64 key) {
    for (long i = (long)rep.size() - 2; i >= (long)repFloor; i -= 2)
        if (rep[i] == key) return true;
    return false;
}

bool isEp(const Board &b, Move m) { return b.mb[mfrom(m)] == P && mfrom(m) % 8 != mto(m) % 8 && b.mb[mto(m)] == NONE; }
bool isCap(const Board &b, Move m) { return b.mb[mto(m)] != NONE || isEp(b, m); }

int mvvLva(const Board &b, Move m) {
    int victim = b.mb[mto(m)] != NONE ? VAL[b.mb[mto(m)]] : isEp(b, m) ? 100 : 0;
    return victim * 10 - VAL[b.mb[mfrom(m)]] / 10 + (mpromo(m) ? VAL[mpromo(m)] : 0);
}

// Static exchange evaluation: material result of the capture sequence on the target square.
int see(const Board &b, Move m) {
    int f = mfrom(m), t = mto(m), gain[34] = {0}, d = 0, ap = b.mb[f], side = b.stm;
    U64 occ = b.occ(), from = bit(f);
    if (b.mb[t] != NONE) gain[0] = SEEV[b.mb[t]];
    else if (isEp(b, m)) occ ^= bit((f & ~7) | (t & 7)), gain[0] = 100;
    if (mpromo(m)) gain[0] += SEEV[mpromo(m)] - 100, ap = mpromo(m);
    while (++d < 33) {
        gain[d] = SEEV[ap] - gain[d - 1];
        if (max(-gain[d - 1], gain[d]) < 0) break;
        occ ^= from, side ^= 1;
        U64 att = b.attackersTo(t, occ) & b.cb[side];
        if (!att) break;
        for (ap = 0; !(att & b.bb[ap]); ap++);
        from = bit(lsb(att & b.bb[ap]));
    }
    while (--d > 0) gain[d - 1] = -max(-gain[d - 1], gain[d]);
    return gain[0];
}

int toTT(int s, int ply) { return s >= MATE - 200 ? s + ply : s <= -MATE + 200 ? s - ply : s; }
int fromTT(int s, int ply) { return s >= MATE - 200 ? s - ply : s <= -MATE + 200 ? s + ply : s; }

void ttStore(U64 key, Move mv, int score, int depth, int bound, int ply) {
    TTE &e = tt[key & ttMask];
    if (e.key == key && e.bound && e.depth > depth && bound != EXACT) return;
    e = {key, mv, (int16_t)clampv(toTT(score, ply), -32767, 32767), (int8_t)clampv(depth, -128, 127), (uint8_t)bound};
}

void pickNext(MoveList &ml, int i) {
    int best = i;
    for (int j = i + 1; j < ml.n; j++)
        if (ml.s[j] > ml.s[best]) best = j;
    swap(ml.m[i], ml.m[best]), swap(ml.s[i], ml.s[best]);
}

int orderScore(const Board &b, Move m, Move ttm, int ply) {
    if (m == ttm) return 10000000;
    if (isCap(b, m)) return (see(b, m) >= 0 ? 1000000 : -100000) + mvvLva(b, m);
    if (mpromo(m) == Q) return 900000;
    if (killers[ply][0] == m) return 800000;
    if (killers[ply][1] == m) return 799000;
    return hist[mfrom(m)][mto(m)];
}

int qsearch(const Board &b, int alpha, int beta, int ply) {
    nodes++;
    if (timeUp()) return 0;
    bool chk = b.inCheck();
    if (ply >= MAXPLY - 2) return staticEval(b);
    int best;
    MoveList ml;
    if (chk) {  // every evasion, otherwise mates are missed
        genMoves(b, ml, false);
        if (!ml.n) return -MATE + ply;
        best = -INF;
    } else {
        int stand = staticEval(b);
        if (stand >= beta) return stand;
        alpha = max(alpha, stand);
        best = stand;
        genMoves(b, ml, true);
    }
    for (int i = 0; i < ml.n; i++) ml.s[i] = mvvLva(b, ml.m[i]);
    for (int i = 0; i < ml.n; i++) {
        pickNext(ml, i);
        Move m = ml.m[i];
        if (!chk && see(b, m) < 0) continue;
        Board c = b;
        c.make(m);
        int s = -qsearch(c, -beta, -alpha, ply + 1);
        if (stopped) return 0;
        if (s > best) {
            best = s;
            if (s > alpha) {
                alpha = s;
                if (s >= beta) break;
            }
        }
    }
    return best;
}

int negamax(const Board &b, int depth, int alpha, int beta, int ply, bool allowNull, Move prev) {
    if (timeUp()) return 0;
    bool chk = b.inCheck();
    U64 key = b.key;
    if (ply > 0 && (isRep(key) || ply >= MAXPLY - 2 || (b.half >= 100 && !chk) || insufficient(b)))
        return ply & 1 ? optContempt : -optContempt;
    if (chk) depth++;
    if (depth <= 0) return qsearch(b, alpha, beta, ply);
    nodes++;
    bool pvNode = beta - alpha > 1;
    if (ply > 0) {  // mate distance pruning
        alpha = max(alpha, -MATE + ply), beta = min(beta, MATE - ply - 1);
        if (alpha >= beta) return alpha;
    }
    Move excl = excluded[ply];
    TTE e = tt[key & ttMask];
    bool hit = e.key == key && e.bound;
    if (hit && ply > 0 && !pvNode && e.depth >= depth && !excl) {
        int s = fromTT(e.score, ply);
        if (e.bound == EXACT || (e.bound == LOWER && s >= beta) || (e.bound == UPPER && s <= alpha)) return s;
    }
    Move ttm = hit ? e.mv : 0;
    int se = staticEval(b);
    if (depth >= 4 && !ttm && !excl) depth--;  // internal iterative reduction

    if (!pvNode && !chk && !excl) {
        if (depth <= 6 && se - RFP * depth >= beta && abs(beta) < MATE - 200) return se;  // reverse futility
        if (allowNull && depth >= 3 && se >= beta && nonPawn(b)) {                        // null move
            Board nb = b;
            nb.makeNull();
            rep.push_back(key);
            int s = -negamax(nb, depth - 1 - NMPB - depth / NMPD, -beta, -beta + 1, ply + 1, false, 0);
            rep.pop_back();
            if (stopped) return 0;
            if (s >= beta) return s >= MATE - 200 ? beta : s;
        }
    }

    MoveList ml;
    genMoves(b, ml, false);
    if (!ml.n) return chk ? -MATE + ply : 0;
    Move cm = prev ? counterMv[mfrom(prev)][mto(prev)] : 0;
    int row = -1;  // continuation-history row: the piece that just moved, on its new square
    if (prev && b.mb[mto(prev)] != NONE) row = ((b.colorOn(mto(prev)) * 6 + b.mb[mto(prev)]) * 64 + mto(prev)) * 384;
    for (int i = 0; i < ml.n; i++) {
        Move m = ml.m[i];
        int s = orderScore(b, m, ttm, ply);
        if (s < 799000 && s > -100000) {
            if (m == cm) s = 700000;
            else if (row >= 0) s += cont[row + b.mb[mfrom(m)] * 64 + mto(m)];
        }
        ml.s[i] = s;
    }

    // singular extension: if the hash move beats every alternative by a margin, search it deeper
    Move ext = 0;
    if (!excl && ply > 0 && depth >= 7 && hit && e.mv && e.depth >= depth - 3 && e.bound != UPPER && abs(e.score) < MATE - 200) {
        int sb = fromTT(e.score, ply) - SEM * depth / 10;
        excluded[ply] = e.mv;
        int s = negamax(b, (depth - 1) / 2, sb - 1, sb, ply, false, prev);
        excluded[ply] = 0;
        if (stopped) return 0;
        if (s < sb) ext = e.mv;
        else if (sb >= beta) return sb;  // multi-cut
    }

    int best = -INF, origAlpha = alpha, searched = 0, nq = 0;
    Move bestMove = 0, quiets[64];
    rep.push_back(key);
    for (int i = 0; i < ml.n; i++) {
        pickNext(ml, i);
        Move m = ml.m[i];
        if (m == excl) continue;
        int newDepth = depth - 1 + (m == ext);
        bool cap = isCap(b, m), quiet = !cap && !mpromo(m);
        Board c = b;
        c.make(m);
        bool givesCheck = c.inCheck();
        if (!pvNode && !chk && searched > 0 && best > -MATE + 200) {
            if (quiet && !givesCheck && depth <= 6 && searched >= LMPB + depth * depth) continue;  // late move pruning
            if (cap && depth <= 6 && see(b, m) < -SEEM * depth) continue;                        // SEE pruning
        }
        if (quiet && !chk && !givesCheck && searched > 0 && depth <= 2 && se + FUT * depth <= alpha && abs(alpha) < MATE - 200)
            continue;  // futility
        size_t savedFloor = repFloor;
        if (cap || b.mb[mfrom(m)] == P) repFloor = rep.size();
        int s;
        if (searched == 0) s = -negamax(c, newDepth, -beta, -alpha, ply + 1, true, m);
        else {
            int r = 0;
            if (quiet && !chk && !givesCheck && depth >= 3 && searched >= 3)
                r = clampv(lmrT[min(depth, 63)][min(searched, 63)] - pvNode, 0, depth - 2);
            s = -negamax(c, newDepth - r, -alpha - 1, -alpha, ply + 1, true, m);
            if (s > alpha && r > 0) s = -negamax(c, newDepth, -alpha - 1, -alpha, ply + 1, true, m);
            if (s > alpha && s < beta) s = -negamax(c, newDepth, -beta, -alpha, ply + 1, true, m);
        }
        repFloor = savedFloor;
        searched++;
        if (quiet && nq < 64 && best < beta) quiets[nq++] = m;
        if (stopped) {
            rep.pop_back();
            return 0;
        }
        if (s > best) {
            best = s, bestMove = m;
            if (s > alpha) {
                alpha = s;
                if (s >= beta) {
                    if (quiet) {
                        if (killers[ply][0] != m) killers[ply][1] = killers[ply][0], killers[ply][0] = m;
                        if (prev) counterMv[mfrom(prev)][mto(prev)] = m;
                        int bonus = min(depth * depth, 1200);
                        for (int q = 0; q < nq; q++) {
                            int bq = quiets[q] == m ? bonus : -bonus;
                            int &h = hist[mfrom(quiets[q])][mto(quiets[q])];
                            h += bq - h * bonus / 16384;
                            if (row >= 0) {
                                int &cc = cont[row + b.mb[mfrom(quiets[q])] * 64 + mto(quiets[q])];
                                cc += bq - cc * bonus / 16384;
                            }
                        }
                    }
                    break;
                }
            }
        }
    }
    rep.pop_back();
    if (excl) return searched ? best : alpha;  // verification search: no TT store
    ttStore(key, bestMove, best, depth, best >= beta ? LOWER : best > origAlpha ? EXACT : UPPER, ply);
    return best;
}

void initLmr() {
    for (int d = 1; d < 64; d++)
        for (int m = 1; m < 64; m++) lmrT[d][m] = int(LMRB / 100.0 + log(d) * log(m) / (LMRD / 100.0));
}

string scoreStr(int s) {
    if (abs(s) >= MATE - 200) {
        int moves = (MATE - abs(s) + 1) / 2;
        return "mate " + to_string(s > 0 ? moves : -moves);
    }
    return "cp " + to_string(s);
}

string pvLine(Board b, int maxLen) {
    string out;
    vector<U64> seen;
    for (int i = 0; i < maxLen; i++) {
        TTE &e = tt[b.key & ttMask];
        if (e.key != b.key || !e.bound || !e.mv || find(seen.begin(), seen.end(), b.key) != seen.end()) break;
        MoveList ml;
        genMoves(b, ml, false);
        if (find(ml.m, ml.m + ml.n, e.mv) == ml.m + ml.n) break;
        seen.push_back(b.key);
        out += " " + moveStr(e.mv);
        b.make(e.mv);
    }
    return out;
}

// Iterative deepening with aspiration windows and best-move-stability time control.
Move search(const Board &b) {
    nodes = 0, stopped = false, t0 = chrono::steady_clock::now();
    memset(killers, 0, sizeof killers);
    for (auto &r : hist)
        for (int &h : r) h /= 8;
    MoveList ml;
    genMoves(b, ml, false);
    if (!ml.n) return 0;
    Move best = ml.m[0], last = 0;
    int prev = 0, stable = 0;
    for (int depth = 1; depth <= min(limDepth, MAXPLY - 8); depth++) {
        int alpha = -INF, beta = INF, delta = 0, score;
        if (depth >= 5) alpha = prev - ASPW, beta = prev + ASPW, delta = ASPW;
        for (;;) {
            score = negamax(b, depth, alpha, beta, 0, true, 0);
            if (stopped) break;
            if (score <= alpha) delta *= 3, alpha = max(score - delta, -INF);
            else if (score >= beta) delta *= 3, beta = min(score + delta, INF);
            else break;
            if (delta > 1000) alpha = -INF, beta = INF;
        }
        if (stopped && depth > 1) break;
        prev = score;
        TTE &e = tt[b.key & ttMask];
        if (e.key == b.key && e.bound && e.mv) best = e.mv;
        long long ms = elapsed();
        cout << "info depth " << depth << " score " << scoreStr(score) << " nodes " << nodes << " nps " << nodes * 1000 / max(ms, 1LL)
             << " time " << ms;
        string pv = pvLine(b, depth);
        if (!pv.empty()) cout << " pv" << pv;
        cout << endl;
        stable = best == last ? stable + 1 : 0;
        last = best;
        double factor = softMs >= hardMs ? 1.0 : depth >= 5 && stable == 0 ? STUP / 100.0 : stable >= 4 ? STD4 / 100.0 : stable >= 2 ? STD2 / 100.0 : 1.0;
        if (ms >= min((long long)(softMs * factor), hardMs) || abs(score) >= MATE - MAXPLY) break;
    }
    // never return an illegal move, whatever the hash table says
    return find(ml.m, ml.m + ml.n, best) != ml.m + ml.n ? best : ml.m[0];
}

// ================================================================ UCI
int main(int argc, char **argv) {
    bool showTune = argc > 1 && string(argv[1]) == "--tune";  // announce the SPSA settings (testing only)
    ios::sync_with_stdio(false);
    initTables();
    ttResize(64);
    initLmr();
    Board pos;
    setFen(pos, START);
    vector<U64> gameHist;  // hashes since the last irreversible move, excluding the current position
    string line;
    while (getline(cin, line)) {
        istringstream ss(line);
        vector<string> tk;
        for (string w; ss >> w;) tk.push_back(w);
        if (tk.empty()) continue;
        auto arg = [&](const string &name, long long def) {
            for (size_t i = 0; i + 1 < tk.size(); i++)
                if (tk[i] == name) try {
                        return stoll(tk[i + 1]);
                    } catch (...) {
                        return def;
                    }
            return def;
        };
        const string &cmd = tk[0];
        if (cmd == "uci" && showTune)
            for (auto &t : TUNE) cout << "option name " << t.name << " type spin default " << *t.v << " min 1 max 100000\n";
        if (cmd == "uci") cout << "id name QuailChess\nid author quail\noption name Hash type spin default 64 min 1 max 512\n"
                                     "option name Contempt type spin default 0 min -200 max 200\n"
                                     "option name MopUp type check default false\n"
                                     "option name Scale type check default false\nuciok" << endl;
        else if (cmd == "isready") cout << "readyok" << endl;
        else if (cmd == "ucinewgame") clearAll();
        else if (cmd == "setoption" && tk.size() >= 5 && tk[2] == "Hash") ttResize(clampv(arg("value", 64), 1LL, 512LL));
        else if (cmd == "setoption" && tk.size() >= 5 && tk[2] == "Contempt") optContempt = (int)clampv(arg("value", 0), -200LL, 200LL);
        else if (cmd == "setoption" && tk.size() >= 5 && tk[2] == "MopUp") optMopUp = tk[4] == "true";
        else if (cmd == "setoption" && tk.size() >= 5 && tk[2] == "Scale") optScale = tk[4] == "true";
        else if (cmd == "setoption" && tk.size() >= 5) {
            for (auto &t : TUNE)
                if (tk[2] == t.name) *t.v = max((int)arg("value", *t.v), 1), initLmr();
        }
        else if (cmd == "position" && tk.size() >= 2) {
            size_t mv = find(tk.begin(), tk.end(), "moves") - tk.begin();
            string fen = START;
            if (tk[1] == "fen") {
                fen.clear();
                for (size_t i = 2; i < mv; i++) fen += tk[i] + " ";
            } else if (tk[1] != "startpos") continue;
            Board nb;
            if (!setFen(nb, fen)) continue;
            gameHist.clear();
            for (size_t i = mv + 1; i < tk.size(); i++) {
                MoveList ml;
                genMoves(nb, ml, false);
                Move m = 0;
                for (int j = 0; j < ml.n; j++)
                    if (moveStr(ml.m[j]) == tk[i]) m = ml.m[j];
                if (!m) break;
                if (isCap(nb, m) || nb.mb[mfrom(m)] == P) gameHist.clear();
                else gameHist.push_back(nb.key);
                nb.make(m);
            }
            pos = nb;
        } else if (cmd == "go") {
            long long time = arg(pos.stm ? "btime" : "wtime", -1), inc = max(arg(pos.stm ? "binc" : "winc", 0), 0LL),
                      mt = arg("movetime", -1);
            limDepth = (int)clampv(arg("depth", 100), 1LL, 100LL);
            limNodes = (U64)max(arg("nodes", -1), 0LL);
            if (!limNodes) limNodes = ~0ULL;
            softMs = hardMs = 1000000000000LL;
            if (mt >= 0) softMs = hardMs = mt;
            else if (time >= 0) {
                long long usable = max(time - 50, 0LL), budget = usable / TMDIV + inc * TMINC / 100;
                hardMs = max(min(budget, usable / TMHARD), 5LL);
                softMs = min(budget * TMSOFT / 100, hardMs);
            } else if (arg("depth", -1) < 0 && arg("nodes", -1) < 0) softMs = hardMs = 1000;  // bare "go": think 1 s
            rep = gameHist, repFloor = 0;
            Move m = search(pos);
            cout << "bestmove " << (m ? moveStr(m) : "0000") << endl;
        } else if (cmd == "perft") {
            auto t = chrono::steady_clock::now();
            U64 n = perft(pos, (int)arg("perft", 1));
            long long ms = chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now() - t).count();
            cout << "nodes " << n << " time " << ms << endl;
        } else if (cmd == "eval") cout << "eval " << evaluate(pos) << endl;
        else if (cmd == "magics") {  // print the magic numbers in use (to store them above)
            for (auto *M : {RM, BM})
                for (int s = 0; s < 64; s++) cout << "0x" << hex << M[s].magic << dec << "ULL" << (s < 63 ? "," : "\n");
            cout << flush;
        } else if (cmd == "quit") break;
    }
}
