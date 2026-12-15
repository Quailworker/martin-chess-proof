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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
// g++ -O2 is what the server uses; O3 for the rest of this file is 1.5x faster (same search, same moves)
#pragma GCC optimize("O3")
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

// ================================================================ network
// (768 -> NH) x 2 -> 8 output buckets (by piece count) SCReLU net, each side's view mirrored so its king is on files e-h, trained on our own self-play data (nnue/train.py). W1 holds one char per
// weight (91 printable chars = -46..44, no quote, backslash or ?, pawn rows for ranks 1 and 8 left out); scales: W1 and B1 64, W2 512.
//@NET-BEGIN
const int NH = 32;
const char *NETW =
"OQXFPSTTYUUTRQKWSP!W@^EWVRPRVRTW]QE=PSSUUOT;SPPXYZ1TPa>UPN]RUQS>RTQHORPTULR!VNMVPAQHCa>UMOUTUNSSNYLLMRRVURO.PRPWPYUMIgBT]MCTRMSFYXTBKVPRRRSQTOQZPCUOTiATIHNPTNTTMWOMMSQPSX#TUDQVHQTZGaAVTQOTPLNOPSMJO{SANWQUUVQY>OUWTa;WN_VSQO*UYQOJPSPJTYMSS9PWPWTNMZLXQZRSSK!aLQXDORRUWRTVSRLWRP&W=_DXUPQRVRSX^QCBORQTWMSGTRJWXS@RP^BTNPVTWOSFNUUHNRLVXOQ.WL~VNETKAcDTMPZUTNTSOWJMKTNSPMSBURUWLSUBLeBVYMNUSOSOWWUJLTKSSSOTTORWQRUVO`BUHK5TONTMJWSKJPILOWTTT@QXEMUWG]DUVLQWUOQEMURMN~MGRXRTWXQWJVTXPUAWPXWUNN;MWQPHOPLLQXUTT;PXNUSPMYHXQ]SURR.[IQW=OSTUWRSWSQLXWT7TC^DXQQPSTRTWaSCHORMUUOTNVOLXRRNRNdFWVQVVTMRFIUUINRSUQOTJUMPXPNTIE`DXBQRYULSQJTDKNSHUUROOYR}WXMTLMdHZbNOYPLST]S[PLTISNSNSYQUXPWSPLaHZ>IMXVKRM=VENKQPPSTPTXCQXLOSXK_HYVKJVOOSPTUUNN}MNNYNTZUNWOTTXL^IYNTVXQ~NOUTIKOPQPQXURT>PWLVTRO[GYNYTTQS=^ISW@NSRVUTTTSSOYWSGTC`FWQRSTVQSX_TDLPTGVSPSPWMMXMPQSL`IXXRRVULRHHUXJRTVVVOSOXOQYTNSKEbFY9QR[RORRPVCINTGUOOOQ_QPXPNSJJ_G[fOQ[XIRR_U^MOWFUWTLQ[NZXPQRQJbH[=MM`PLRPAUANOQSRMRTS]BTYLORTN`H]XMSWUSROVUXJO~BUOWLRZRNWUPRZJ[H]NPTZN}PNVTGHNTQS"
"QYTRW@PXQTRRO_HZOTVURaH[JYVENVNXVQSSTRNZVSJVB_GZQSPVSPSVbYCMQYCYTQTNZEMZNMOVM_MXXSQVRKSFCWUJRWWYVJTNUMLYZKRPHgFX=RR]VTSTSaKJTUQX^RPO_KRZRNQPJaH]hPSXXGRO^acGRWNXZTRPWLPZWKQSMbE]EPR`^RQNC[GLOMUUURRQ^AZZKQQWPbB`YQKXSIOKUZ]GN~<YLTRQYOQXWHPYG^E_PSX]S~MIXXGGOTMUSSUPXBOXOSQTPaF[OTURRQG[IiUKQ[GU]MRORSU[SRI[7`F]OTWSQSMUee=KOaEZROOKO9VXJMNcLWGaYQYJZVP8MfTKN`ZWaOSNMJMYUDR_@sHbFPZPSYOPTkRMNVYY_VOPUCDVQRNWH^HejLbKhOQ:ZkeHKXUUg]WPTHKWP;OWKdDeKK_RXSNEEgMFN^^XPXMOU-GWOSMWMaBhWRbR`SO.PcbAKy4VWUQNSOOZPDL`@`:hUP[UIpI:SdEKS`SVOPUOT8LWUQMYNbEaGVYP^T=KJLI:EP=[^]U:_Q{]CR@WC5)UIWVb[,FRGIG4GRD_PVV@]PP`:QEZ@;*LGWX_S4LMJOG4DSD_XSR<aQPa>PD`D55MFTZ^X6LNJRF3FSD[VRM>_NJ`>ONZC=1IES]_V5KJFQE4BSAUXXSC`NO`>MQXD@3GIW_ZV5GMIVF2BWAPUVNJ[NJaARPZD>.JFZ_`T5DOHMI0EUBPVXTO^GP`BOU[D6.JG^XZS7CNISF7H_CWOYII^KH`;SPPE9&UJ[[`U::RGMJ:FQC_VTX>[OPc8R>]A0+OIVSbU0MNJKF4GPD`]JSAeOLc;TGaF6.MIUY[Z3MLGTF6HPB]XSN@ZPMa>OHVCA5MGUa`W3KMHXF2FSBZXNUDcNNa=QMYC;3MFWV]W4IJEXF2HVBWUVPE]MLa@NP[FB4JEUWcV8INIZE5EUAPUVKG`NJ`<NP^CB3JFT]ZU5FNFWF4GUENT^ML^PJb"
"@RRVF@4LF[adV4CNHWF1DUCMTYSLaKQa>PRWC9!IHY_]R7=NIPD6HQB`YRSI[OS`:MA]D:/OGV^`W3MOHTE3GRC`YNQCdOIbBPI^F;2OGWY]Y2MJHWF:JSA]VUQBYO^a:LI^B;;KEVZdY6JMDYF5JSCYWNMEhMNc<QKWD<1LHV[[V3IJI]F5HRCVWRRGZNMc;KN^F=0JETWhV3HJGZF0IU=SVZPKeKN`ENQZC96LFVYYT6ELG[G7HU>OUVSLZQIb9OP_ED3PFX`cS6EKETF2JSCTT`HN`IM_AQRYD</LEWZ]V9APHNI7IQB`WQRFdLKb9NG_A@+MDXQbX2NMLVC7KSF^ZMRD^NRc<LGbE75MGW]dX4LKHYI5NSB^ZGPFhMIc;JJVC=3NFW[aT3KJF^G7KUEZTNSF]MRc>KM]E:5LHWXhY5JLD_G5MUEVUQNHgLLbBNOZF:1LGVZ_R7IJF]H5MTBSRWOK^JJa:KO_D:2MIVVhW4FJH^F4KVETQVNMeNGc>OP[D94ODYd^S;DKGYE/IS@SU[QMaKLc=MRUC<3OIX_dQ7EMCTF4JPCaXNQJhQPdAPLaB=2JBW]_W0NRLWB;NT>`XGTJ[LLc:NJ_BA8KJXZgU5LGE[G7OSG^VNTIjLNd;KM_A;3N>YY`[3MME^A6OUAZVMPKZLLa>KO[B84MMXZkS6KHL_K6QW@VSOOLiKQd:KO`C74K@WWXV4JLB^D2OUATUUOM`JLc;NP[C91PGY^kR9IJI_J/OX>UTWPNgKMdCLQ^D:4LGZZYT3HLC]A6LV=XQUPN_LGa;RQ^C>1KDZbgS7HMGWF8OQD`XLVNfOOdARNd>A0MBYU^[/OSFV@8UQ=`XKTNbMQc@ONaB73JBW]dX+NJF]E6RTF_XMSKhKJd=IP]A84M@YZbW-MPE]B4RR@^VSQMdMMc9PPZB44OHYZiX.LJB]E3QS:ZUVQNfNLd8MQ_C73PAYXdW2LO>_B4PUBVTRRNcIMc=PQ`@61L"
"CZ]iU7KI@[D5RX9XRVROeLMa<NS[A64PATadT<LLF^B6STBYSWSP^IKcBSSZC=6PDX]hO5IMNYC6RU@`]MYOVKSc<QNc=7*OKYVgT5OQJ[F7RUJaYMWNkGMe=PO^@;4ODZW`_0NOE[>3UN=aWNQMTOPe@SPbA83QFW`gT4LOEaH6RSD]VSWOjKLe:PQ^>66P@[W_Z4NPE`C8QSD[ZTUPZHKc;PQ^B56PEZXmV1MME^G2VU,[QUTPfMMd6QQ[D64RAXaVV3KQB_E3SVC_YZUQ]GJcBQSX>>6RHZ[mS9LLI`G1S]@^JXSNhKKbBQS^>74PFY_VV:LRM]M>RTQZZQVRTUO[PSSW>B5QNYU]ZUSQG]F;ZXP`aU[MdIEdGTS`@3)QHT]ZY!QRN_F5]TP]]T]R^HMf=SSW>;8LJZSg_eOQJaG3ZPOcZYZReKJfCWS[<76RA]U^XANQG^A3XQG^UVYQaMIfCST[A97PHYZkZ;NNJeM3^TU]W][ReMIiFTVY5@8OHTS^U_OLIbE7XUHcP]VR_LDe=TTZ=:6RPV`jXSOLM]L;[SL[TU[OfMJ`;TWZL<8MLZP`M<QXJPG-HT<cRWSH_P%b:U9aCB-SJZY[X1IMKOC1GRA^ZRU<`PEb6JDdBA5LDVb^R.JHENE-FUD^R]P=`NLa:WGXDD2QHWj^Q3KEHRF/DT>XXST@^MKb:HL`EC/JEW]_U1KKEQF2DU@WUWFB`ME`:SN[@E/JGW_^V4GJJOC,DYDTW[WL]MJd7HPbKR0JCcZ]W5ETHPG/EW@UUVFL]JBa@QO[DD1KG^j[V0@LLHF0IV:S]LZNZNIb8PN_BD*QD]`_T34KHKC3JT=`^RSL^OG`;L6eG>5TEX``R3MPGRG-JT=`SNPC^M,a7S=`AD.OHWa[V4JHITB3HSA]YTS8aPIb9LJ^FE4KCWdaV0JKDVF0HUA]UWN>`LJ_:RNYAE/LFUd^T4JFGUE/GT@VUYVI^NJb8FO`FI-HDUZ^U2IK"
"DSC.FWBTVZ=KaOFb>PN_CG.IEXd^U6GMJSG*IT8KXTTL[MIc9JOaBF,JE_`^T4<HEMD2MY<RRUJK`ON_:UM^ED2QAZc_W74MKUC6MSB_TQRF`MHb4Q;bBF2QFX^^Y3KGGUB2JVBa]OP@]LJb=KAeFA2PDWa`U5KGHXD1JT;_WQL;aO6a:BE]EF2MGVb^U5IOHZF2HSEYWPQ>aLKc5PL[EG/KBV``U3HECYC+GVBYUWKF`NFb>HM`ED.HGW[`T4HMJZI0HT:QXUPJ_NIa:LNbBD+IEW``W5@DAWF2J]>NTXLK`NFa:OL]FG+ODZf^U6;JGWF/KWBSWWUM]JIb;MO^BH,OF^^aT*;MKTC3JU<`[OSD`LO`9IEfCF-MGX`bU2JLHWC.MTF_XMQBcMDa;MGcDH/LBXa`Z4JIJ]D0LTB]ZLRF_MJ`8FE_BG0MIX`bV3IJE^G.HVC[SOJE`NHb<KE[EE.KBX`aS5HID]D-GUATUQPF`LNc;GL_GC(JHW]`U6CHF[I.KY@UTVKEcKFa:MM`DB-MDVa`T5AIBZF0JUDSVXSIaLHb6LO_EG(LFYacU4DHEWI-N^9WPYLJbKIa<RN]B>'OGZeaT4AJHVE-NT>`XSOE`LHa8PKd@C.LFX[_Z-KLLXA1IU>^[ISH_MLc9GLfCL-NGX]bU3HJE[G,LWE^VOKHgKGa8NH^AG.KDXecW7HJE^B+KU@VVOSK^NJa<GG]DF$OIY]fT4CIH_J/JW=XSOLHeMGb5NE`CD(NBW]]T7CHC_E.IUDVWSVEaJGa6JLbDE)KFXagV6EHGZJ.L[=YOWKGdKFc:PN_CD+PFYd`T2IHEYD.MWAYWVSH`LIb7KN]DE,OFY`bT.ILJXF,JUD[ZSUJ]IMc7KNcCG)MGX[`W+KKKXC,NVA^VSKJcJGa6LNbDF.LGXdaV.HGBYE'MUBYXQQL`OLc<LMbAF#N@YbeV5BKFZB+OX<ZSPLKdKKa2MI_AE'NHX`cW3BJF[E-MW@X"
"WQRKaLJa5JFdAE(MBW]fU0FKD]@-LX<YSRPJfLGb0MEbCD)NDXc`S8HLE]F,KU@[WRPCcMI`9MKbAD/MEWcdT0JFG[F*MZB^SVOEbLKb6NM`CE-OHXf]V-JMFVH+IVE^UVLIaJJc:LK_CI$LGY`]Y6HMHZF'MR<UWTSKYJMc8MNcCC#NGWa^T7>FDYJ+MXBYVWOKcLIb4NL`>F-NDZa_X7>NI[C+MWC[ZTSL^JIc6OMaAD+NIY`bV2EJGZG+NXA]UUTJdKJb4LHaAE,OEYe_Y7GOFZC.KWB]YUSJ_LJa8MDd@E/PFW`dV4JKE]I,LU;`RTRGaQHd2LB_@D(PDThYS7HKGWE.IYE`XVQB^IKc9LI`FD*PFYabS9JJJXI*OU=S[WVLTIMa:OL`AE$OKZ^[RB<FK[J(KYE[SVPM_GGa6MMZEG+NIYcaW0@HF[L)PVGXYZSL[KNe8OO`AF(OHX`^W1DMJ]H-UXG_VVTK^IId6QL^>E0OI[a_X<FII^E'TTHa]WRM`OKd;KMe=E-NHX][X3IMJ]H,SVLaVWVK`LMe7MF_AG1RHXa][8HMI]H,QYKa^RSJ`OH`<FDbAF2PHY^^U5JLGZI.NT=aTYRFaN@]6M@bDC(OGX[]Y:KND`B&AWIfX`UFaMIl1L:[2N-IC[abZ)>GK`:!BXGg[cRDaIJl5KA[9N,EAZ]bX)>=DZ@+CXHf[dR@`KFj3DEf4Q.F=[Z`[(=GCV=)DXCe`bOC`MCk3KEg8T.FGZea[+@HHVB%DUCb^[NFaKDl3JD]>X.M=^l`]+BGAU>&AXG_]]FF^CFj0ICW8O,MBbb`W,=EGY@&>nDT]ZQEbJIl1LBY;N+CBVZa[;:JJ[;#>[E]Z[UEa:Jj9PC`8I+A@:abV-4SE_C!=UJeXgTDbLHk4M:X4X'FCYZcW&;EL^:#@WFeWfPBaJLl1HA^:S,BBY_cY):>DY@!AWHe^aP>aJEk/CBe7S,F<Y^_Y(;EEX<#AXEc_`MC`MBl"
"2GDf;S/BFZd`^*:HIWB#AVEa``IEaJCl1JB_>U/G<Zm_Y-;F@Y>#@[FXZ_OD`EGk-FC^<P+IB^g`Z,:EDV@#<nDS[ZEEaIIl2JCZ<R)CB^]aY69ILY=$:dFR^]QCc:Jl3NB_>P.DBE^_Y83TE[B!@XGfXeSFcKFn4I8]7W,FCYabX,>HKY=!DZFe^cQCaIDm1HA`;R.EAY`bZ/<>DYA!DYKc`aPAaJKm1DBe;N0C=Yc`^,<FEX>!D[Gba^MCaK<k2JEa;P1EHZgaZ.<FJYD#CYG^^^TGaIAl0ID_<R/H=^f`^/<D@X=#B[IX_aNFbEDk4KD[;P.HC^h_Y.<BEXA#DiARZ_UH_IFm3IE_<Q,HD`gaZ1:AHV@#AdBV^ZQGb>Im7PF`;N,HBY`bZ55LD[C$@XFg`aRGaIDm2I5`8T,GCY``]+>GI];!CXHfbZSB_FEn/G<a@Q-E@Zd`^0>BE^A!DYIea^Q:aHDl2BEb9O-G@Zd_^-=FE]A!EYGda]SB^IFm1FE`=P.GEZb_^0=GEZC$EXHa_`NF`G>m3JE^AP-F@Zg_Z1=F@^B!DXHZ]cOH`D@n0HD_>N+IC]ea[/=CB[B$DaFX]cNHaJCm4JE_;O+EC_f`[43EH[=%@ZDZ]_UH`ADm5LE`<O-FB[c`[,0LF^A#CYFh`^SG`HGn2G6c9P+HAYcb]+@GK^>!EZFgcVRBdECn/B>b;O.GDZca^,@DE_@!IXJfc[S=`GKm1EDa8L)H=Ydb_,>FE`A!FZEe`YRCaHBm2EF^:N)II[bb[,@HI`G!GWGc_]PG`FFn/JE_<O)IA]cc]/@E>`C!EYF]]`QHcCDn,HE^<K(KD]gbY-=EEbE!F^AZ]`PH`HCn/HF_:N*FD]fd[/8DF]@!B]>^[_PHbCDn5JE_<M*JBZedX-2IE^B#FZHh`]SFdHGn1H6c9N+HAX_c]/AGJa>!JZGgbWSCeEEm.E>c9L,GCXeb_,ACEbB#IYMgb^U=fGIm/HDa5L*G"
">Y`d`'@HEaA!HYFe`ZSDdHFn.IEa7K)HK[bd^-@HFaF!HXFd]]SGeFDm-KF`9L*K@]fc[/@G@b@!GWI^_aUHdDGn+KF_9K&JD]dg[-=EDcE#I^D_]_QJdHCm,HGa5L+JD[feY,8EF`A!G[Da[_RHeEBn/KE_9L*LDYdfY+3IG^@#IZGfa[TFfGFm.H9c7K+GBY^e]+AFJa=!J[JgbUTCfECl,H>a8L+EAYbd^-@CDa>#JXKeb^S@iHGn.GDa5L)G=Y`ea)@GE`@$KXFe`ZRDfHCn,JE`6M)HEY`d]'AFEaA#JWHa`^SGfHCn-LFa8M(I>Zbc^*AF>b<#IWI^_`RIgFCn+ME_7L'JB[eh](=FDbC!L]H]^_THgIBm,HFa3L(ICZ^f],:EE_A!IZE`Z^RHgE@m-KF_7K)KDX`g[(5FC_=$OXAga]SFfLFm,I:e7J,C=Ybd]%=JKd8#PYAhcUTDeECm*H>c;G-E@Yfe_'=D@d<!QZFhb]SAeKHn-EDd4K+F9Xec`!<JCd<#OXAhaVREcKFn-NDf7J*FGZd`^!=GEcA!NV@c^YSGdKDm-IEc9M)J:Zfa^!>I<d7!QWI`a^PGeFDn+NDb8L&G@[bd^!=GCeB!Q_<`]^RHhOCn,FD`2M*EA[dd](9FD`9&RVGa[^TGgGAk/KDa7L,G<XbgY!5F4f+!e_:yetR:tD#~'C9p!`!1*bmqj*/67a&%e^9xl~Q>rC5~%@>t#i!8*biud+232]*$d^9vd~PAtD1~$<;v#g!8)avqh&/12W)(g[6sj~PAsG6|&7=u'g$3(cstb(312U,#c_6rivF>tF2~#B;m'_%3*evrk+-50T*!cb7lpwH=tA8{$@;m%n#:+hmuf*+;5U(!fl8ihsG:wD9}$E;h'm&4-ddtl00>:d'$ie3lnYX<r79~&C=u#e!!,Pnud+0C2c*!k^9yk~P@tE7~&C6p#u!<-botc)379c)!j_8wc}P=tD&~!A8r%e!:*aprj+00"
"2[($k]6um~O<vF/~%<;v&g!:'aqse).32Z)#g]7sizK>rE.~#@;t'j!;+assm(023Y*!j^6nqxK>tE2~#;:r)q!='bvrf*.60W)!ga5ijvF@uC3~'@:o(m$=+duul-/53T,!gk2esqI=sC6~%><o(~!5+bktd3.78Y(%le4if_PAq=7~!F<s'm!<*Xmvo+)=6c*!oa9xe|S<wC-~!A8q%f!0*bosm*035`*!n_7wn}Q=sC/~$<7u'h!:)bpsf)013`)$l`:tkxM:uF*~#;9s&[$<)bupn-+62^)%m`9qq|M9sE/~!B9q)h!A)autg,/34_+!ka8nnyN<uE-~%>:r(f#8*boro-*53_)!n_6htyM=sC3~'>;q']!9*btuh-)31]+!me4gmrN=sB2~'=;n(q!7,busn-,32])!og3lqpPAu=9~(D<o&y!4)bqwg//87c($ma7xp|R@tD4~!<7u#f!#+`srf*345c)!ob:wnuQ;u@.~&=4u%c!6)bprp1-23f)!o`:vtzN8uE/~$<6t'k!E+apsi--64f,!ob;rmuL6qC0~%=9r'`!6*`rqp1,42e+#p`9luzL<sB1~&=:q'j!4-`pqi1-43e,!qb:io{N<vB-}#A<r)U!C,`rtq0,51b-!qd6it{O<s@2~'=<o'g!4,cqvg2-33c(!pf5nmxO=r>2~,B<n't!3)ctso//93c)!qd7xmwO;u@2~%=8s$W!4,`qto1257f)!pc7wutP;s@5~#<8v%n!6)aprk/044h*!sc;uqtM:v>0~'<8s#h#8+`rrq1,32j*!tb9ptyO9n@0~%<8p%m!7+_qtj1-43m,!se:pntM:r<1~%>9t%d!!*`qoo4.41j-&ud9lt}Q<s:1~!=:r&c!9,aqth.+43f,!rg6ok|M>s>1~'@;p%i!4,brtn.+53a(!qc5oq|O=u=3~%A:o']!6)arvd*-72e+!ma9ytrQ;vA5~!@8t%c!6*`qsi/156h'!sd8w"
"osO=u=/~';9t!b#;*`pqq3020j'!td:uvqP:u@4~$<9w!j!8'`rql4+42k(#vc7tqvM:s=2~$>9t#r!=+^qrp0,55m)$xd9tszP;v;5}!A9t$p!:&_ppk1,54l+!vi8pmxP;t<1~!<;u!b!;)assn4+4/i(%sg7spzN;w<1{#;;r!W!<)bpue,036g(!qd7sgzR@v;3~!A=p%a!!-cqvm3172e)!m`<xqsP<vA2~(=:s#e$>+`qpo-076l)!qd7vwrS<q;3~$=:s$b!>+`oqk7/2/m)!te9urvO;x<2~%:8p!X!:%_snr0-55m(!sh<vvmR=r;1~!;8x!L!<,`msn9)34m-!sg;unwP=u:2~!=9w!K!;%^smo2-6/n#!ua9rq}R=r:6~!<8s!D!9&^txl(-34o(!ue7tmtT>u@5~!=;q!Q#9*cnqr5063e''pd7uozR:v85~%><p']$@)druh,0;0m,!th<zrrU=s;2~*<8r!D#!)aptc5183l)!wl8zjlU@{22~':8v#2$:*_vrm/11.n&!yl9yqxR=u53~)69s!;!2%^nwh-045l$!xl7yk{Q<x80~%::r$F!%-^opl,147m+!wh5wnzQ>y92~!>9r!>!%&]lyk0311l!!yg9vl~R@|85~!:9r!5!,%]jvl*54:m'-{e>xsvOCy<f~!9>p!S&#(c_vp'67:k&$ze:ygwTC{<1~!><j!<%9+ejtp.0<NTSQOLOTNSLRRQWRRMQPQRSQPMQVTTOROOMLSRRKRNKSRPRMRQSRPIRQNQRJTQSNOQQUQLTQNQSQRPPNONHPQNQSTMNSSLNKTRPQSVLLTSSQRSQOKPWSVLQWUWMOUPMSIHTVOYIERPXCJQ^R_WOLZ`S=R!WLUSZSOLVQMWLPVTYOLQZSdWQKY_TDSYZMPTQUQOSSPTLSRU^VMP_RdTTNY[XRPdWNTRDUNKQQPZKTSTS[LW_ShVTMZ[ZUPgVNNS7SQQMSSQNTSWORQNLN"
"NSTPSRPSQNRVMPSLRRRLPOVMORSLMSMKPNRPQPQRMQPQSSTTTNRPTMUVLMMOOMTROLIQUOTOVMOSPRNJMRQQPPRSNKORKRRRRXQRUPQQQTPTUQMWOMVPMVPDXMQCNTXT[NNC^aRDS!PMQXYSQPUPMURQQRLOMU]T_QQN[_SIRLXPWVKPRRUONSNRRVVUMU[TaNRSZ^TMQY[OLT1QSQSSLUOVNWSYNW^R`QTTW]YRRaYOSS-PROSMMQPQPVPNPOQRRQUVTOSOUNQNNSRPUQTMRSONQMJOOWJOQXWPPMKVUQLJSOONLVRSPQNSNXRRTKPTNMSVNSOQOQTTPQNUORSPVPPUMRSPRMVMOSVUSLOSRPOSRPMPPPXNIRUFTMNENTWUVJME^cPKT!JOXZXPPRZPJTTOVUOOORWUYMPJ[bQLT!SQQ[LLRSUOKWVQOXPUOWWSXMRPZ`QNTR[QSa3PZQUOIUXVT]NXPTWRYOSPT`WOU[XPK_,TQPQLQRXUPQTQQVLOLRUMQWMUOOOSQSSQQMNNTQWPVPPQPOQSRULNQMLUSQQOLUPXPPQTTNXTJRQVPRVSRKQOLRPQQTQSIRTTQOQPQSLKKUNROUQQPNNPQQSYTSRQNOQRRQWNER]CXNOJQTVVJLMBY`NST!KRTWZRTTXNHT[JSVNQPURVNNPMV`ORT!PSVYRPWTVPITbOT[NUSXRULNSOU_QRV!VQM[DR]SVOGS`PLaQWPXTUOPTRNYUPWQZPS^DSRRQSKPQUMMPIRRLPPKQWMTUJOPQSTSWWLPUMQSTRPRSSRKUQVLRPTOSLRTPMRWQNNMRSMUTLPLSPRLRRPQUTTPJQROQVPPSQ^ILLNOQMQSPQPPOTQSSSMURPVTUOQMRRXTULBT`<TLNPWVVU,QNMMWPYQ!CXYR^SWUSNBUcCUYPSXXOW'NQSNXOYT!NURSZT]SVOEOdHN]JTU^OW!RSWKVQXU!SXTQXSZSSQIOgFPcOVV^TV!NTVFXTV"
"Y@YPKSYTOORSTLSPVNMOPSUMYUSPNUQQPMTRNOLXQPLVKQUTLNNVRMWSQQNMSJPQTTPNRTPUJVMSUONQTSMJPPQSRMOLRTUNPTQPTSJWUVQSUYOJVTSPTPRRPSMUPVTLQSQRRQSU[SQLEX_8XIJSZ]5U%QOSJSRbL!E[USaZZUINBSf=SVLR[^HX!TQ[DSRaU!K^UQ`]`TVQDQaANXESYdLZ!QQ^<QTaR!RXOQ`V[QKQEMiFI[<VU^MU!TS^EUW]YHWTQG`XSPQSPSMQXKSMTONSNQSNNPSORSMQXQPOROUTQQNKPUSRQSVNPSROPVHSPSLPQLSPVPOQOOPPTRWRPRUQSQQWQTSQSRTOMUMRRRRNRRNKQOTNRQPWMQRTOOPONUOQNSIMZSLNFVZ3VIFV[cCV!SNVKSTcF!KY[Ub]WU9OFSh8QP6T^`HX!_Q[DOUbR!V^OOd_`VRPITW9FRDTYiG[!NQa7LVbQ7[WOKd[ZO<SIKmBHT5UW_ES!QSbHQX_RG`WG!b_QRQRULMNSOWNRVVUQUVQHMMRQSQROQQUQYNUROPOJMQMSONSNTJWRQOPRSRRRTONQOPTRUVQPKUNQMRKNTMULRPSNTORNRSXRYSXUQNQPOVOUQSRNPRNQRWRWOORSSSSXXGNG[^!VG7VXfGU#UQ[ORU_L9P[XXcb[T=QIT_5NM6X]fFX!dQ_KOU`JAYVPRf`]WMPLR`:IL3UYjHU!TQa<MW`NMbWMDgcXI@TG1r8HV;QT]IM!XSdLWXXNOhXD!iY^9MoWSPNJZOQLFXL^b~`_Q#0SN@QWO]P9@auWOHO[!LjWRUMadj`SWC;XQQHGJ]mWDPqUOGOKWT~JMnR_gXSWiABQNKVZR[Z^KIlTJ`QZ!TqUSOQb[VIE[&5HJ7AF_ZShHEcTPeVGBPgDZJRVOVH;N!!PASR[OVU^BCiVUgSXW![ZZOQTYV<AL!2TPYIIN_[XPIkWYePIPYTFaNKM^TNOL!<Su^UT2l]"
"K>YcSZVINeVRS]RN!UUNONP>XtFOHG|PUCNeWQNNVQQSPQZO[_~Z^L9@PQIQV^YSFF^pYPJNY*SjVWRPRVm_ON6@UPTJYYWhSNQfXQOOXMT~LRmRXiVMWQ'=TQQVW^YTbSJ`UPTNR:ToVTVP[VQBHM!3LQAIWbYYeUF]VNXSWIObIWJQZaSL:H!!RJASMTVXcRH]QRSPOWmWXZRQVXTKEJ!5RMSGYYb_]UL^WVVSRVPPLNLLWbQMKK!KSRVTIVu^REO^TYRLN_TRSVSMVXRKTMLJQRPNR[}WTIRfUPMOULPROUYPWWsVYI.GQPLPUZSTNNWlUQPPY@QcQTROUUbWUF-IUOSLU^UXURReUQRPUJRpTTYPSWSHWE*HSPRUY]UUXTRbRRTQUBOfSSvQZUPFUF%KQQNMM^ST]TQ`QQQPJMUTKWTO^UQPNE!JSLGQV_TTZPL`SRSOVXOQVWSNaVQNOK!HQOGPR^^XWTRbRXRNMRVQKQPL`UQOTN!LQSSST[hUQHPaSYNOP^SPSVSM_UQMWKOMQUMPOdrTPIRgTPLQTLORQUWPWTfTXG3LQOOPRXTSUQQlTSOPQGPYKRSNQPWSYF2KRNSOT[RSTPRgRRTRVMO]YTTOZQSIWH3KSPPPSZSTWRTbLPRQJLPVGTXNWPRIUC.KWOKTRZRUUPUbLQQPRNNRTR`O^RQOWK)KULIFK[TTPNRcLSUMPSQRMRUN_RPPVN%JSMLWWZWQQRSaRZNMRQOOORULeROQTL,JTPQINX[PSJRcTVMNOWRPOSTO^SQOVNHNQSNQRPdTSKQhTQNQRQOTSTROURXSWHBLROPMSYTSRQSfSRRQTMPSISTOWOTRWN3LQNQRP]RSUQSgNOSPPTOTaTPNUORKVI8JTPNJVXSSUMXbJOSOQQNSBSYMXORKWJ<HWMNXK^TTVNXbHPUNKOOQXQWMYQQPXJ9HVNJ>RYSTPMVbITNNXTNRHQ[N[QQSXN5HSNMbRZVROOTcPYPN"
"OPPQSQTM[RQPWO5KUPNFS_UPTLSaTVMORRPQMORO_SRQVIKMRROSPRVTPLRgUPNSRROSRVUOXRVUUIFKSOQMTXTTUOPgSOQPSOQQKRSNVOUNXK:KROOQSZSPSNUfQPTPQTPRXRSNWNRQUM9HRPOISWTRSFVaONRPKPOQGRTOYNRIXH8EXNPWNZUUQEXdMOSONONRVSXNXRQSYK;HRLKENYURMKUdMQTOTRPSJPSMYQRPXM<GUNRXR]VPQLUcSWPOTSQQRQXM]QRNWIBHSOKJQ[XQTLRcURLPQTQRMOSP[RSPXHLJRQRQQTVTDSZ5UYRIONSTHQE*cf[Z[!Q9Q_GJHp`YWUT_gSCJEJJVF^MB_ZWJR]^8U[OFJ~M_XQPbdQDIIPQVF]_EbkTNZN]5SQUDG|UXYPRVgQLOKKYV=bKBgUVLSu^5XJOAOuZ]]OQ[hMWSSDUTB^QDffQGQ_^5VCW@J{VTWLGarWQTIAZXCaTE`ZSNSZ^1LIXBP|]YZNM[oKXSSEPQGb]Fc`NJE]^3QM]6PrXWSRDEW,b[V8eTGfLKUYSHS!S5PiXHNh]SVQU^[U_EJRL`EYWFlZNMbX_7UQUCNyU]XRZf_QSIOLMVESQD``RGWY^3ZPOALpUUYS]]ZQhJPM[UC_WGfZXNW^^5[Q@@L~T]YRUcaMaUOKMU=XSCf`TGUZ_4ZEM@MtYX[TTa_G_ROH[X@^ODcTSHUa`4[II=RkXZ[SQ]cNiRRBRY@WPDjdO8V^_5VMMAQv_]]RObhDVQOOYOA[UF]PROKW_1VZJGQoX__RFc[TgWROQJHbXGgbPNWW`1ULQEOtYb]Q]daQOCLSN[CURCZVPKYW_5aQLCLuW]]T^a]OjHPGSWEWPDbbVIW]]5ZSFBNxVT]QWdYR^JJOQWAWRCcVUB[]_3^KNBLuV]bO]bULbNNMRVDYWDdaQDV__4]PC@NqYWaOW^VO`QNMYV>ZWEcYSDXa^5^NCCNyZ]aNWaZO_RQIMRDX]C"
"hcOFU^]1WFG@QwXZ]RP]]ZfQOC]TFTWBgWND]^_/YNLDP|]ecLYd]D]TNPTNGZRGf]NKR[]/ZGHDPLX_^Pah]S]BJTMUERSBUTSGYW]3`OKELqWXVP[bXQeGMQPWDVVDgbSGbTY2YPP@KrWU_M]dYOXIMPTWDWVA_SRDZW^3_OKDMqVX[LZhSLcPLLQTBYVCaaSH[[_3YMFCJrXX[KVbVMbPKIVUBZVBdVQFb^]2[NKCPpZa_K^eSFXRPNQUDSXBe^PGUZ]1^IEANjYW[MQfVNeQMNYTC_WCdXPH`]^2WLJFPrY_dN[`YB^SRMPPHRWBlUPEST^0`JGGPhYZTOdh[QaGPPPSHSKDcWVE^W_4[NKDNqWW]KXgZQXFKNLVAYRDaOTKaX_2^NJDLsV^WKbhUPdJMMMVESVCa`QE_W]2YPIBNoXU]KXeUN`JKJUV>XVCbMRFbX_3bPIELoV_aJagSLaOMILSEWUAcbQGZW^2YNE@LnXSYLWeSIbKNM]TDXWBfMQF`^^2^MFFMoX[^IYfVM_TOHHODZYBk]QHZZ_0YLJCPmYX]MVhZEbMQP]PGWVEdOPH^]`/_NDHPmXXVN_dYNcHMPNTGTYFgUSKdQ[2VNKDMmVT^M_hXP^HMMOTESSCaPTD_[a2dOIFNpWW]K`iTQhHLNPTHVZDfWSKaS_2VNGGLnVU[JYcQNcHMJNTEUUCePQDbT]1eNHEMnWYaJcgQLcIMJNRDVYCbSQI_X]/XNDENmVWXKVgQNfJKLPTHVVBiRQFcT^0`MIGNoVXcLcfUHcKPLNPEUXCfORJ[^`3^NBFNjWWXNUgWLfLLNTPEXWDgPQK`]]0^MPGMqWW]P]g]SdHJSOOFUQFfRWI^R[0]PIDNrWUVMbg[N^IOJOQESTEdSRG`T^,]OJFLnXV[J^lTOcGLMPSHUTEdQSI`Y`3_NFCNoVU_GajWNeGNLPSERXDcSSJaR_-]NIGNmVTZH]eUNcHLJQTHUTCiNRH`T]."
"`MIELmWV_J`jSObIPILRDUYEfRQI```4_NFHLoYUYM[gUJaGOIRUGTWEhKPKbe_4]NGEMqUT]J^h]McKQJOODVYFgRQI`q_+_LIFQrZRcP^]dM_HIUKQJUEEgTVM[Q_5_MMFQwSRZK`j[OeHNQQTESRDdORJbX^/ZMJFLnWR[H]eVNaGNMLRETQDgOTIbV]2cNJFNnWS[FbiSNdFMNMTFUQEhPTHaU]1YMJGOpXQXHZhSMeEOMPRHUVEfOSIdV]1cMJGNoVS_HcdVOaGMJONFTVEdPRH_WY2]MKEMnWRYKZi[MfGNLQUEUSChORJ_^[/`NKEMnUT[KdY[U_MUNNMFUYHgVURd~^<^JQKN{VP[S[gZNbG^NTNGWg<W[TF`K]#ZTHE;iOZYSYgdLYI8IKQCYY=`bUF]W[%]TLE`oR]_U[diMUF[N]QEYQ>ZYSEZV[$]V:C2nP^WOUdiP^R9FHSA[[=baTM[W[(VXLEamV]]RTckQ^N]H[RGZQ=YXRJ]X]'XXHE4pUaULScsQTV=CRPD]X=W_ROXUZ)VUKF_uW[`UWdeLZN[F`LFXZ@XYNN^V]!YLDC9iV^`RUfXOkP<FBLA[R<cXOF_V_!Z@MGbsV[YQbeWN_G=GKTDSU@Y]S@YQ[!cPKHbmTW`U]e[NbF]MTTGVZ@XYWD_V[!]PEC1tP[XQ[eYNcJ7NLW@XX=a_UG[U]&ZQIDcrUZ`TWbaO^J_J]UEYL=YUSHZZ[$[PA>3oQ_[NUc`OcR=BKS@ZW=^dSHWUZ$YQMDcsT[_RVeaNcN`GWSHYV>]TQGZ[^%ZKCA3iV_ZTUc`KgS;<MP@[Y>g_PHVW[$[^IGc|[[eWX`X@gL]O_HIWYDWLNMXV]!ZIDD4[X[YR]d`OWGYOSWGWZ@XTRD_SZ!ZLLC2pQ_^S]dYQcF7IMWDWR>^]W>^U[!_QHEaoTV^R]eZOdHZQUSBW[AYYWD]W^!YOBE2vQ][OYfUNcM<IPVDYX=]aSFZW]!_PKAbtS_"
"cSWe]L_N`J]TCZU>^YQEZ[^![MED1jS_[LUe[JdQ=DNQBZZ>gcQ@TW]#ZNIAdxX]bVVcXPcK]E^PEZXAZUPI]X]!ZM@F3kW`_OX`WIZQ:HNODVZ@f_QKWR[![IKEa|W_ZN^c[QcJ9HLXEXUA_]RE^W[#^RJFapU[YPZfYN`HYNSUFWV@_WSHdT`!XMGC6qQ`[O]eWO^L<IPSEVU>]`VA]T[!^QHDasU[^N[gWNdL[MZSDY^>]ZVG_X^!^JBC3pR`]KXcXGcQ:DMTA[X>gaRE^X]![MICcpY_`RYd[I]M`J]SD[X>^UPGZV^!^MAD5gU[ZNUkWMdO<CMRA`Z<f^QGYX`!ZPKCcmWZbNYgYG`K[M^OIXXDXXRJ_Z^!]QAI3iS_ZR_h_PaHZKTRIVS>]WTF]R_!]OGE8pRa]N[g[M^K<JNSAYY>`^SC_U]#^OIGaqSZ[O^hXNdKYL]QIV[>^UTH`T^!YL=A6oR^[K]cTKcO:FNT:YV>eZUBaU[!bMGK`pX^cN`eUIcK]JUTJY_AZVSG`W]!]L@<4lU]WM[cVKeL:CMU@WY=eZPF`UZ!^OIGarXZaO[e]N_I]LXSG[YA[SPJ^Z]!]N>A6dV]_OXg]GeM<HGODZV<gZQKZVa!ZNIJawW^XR`bYObL=KPQFVV@g_RB]T](`OICbqWY`Q_eZOdH]JZQIUY@`VRD`S_%^L;I9pQ]YL^fVLhM9EOREWW@eYTG_T]#^MEGanXZaN_cUKdL]IVQHXZA]RTFaS]!aLDF5mU[^LadSKbJ7DNTCWW@bYTF`SZ!_OGEaoWY]O`gUMfH[LUTHT`A[TSGaV^!_NCG3nUZ[O_cWPeJ;JNTEXW>cVQG`U]!`NFHavUZbS]fZMcJ]NWSFWUC]TRJ`[`)]KDF6nT^dU]h^PdG[M]OIU[@_VSG^S`+^N:E<nSY^M]kYNgN<KPQHUW@gXSB^Q_)^NDEbmYY`O_cXJhJ_JURFYXA`QRI`U]$^LBI8lSY]H_dWLdK"
":FOSJXVAcYSH`S[!aOGBanXZ_K_fWLcGYJUQEVYB_TTGaS]!^LFJ5nUYYN^fUNeH<IOSGTXBbWTC`S]!`NHC`pUV^PamWPgG[OVUGT`AaSUG^Nb!_LAI7mSX^Rac^PhI>KMTFVYAeUTH^Sa0aLGFawUZ[N_f^OiI>QQQFSVBgYOD[A^%_LCG`kXWbQZd[GcI_IVQK]SB_OPI_S]*`KAE;fTUZH`dZLdJ=GPUFXVBdWSG`S^%^OICanYW`L`dYLeEZJSRHXWB^SSI`U]!bMCG7jVY^JbfXMfF<GMSGXSBcWTFaU]!_QHH_pVX^M_f[LdFZLSUFVWC_TVIa]`#_MHH5lUVZNbgYR`D@DPSGWRBcUVA`X`!_NNIasVQ_R^j_OgH]SWSITdB_VVE[Jb$^JBI:pMX^SfrhN_I@CY[B_V4ifLQZJ^.eNHDA~^klWYqfOaKC9]QEXV4ljUR`H^/bKOAB~`^`WbqgMfMAF[NA]_5ohXOVJ]/aMIFD~^gbV`seLcPB=[VCZX5mkVOZJ]1hLE>A~]ecVcucIfQAA_X=]]5njTPYK_0bJHBG~_ccU^uhKhSGC^WDZ[5lhUPZJ_/cOH@Gw``cXbugIcRC@^V@_Z4kfVSUJ^0eTKDGu`_dT]wiHgVCD^VBYZ4kiUP`Ka1cTHADz]e]QdsgOYGAAZSD_Y7nhLL_J^-dRGDD~^jfRZreOWIA=ZPDZX7nkSJfH],bRICD~_aaSapdM]KAC]NB][6oeTH_L[.`REDB~^gbR^q`N^M=A[SC[Z7pjSHaK].gPDBB~_cfR`q`N`OAAaT@^[7odSM`M].`PDBB~^ebS^saLcS@@QQAZ_8mkRNZL]/dPDAG|]bbV^uhS`OCAfR@cY8kdSN]J]0cJJCA|]abS_vdIaTCCdQBX]6qhSP_H^1bTHCDyXeYPevjL[CA>USB^Z6pcKLcJ_/cRFCEz]egR^ugLZBD>XQDYV6n`QKhI`.dREBDy^_[ScudK_G@BZPB^[6"
"oaRGcK^0^REDD|]c`S_vbL]K@@]TC_^6o_QHdK_0gPC>A{]bcQbvbJ^P@A[U<aZ7o`QMeM_0_QA@G|^b_S^vdIcOFAbTD_Z8m`QMbK_2bQF<Ew]abUbvcH`SCAVT@bX7mcRNaL^3bSFDHo]a_S]ygDdTCEZRC^]6n_PQeJ_3aVGABoVd^OevhM_@D;RVD][6mYRNdI_/bOGFCx]fdS`ugN_BB9PUGYW6l]TLiF_-dPGEDw__`SctcLaCC>QVF]_6mWSIfJ_1_OFEDz[f_Q_x_K`F>;RXA]^5p^SIfJ_2eOECBx]`bQbw^IaIB>YWC__7oVRNgK^/^N<ACw[eaQ`v^FdOC=QVF^]6p[RLcI_3cQDEHp^bdVawaAdOE>YVFa[8kUSOdK^3`PCEDr_`aR`wcDgS@EPTF][7mVQNdH^5bSDDDt[_^MdveNa>B9QVFYY6lYWNeG_0aOGFDw]bbP`ufNa@C8OYFY[6l[UJiF^0bQGGDv^^`QdtcLaBA;NYH[[6mVUHeI_2bQEGEv^caMbw`LaD>9QXDZb7o[TIfG_4cOBH@v[^`Nbu^JcH<9SXH]_8mWRNfH]-aO=DDx^bdOdu[GcKC=PVG]_8mXSNdI^2bPAIEs^^bR`v`DdNB>UVIa^7lURNaI]4bOEEEu`]aPbvdBfP@EQUG^]7mURNbH^5bPEHBtaY_KcseNa>C>QXEXY7jZYNd@_-bNGGEv^_`LdrbNcAC;QYHYT8m^XJfE_-dOFHEv__aM`saK^BA;QZJ]]7lZUIgG^0cPFKDu]a^Maw]KbC;9QZHY`7m]TFfG^0aOBI@s^Z]L`u[JeE=<TXH]a8lUTNeE]/aN:GAw^`bL`u[HcH=<PWL_Z8mZTNcG^/bOAJEt__dN`s^@hJBCUUKaZ:mUTMaI^3aMEHD|__aNbtbEgM>FSUJ`[8nUTL`G_4dMKECva[[HcvhNa=A>NXFXY7iXZKhC_/bMGGDx^_`KbthOc@D<PZGXU7i[WKgC]/"
"cPEHDx`^`LbsdN`AA<PZKZX7kXVGgG^1dQDJEw]b_K`waMd@@:RZGY^8l[UHgH^3`PBJAz^Z]K_u_MdC>;UYI]^8mUTMeH]4aN>GCx]_eKbw^IaDC>QVJ_^8lVTNcI_7bO@LEv`^dM]tcDgHD>UVH`X8mSTNaJZ5`NEHDza_`J_ujDdJBATUI`[8pUTMaH_5cNFHDxdZbIcxhNeBB=QXDUZ7jW[MgE^.bNEEDy[[`MdrgNeBC;RZFWW7m]XJfEc0dODFGy^^aLcwdMbCC=Q[JZZ7mZVJgEb/dPDHEy]a`KaxaNeB<:TZEX^7lZVHeH_2_OBH@w]Y^J_u_MeD>9VXHZ_9nVTMeH^4bP<GAz__cKau`KdFB;SVH^]8pWUPbE`4aOBLEy`^dN`tgDhKF>VUH`[8lUVLbL[3bOCFExa``MbugJhJB>TUE]X7pUULaE^6dNEDDyeYsTvpxMnK2!aV.]x!zgZJvYa!xa;11~e}uWtwvJfN/!dX+]s!vo^Gsii!}aE-7{fytYwwuRqT3,kX+[m!zhXFqli!z_=*3yfwtUtzrOlY1)mY+[r$|sTErsj!|b;*8~gvvUuuoSn]2*tX+`q(zhSFuqj!{Y@.4vltzUwypKm`3*uR-Ws*smTHpUg!~V@,;ofp{Vp~tDm^;*qV*eq!xjSJupq'xUI)9tpsvTt|uGya8*fY-dn#znUBtxj!|b=)<~kloV~bqGl@0#dX.[e%{rSDsdc*~`:37tfytWvepJkD4$gW/[q$|q]Eumh!yb>20|jvrXxopGkK.+hV-Zm%{oYDpqj!|a:27yjxtXsnmFgQ0*p[-cj%zlVDtyj#|a7.0zfwtVrrkGhZ+'r[+aq&{oWFutk!wb<09ydyvYwygEp`1)nV-]n+omUHvVg!z`7-4e^sz[s}oHq]4&u[-dl#ssUInXp)|[>1:~fu|YqxqEy_8,tX.fl%xiWCrjo$yQ;.7wbvnT{osHh@5'e[/^l$|jRBu_j#{]>31{jw"
"t[yrqGnC/(fW/]i#~lYBtZm$|a:19whsqVv{nFiI3-hW0^p$|k[Du[n%w_:2/yhvrVu{kFlP+)j[.`n#|nWFs]n!{`917|duvStyiCjW4)mZ,bj'|jVEwqn!v`900qewwUu~eApZ1%rZ-^o(wnUFsWn$z_628ifuxVs}l8q^5+g].fn(tiVDxhp&y]:29mfvxTrzp;x_4+fW/go&tfXDvUm!w`6-;q]upW}nqGo@0&_W1]m&~iU>u^k!}]938zhvtVwwpFl>2*dZ0^l$}g[BxYo!xY921uirrVy|lDkF/)b[0]p#|iYCtXn$x^907wftrSv~hCpM2'k]0co&yiYFvYm!z[:11yhuwQw|e@oR-$fY/`o$}nWFv]m!w_806ukuwQv{h>pU3(k[.al%xdXDuZn$x[:06ojqyTu~l:qX0)d]/en%yfVDt[p$z];29mirzVt}p8wY4,iX1jm&rbWBsXm#x]919hfnrWzysDp;1)aX0^h%xeW@xGi!{Z:14ubsuTwvoDlA0(aY1]n%|lZ@x_n!{]637zkorTxzkDqE2)g^/al%{dZCuUn!wZ622vbrrRx~fArK-&]]-ap$}hXCwRm!zZ736tiqwSv~e@uL2%d[/cp%xcXDxTn!yY8/2rhqzTyIg@sP.![W/bn$~fYCwHo!{Z<27sspzUv~n<rQ3*f[.go$t_XCsZo(yY<04rknyTwxp;wV0,_[1ho#{dYApQl!zZ;37yimuUzvsFo90+`T0[j#xmX@sBj!~Z92:tkpvUwyoDq@3-gZ1_k$|f[>xFl!yZ236vhnsRxzjBsF.%_[0`m&|fYBuNm!{Z447ujpuRw{k@sH2'd`1cn%zcXAwPm!zX922rgmvQxrg>tI-#^[/bp&{cYByHr!zY836uqnzRvxi=tJ3&aZ3dp%xbYCsHp!xX833unoxVwwk=vL0'`Z1fn$zcYAsRm!zX936zloyUwyn>uQ/0fY2gm#y]WCrOk#yW;12vinvUxuuFs:"
"2'iY.[m&yf[@u=i.yX606vgquSvyrDuC1+^]/^l%~h[@wFn({Z538viovRxzpBtE1+c`/ak%{`YCuEm+xX434tgmtNu{mArF-']^2bl%~dYBuBl-zW616shkuPv{kAsF0&c[/an%z`V@wEl,vW;21sjmyRxyl@uF3%^X1am'|dY@uCo!zW737wllzUt}p@zI4&bX/do%z`YCqDq!yV825wknvSx|v@zP/-`U2gg#x`W>rNl#{U717zglsSwswFwD1+ZX,]m%~g^Bt7l!|[608xgovVvvuBu@1+a[.bk%~d[Cv=m!yY6/4qfmrRxysAqF/(Z^1ak&~cYEv>l!yY506skluPv|sAsD1*ba.al'{bXBvHi!zX904s`iuPuvpDtB1$^Z/bm&~dZ>u~h!vX815xno|St|rBsD5%ZZ.en'|aZEtYn!wX;45vmn{Tq~s<wG4&`W.gl%vcZCqjp!w[:0:|kqvSx~tAzO9*bW/fr%zdWCp>k!{Y806{djGTSSAVFLK]_bYIMOVgPDTKQ[CMRLO`ONPXOPJSJEP^U[VHODWaTIXHU]INd=LdMCHKJNQZPHO`OXOQ79]^VNWKXXMOcRQkQINTJRR]MGTUKZQR;7[TQQNIXZLO^TS`LORWDTPURNV]U^@UH<_MPLDK[^JReVP`PQUX>KO6^DYXSW-_I8`USL;HX[RG`^X!TKKcKVH7Y<^RVQ!X.<^QTIHG[`P!KUXzVR]W7XQ=^O_^ZF&T~TbLIVLMb[HE!QY[MeLSSN>TBKN`S]WOQNTfRHXMV^FLXNKePMPWNNIWJMO[OZUNIHT^VLYLX[IOfHIhMHOTMSSXNKN^OYPSC8XYUSUN[YCN_UTfNLRUKTU]ULU]T[WXG9_YSQLM]]NS^QQ_MKURETTZTKO_U]D_JFbVQNAO^_IVcZSaQPPO5UNUWT[XQ[4^-=dSTS:S]^6QWSTnVMN[DUR6RDWJWS+^!KZUSQLU]_H7OZZzXPOQ@^M9YF]VZBMW+Q"
"]TQQWV__O.8OX`Q]KTWSIW@NN[R[USRLMbSLWPW^KPZSKXQPNUJMLWCOJZPYRSMISZWMYOXZHO^MObMKNSMPTWHORaOYPSLFVXWSRP[YAP[NM_MLURNU[^RNP]X[OULI][UWPM][QS^KV^MMTQOU]WPNY^X[D^LOb]RRHQ^]QY]QN_QQOH!TbWKOTTaVGZCMb]RQIT[[NU[MYaVJNS@QX,KR]M^PBZ:P^XQQRS[]FUIUSnXQPMNW[9MPVSSJRQ+O]]OSXTZ]RFQVZ!X^JSQWJT;JOXQZVXSQD]TPZVVZKN[TMAQQNUORPVGNO[OYQWSLNVXRZQWVJNYQMTQNORNU[XKNNZPYQVOMQSWVYRWWLOYPQQPOROQXdWQLUVRZNX]OVVU]USXWQQXONORRROQVfVPLOYWZK]US[VTXSRXXST_NUMRTPNQWhTMPZTZVLYVSXXTUORXYSZSOQSWPPQNXc7KRVQ^QQY!NXURUTSYZPWYPWRVUPVOV[DES[QZOQX!OX[PVWQU]LUPVX[WYJRUUESELQUQWTWXXAYUPYWUWML]UOJQWPQQYOVHLRVPXPU[SEVVS_WVUNLXRNBQQMORZ^WMKSUPWRV^UFPVWZWUTONVOOBRTRNTXgVNIOQPWOW^UITU]ZUUUTOVRRBTUSPTVfTNISUOWQYdXSQTXVSRVTPWPM5TVROTUdVPLQRRTPWbVSPRVSURTSSVST<USOPQUZ@LMUTRPSZ]VTQPUTVRWQQPQTFUTSTNVPJESTSSMTV]WTRPTVWSXLSVUSES[LPXTAXMNVXRSRUYXFVUOYXSWPKXSOWPWQPTUJXOLRVPTQRZWDSVQ[WSRRJUSQXRSONUWXXQJQTQUSR_V=QUUYXQQSMUTOMRSSLWWbYSLPQNUTTcWDRUX[WRRWNRSNLTVSMYVbWSKMROTSTdXLRSRXVPQVMUUOESUOMVR]WRLQRMSTUcXPPRRUXNPTLSUPNTSOOWQNWQMTSPPSWbXORROUYMR"
"TJRRSYTQPRRPEQOQQVTNTT[WPQPOTXQURJTSVVRUOOWQ2YTNUZSQPSWYMTVOWXSTUGTRUYSUQNUSCWTLTYSSRRZXJRUMX[QQSJPRP[QSPOWSOXXMQVSSQQ[WGPTRXZPOSLPUQYSSTNZTYXVNORSSUR`XGQTXYZQOYMPUOPSSRMZRXYTLNPORTS`YLSSOWZNMVMVVMRQTMOXOQXVMRSPQTRbYJSTNV^LKVKRRQYRQONXNEZUNRTQPQSYXOPSJU^MMUHOQT]SRQPWQ8TVQWXTQSS[YOTSLUaRQTHPQTXRTRQWK!XYOZ[VQOSWZNTTLT]QRTJQTUYPVRSWK6YVOVZTQRT]ZNUVOV`SRVJOQSZSURTWRHWWOTVUOOR`YLQTSVbQOTKPSPXQTQTZOMZWMROTQVT]ZLRSVXeQMXNMTRSTUUUZNIXXLULSSRQ`ZMPTPV[SKTNQUSTRQNSYPHZVMRPRPSR_YNTROVcOHVMPPTSQRQRYO:ZVOWUTQQR_ZQSSMVbRJUHQPVZPSSTVL'UYQW]TOTQZZRTSJTdOKSIPOY[OV";
const int NB1[NH] = {-4,0,10,5,-26,18,6,-20,8,23,3,-3,-6,25,32,24,-15,4,2,-6,27,56,22,19,3,-16,8,-4,7,7,-12,-6};
const char *NW2S = "LQQgO=JnQ5QDO[S4R*R(PiKLT$OHP)QPIzPwHrT:OwQQYxYHM|OrP6S5REOeHdMeTlO;QXV0Q@O^QFSbNdNrPIVvM=QYPyONW)P'Y}LyQ/OWFRGsS%Q(PaM}NMQ@Y=S]N:RnNJNRR(QFN|QKS&Q{O*L)S;NlP0RaM9OLJ5RPO#Q[WGZcMyRtQ^R|S,P9KnN;RjN6RNROQ_OZR$W:MdNtR2U`M}R7PpNUSkQXWhN@Q|O:HZG)R~N'O:N2MaPhUsR}N^SiNHOmS|QTNbM3S-QxNXL[RnNLOxSKO.NuK>RENTQ+P^XiN<STQ}RiS0P=LoNCRHM@R]Q-PCOMRJYfMfN{RjTzN<RQQ(MbR#R)VGNYRNOhOkHJRkMOO$NEMfPcT]RrNlSRNIO~V$QaN^K#S$QmNAMJRpN<O`S+O^NILERON@PiPzT0NIS]R3RpR}P/MYN>R@MBRdP~NDO>ReYNMvO2S*S}N6R`Q>McQXR]U+NVRdP-QwKeReM8NyN:M{PnS^RsNpRhNCOvVEQuNTJwRsQWNFN)R{N2ONRCOWN4M*RMN.PiP<=^NESGR7R{RkOuN-N<R=MqRjQ-MGO)RtX.N/ONRtS3N&RpQNN7QWRzT8NURtP1R&`hRgMNNwN,N4Q#S&RrNlQ|NAOhU}R'NHKfRTQJNWNCS$N+OLQxOBN4MfR@N!PnP#Q=NBR}R5S$RQO`NONPR=NSRjQ;M#NxR}VDNMO_RXRrM|RvQTNlQgRtSQNeS!P-Q{OzRhMwNxN!NOQ7RWRWNkQCNHOVU_R-N5LgR.QLNcNFRpN*OUQjO/NENnR2N%PrOfQ>NFR_R1RtR6OENZNkR:O1R`QLLyNuS*TYNpOaRFRbN,RnQNO-QxR[R3NqR~P(QsOmRbN6NzN+NiQPRBR;NiPuNhOFUjR(N-NLQdQNNfM&R^N2OmQ`N}NZP:R&NNPoO6QFNQRQR+R^QwO.NeNyR:OvRFQ]LYNzS/R:O3O`RBShN:RWQ=OIR,R5P0N}RdP+Q}OdRXNGO!N9O&QeR(Q|";
const long long NB2[8] = {-12636,44457,50217,102291,168519,142284,94978,16038};
//@NET-END
int16_t NW1[768][NH];
int NW2[8 * 2 * NH];
int dec(char c) { return c - 33 - (c > 34) - (c > 63) - (c > 92); }
void initNet() {
    for (int i = 0; i < 8 * 2 * NH && NW2S[2 * i]; i++) NW2[i] = dec(NW2S[2 * i]) * 91 + dec(NW2S[2 * i + 1]) - 4140;
    const char *c = NETW;
    for (int i = 0; i < 768; i++)
        if (i / 64 % 6 || (i % 64 >= 8 && i % 64 < 56))
            for (int j = 0; j < NH && *c; j++, c++) NW1[i][j] = dec(*c) - 46;
}

// ================================================================ board
struct Board {
    U64 bb[6], cb[2], key;
    uint8_t mb[64];
    int stm, ep, cr, half;  // side to move (0 white), en-passant square or -1, castling rights (1 K 2 Q 4 k 8 q)
    int16_t acc[2][NH];     // network first layer (without bias) from white's and black's point of view
    bool mir[2];            // that side's king is on files a-d, so its view is mirrored left-right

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
    void upd(int p, int c, int s, int d) {
        const int16_t *w0 = NW1[c * 384 + p * 64 + (s ^ 7 * mir[0])], *w1 = NW1[(c ^ 1) * 384 + p * 64 + (s ^ 56 ^ 7 * mir[1])];
        for (int j = 0; j < NH; j++) acc[0][j] += d * w0[j], acc[1][j] += d * w1[j];
    }
    void refresh(int v) {  // recompute one side's view from scratch (its king crossed the middle)
        mir[v] = (ksq(v) & 7) < 4;
        memset(acc[v], 0, sizeof acc[v]);
        for (int s = 0; s < 64; s++)
            if (mb[s] != NONE) {
                const int16_t *w = NW1[(colorOn(s) ^ v) * 384 + mb[s] * 64 + (s ^ 56 * v ^ 7 * mir[v])];
                for (int j = 0; j < NH; j++) acc[v][j] += w[j];
            }
    }
    void put(int p, int c, int s) { bb[p] |= bit(s), cb[c] |= bit(s), mb[s] = p, key ^= ZP[c][p][s], upd(p, c, s, 1); }
    void rem(int s) {
        int p = mb[s], c = colorOn(s);
        bb[p] ^= bit(s), cb[c] ^= bit(s), mb[s] = NONE, key ^= ZP[c][p][s], upd(p, c, s, -1);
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
        if (p == K && ((t & 7) < 4) != mir[c]) refresh(c);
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
    b.refresh(0), b.refresh(1);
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
bool optMopUp = true;

// Score from the side to move's point of view, in centipawns.
int evaluate(const Board &b) {
    int bk = (cnt(b.occ()) - 2) / 4;
    long long sum = NB2[bk];
    for (int k = 0; k < 2; k++)
        for (int j = 0; j < NH; j++) {
            long long v = clampv(b.acc[b.stm ^ k][j] + NB1[j], 0, 64);
            sum += NW2[(bk * 2 + k) * NH + j] * v * v;
        }
    int w = int(sum * 400 / (512LL * 64 * 64)) * (b.stm ? -1 : 1);
    // mop-up: against a bare king, drive it to the edge and bring our king closer, so the mate actually happens
    for (int c = 0; c < 2 && optMopUp; c++)
        if (b.cb[c ^ 1] == b.pcs(K, c ^ 1) && (b.pcs(R, c) | b.pcs(Q, c) || cnt(b.pcs(B, c) | b.pcs(N, c)) >= 2)) {
            int lk = b.ksq(c ^ 1), wk = b.ksq(c), lf = lk % 8, lr = lk / 8;
            int edge = max(3 - lf, lf - 4) + max(3 - lr, lr - 4), near = 14 - abs(lf - wk % 8) - abs(lr - wk / 8);
            w += (c ? -1 : 1) * (200 + 20 * edge + 6 * near);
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
bool quietSearch = false;  // no info lines (data generation)
int lastScore = 0;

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
        prev = lastScore = score;
        TTE &e = tt[b.key & ttMask];
        if (e.key == b.key && e.bound && e.mv) best = e.mv;
        long long ms = elapsed();
        if (!quietSearch) {
        cout << "info depth " << depth << " score " << scoreStr(score) << " nodes " << nodes << " nps " << nodes * 1000 / max(ms, 1LL)
             << " time " << ms;
        string pv = pvLine(b, depth);
        if (!pv.empty()) cout << " pv" << pv;
        cout << endl;
        }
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
    initNet();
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
        if (cmd == "uci") cout << "id name QuailChess\nid author Joseph\noption name Hash type spin default 64 min 1 max 512\n"
                                     "option name Contempt type spin default 0 min -200 max 200\n"
                                     "option name MopUp type check default true\nuciok" << endl;
        else if (cmd == "isready") cout << "readyok" << endl;
        else if (cmd == "ucinewgame") clearAll();
        else if (cmd == "setoption" && tk.size() >= 5 && tk[2] == "Hash") ttResize(clampv(arg("value", 64), 1LL, 512LL));
        else if (cmd == "setoption" && tk.size() >= 5 && tk[2] == "Contempt") optContempt = (int)clampv(arg("value", 0), -200LL, 200LL);
        else if (cmd == "setoption" && tk.size() >= 5 && tk[2] == "MopUp") optMopUp = tk[4] == "true";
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
