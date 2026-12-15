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
// (768 -> NH) x 2 -> 1 SCReLU net, trained on our own self-play data (nnue/train.py). W1 holds one char per
// weight (91 printable chars = -46..44, no quote, backslash or ?, pawn rows for ranks 1 and 8 left out); scales: W1 and B1 64, W2 512.
//@NET-BEGIN
const int NH = 32;
const char *NETW =
"TNRaV`OXOYLOQbPTSUPTPTSRRRWVSOtSTRV`O_OYQViPSIPQ<UOOKQNNHOUUSIvSRNW]SaNXQTEUQXQR!SLPMRQNGPRSSNvSQLZZO_OVPUY@KKOQ)SOUOWSOHNRURNvSOQU[QhNTNTLS[SOOMMRJMERSPFPUROsS=VW_IeOTMWONHLPKSHTYOhRNVOQTKKvVSVSaS_ORPWQQVQWMTFSSNCTSY_QR(LtTGOSbObOSUWRQOQTPRNSTLUTLU]RU!PmSSQS`U`PXQYJOPgQSTVPSPTQQPPXWSNSSSSVbTaPWRUdOOHSPIULMMQPNLQTVSMsSTUY]QbO[PU=WS^PN1SPPOUTLIPQURIsSMT[ZQbNSPVVAGJONAQOTMPTMKMPURRtTPWY[JeOVPVPW]VPKQNRIOMSONIQWSMsSIXXaMkO[NUOPCKSPSGVZLVVOQKPPOPsRTWUcQ^ORNWRRWSXKSIXQQKROVYPV:MrVLOTbNaPXTYQQLPXRQMRRLPTKU^QT&PtTRNU`TcOVPYOOOgQSUUPRLQRSQReXQItSQSYbVeOYSXdLPISPOUNOQRONOQWYQMsSVRZ`NdOTQYF[QVRPKTONJRVLMRSSR@rSRW][QbOTR]V(FPPMOSSUQQWLOMRVRQrRNV[`IlNSR[OX_TQIRPVALOVKPIQQQMpSUWW_HiPUN[OM=LUNSKY_PTTORKPWQNqRPYVeQ`QPK[TQYUZMROYJMSTIUUPSLSpUSOVaMcPVNYPPMNYPQPRTNPTNUZQT;PsTPNW_UcOXS[OOMhQRTVPROOUSSRqVQIsUOQZ_[fO_S[bOMQSMPUOPPRTNQSbWOJrRURZ]QcPTT[E`PSSQQVSNOQYNQRTYP9tSSQ^^VePZS]X3OURHQTX[IRXMSQOSPIrRESZZFgOWT_N]XOPHQSZ=QO]LSJPYQRsS`QZ^BgQVU`QNBNUKPOaaJQUVTLOUPOsRFVXaR]QYS_QRWP_KPSYKOSW;UPPTNWrTXOVbJcOS"
"OXQMMN[EORVRKTSYTVQXGQsVONZWYfL[V^NLLkQNRVRRNOXRTS|WNJsXJT_W`hO_V]iQKPPQNWQNPQXSTTmZN@sUSNYWUePZU^F^JQSONYXSGO`ORWWVO;tSOO^VIbQ]Z`X8TXPONXZ^OQURTPOVP>sRFJ^SBdQ[YbRYcMVKLXWOEK_JVMOXOKtVbL`V8fRV[dNUIKPFMQZkOMYZRQMULVsWIOYZSaR]``QRZPaNKXXUHPY0USMYK[qqUQY[OfP[NYOMPN`GLSYTMOSTSVPTJQT[M>c7YcV^[cGGDlRNPQTJNQVPTR~YJNl~EF`UZmS^[eoNGPXUMTnJ@UUQQSlVM>p~K>^TXiZ!ZeE]CSWSKTUQNS[SPQXXL=o~LFUU9gXZVddCZ]PLOUUb@UMSPRTUM=o#H>_TFlST[hLWj>^LLTRaQNTCRKTXNGo@X@`Z*nX[ShWJ[QYHIQPn<XWUOKR^JUn`DKW[OqT_PfLT[G_KHUN[QPT(QOS^Hcp{OJaBFcS^BZKELLhFLTTM4VPWQXUaFVhqUOYrTBFoULLPEPPCE]JHLL_DVZUQHMmfRGWkR[DZRJHOCMNFA^LHMIZHSWRQJPpVOJ]nQaD]RKLMEMPGA[NFLGVHOSTRIKnXLJXmOgE[SHKMDKNFAWLELMZFMTRPIJoUQIWlQdEZSHILDMLEDSRKIGUHRXRUGLmXMPZhQeEWONLIFNNGJNIDLG[DXZRR>Kl[PJWkPbEYPLJNDKJEOSNHHIUHZ^PSBOrYBLZoU`FMTOONCQGAKUKKHSZHWWPN=OnbSIXlN`E^RNGPDORFA_LHQHZGRVXSJQp^NJ]mPcC_SKPMEJNEA`NJLGSGRVSUJJoZLJ[lMhD]SLJJFPNE@YJFMIZFMUSSJLn]PH^iRiC]TKLNCIMEAWNGLGWHOXRUGMmWNH_lPgCXSMILELKGFSMGKE^GSTRPHKnWLK^kNhEYSLKIBLLDGOKEKKTGUTORAKnZNJ[pNhDWTNNLGMGF"
"MMNGKG]KZZOQDKk[OP[jQgGWSOLJDMKELPMFMHUG[XRT<Ll_QKVkRbD[TLHLEJLDK^NHMI_HRVTRLOn[ONakOhB]ULMHFKOED^IGKIRGRWTTJJo]MJZjPjD_QLEKDKMEBXNGOIdHMVRUINmZNLckLgB[TKIJCJLEEVPHJKQFPVQPGIo[KMaiNiC^SMJJEJJIESMCLCdGQSOVEKo^PH^nMhCZTNHHEKLBJOSFJKQGTVQQCLlYKK_jNjDZRPKKDMFIKPLFLD]BVVPUBJm[JLXlQfDTTOHOCJJ@NTNLLOVGYWPQ>On^PK[lPbB^SNGQBMREH`NFKK^FTXVQKInYOMblPfE]ULLIDEOGC]NELK]JQVSYKOo_LLaiPg@_QLFKEIOFFZQFKI^FRYRTJIo]MOgiNiDYUMIECHKKEXMFMF_HRVQTILn_LMcgJiBZPKKHBLJHHSNDKH[ISXQSGIn^IMcjMiCZUPHJDJDGJQOKKF`HSUORDLm`NG`mQlDXRQKIHLIFLRPDLLVJXYQPBIlaPN`iOhF^WPKJCN>ELSPJKG]EZXOXFLn]SNahPeA_VIFMFMRAK`UGIGVDVUTXLNn_QK]hTfB_QKLIDGPBK^TGJLfBRZTTLNm`SOfhPhA]TNBNEFLGH^PFKHVGSYRSJIm^MObgNfDaRMLD@JKFJWPGGJgGQYSVJMnfHQciQiB[WKEOGHJFKTSBNGREUVQSIJmcMRfeMjC^UOJI@LFGMRMIIFdAUYNUHImcIM`gQgDZTLJJFKMCMTVFKGTIXYOWGNkbQMbfNjCYZNKM>L@CNVNHIHaCYYMOJFo`SNcfQgBbVLIOANOEM`SDKJXE[XRTOMnaPPZaM_BaROMO=KLAN`NBIHdDVWUVMJldQMdhOcC^VJBLCDPDJ_PEJIWBTZUULKmdOQcdKfA]VLICDKJAL[MFLGcDTZRVKJk`MOdeNgB_WNFM@IK6NYQFJB[DXXRSKLlcQJdgKhAXTMIJ@JKDOVQEKGcH"
"Z[NTIFkcOJceQiEVdKGNAJWBPYLGOCY:]SLRIFljSMcdKiE]UPNGENDJOYLDLLaD^UMXIKmcUL^g[aG`SOKMCJT@O_RHIMfCVYOXOTobSOdfRbB_TNMQCJOHNaTFIIVDYZSQNHlaNOZaGcEaSLQJ<QN;M_KBJGhIWXWYKOldQJggRgA]QOHMEIJAO^RGJGWH][VRLLjdOOedJgB_TNLODHDEO[GKNEf@]WPXMIlbLJaeLbCYaMHMEJN!P_FGM<TD^XOOLHkcQIedLmD[UQMP>LEIQaNLKIdC^ZMZLTn^PI^gXiGYQRLNCOS;N^WEINSN[YPUKQodQV^HR`AZLTUF7^UVSZV9LNdPY_cJTPmNXIe]PbDaZPQQDJRBNbXELNPOcSWYPRm_WIddWbDdVJKJFGPNQ`RHFLgK_[UUQQl[VLieRd>`TFNSGIKGQdMHNQNJ_]USMQhbUIdeT`:aVIQLGKH.QbLLIOaF_WPTLNlbWBgcWpCeKNLRLLNYQdHLKPWOaVPUNSjaPEfeWaA_XLQNJO=KPdGQRQ^M`WNVNRlcLJcXZSCdBLRSNL!LQ[IPBIP=ZXNYQXc^RDSiNfAb[REEDLP@J`LDeIXHT]PKHPl[VIZjLeC`SHNMENHI<[LF7GU<SVQaIGoZQDWiMfB`UMLKFGLD>ZLGeIZGTXRLIJlVOHZhOlB[UIJJDLJH@XLG6CYERWR`GKoYLFWhKhB]WHFLBHMBCTOFfN]HQXSMEImZPI[iSgDUTIJKEHLKJWLF7@WGZaT_AMnZHGUiGaC^QHIHGFRBLUIGgP[AU`UN<IlZSEWfSsBXVQJIHMRCOVPD8A]C[]Ub3Ok_QHXgKgA_XQLKCLMDL_IF:DYFWWQdGJn_PAXkLlA`YNCHEIQBD]JEeHTGPYRMILn_QJ^jNiC[VFNJCJJH9ZNG8FZCPWP`IIoZPG[gLjB`WIEMEIKD<YMEeKZHOWRNHIlXNKZgRlBYWHHIAGMHGUMG7BYETTR`GLoY"
"LLYhIhBYUFEFFHMAKQMEfMXFWXSMEHl^MKXfQqBZVJIIFLODJMJF6@XFW]Sc6NobQFXiIlBUYSHNCHN<KVOChJ[EWYPL1Mo]SF]gNmA_TNFLECPDH^MEiJ[GRYRIHHm[NL_eHjA_YNMJBJPHA^KF5G[GPWPcHFoaKE^hPlB`VJ>BCGMC=[JBgHYJOXRKHNn_PHaeKlBZUFLLEGII=VNF6HXDRVQbGFp^ML_hMjA]UFCDBEKFDVLFfF[JSVTNFJl]LK^fNmB]WHJHHLKEIPME4HYCUVQb=No`NH]iJl@ZULDKDDOCKOMGgFYGXZQL7Mn^PI_fMhDUYNKJCNLHMUNF7G[DY^Qb6PobPI]fSi@_WMLLBJQED_PE6J_EUXRcHKn_QGbiNjAZTJFJCBNGB^NBhIZIRYSLIIn]NJcdLiA_WLIGCLNJEYKF6H^HSXRcGLpaHIefIj@^VFCFC=LGEXMAgH]JQXTLGIn`ONcbMlA^TEJGFMIIESOJ5BZCRWRd@IpdFK`iLn@]TJCJEDIDETPDgGYIUWPM>Lm^PGafJmBYUJJJCKMLIUMH6C[FXZObALpaKFZjLi>^[NHLCHH@JWOFfJ[CVZPMBPm^NH[hPi@^UIGIDHNCE^ODiJ^HTYRMHKm_PGahQgB]WJLJBGOFG]SF5H]CTXQcGNp`NIedJj@ZWFBJDDOEGZMDgKZHSZUOFGn`OJfcNjB`XKKEBJNGHVNH5DbERYTc>MpeLHdfNk@_VIBJGBHDGVPBgJYHTYQMBIpbPIfcKh@]TFKJ@JHODXOK2A`>WXPbCFqcJF]iNl@]RLFIGFKAGVPEgIYHUZRNFLm_PJbbNjCZZNKJAMJKGWMG3D]BXZObGJo`QGafTk@XVJJLIEOHJ]PJ3E]CUXPdHKo`LH`dJe@_RFEFG@NDJ]NEgHZHTYWNFKm]PJccKhA]VKHJCIOBK[QE2D_CUYUc>MpcNKccPh>]WKEGDEN>IXOGhJ]FTZRO@KnbNJebOhA["
"ZNIMCIJFKZQG0Fa@XWOcDIqcPDbeOg=ZWKCGCBL;IYQEhDXKUZQMHDoeLFdbMgA_XJLKBLSJCZNF1F[@WYOcIJp`OF`cOl@[]JELCFI>DZPEfIZNTYNMGOm`KE^bPlA[TNDIBHOIJZNFiJ_LUZSHDFl^NK``LhCYVMNKFGNDJVNG3D[AWVVc<Mp`MJ_dNi>ZULBLEGMBJYPGhH]HV]UM>Om_OIabKf@ZWKOICLKHL_NI2G^DZYRdDLp`NEacPh<ZWKFKDEODH^OFiGZJXZRNGHo_PEbcMfA_VNNKBOMII[LG0H_HXWPcGKpaOD_bPiA[XNDMCEK@GaKChGVEXUOMGKn_OH_cKkC^WNNLDLESB^LL4FZ9XVLbHIo^OIYbTl@[UONKHJOFKTRJ6F^DYYSd;LpYLIbcOj>YWMDMG@LJL^MGhH`L[YSM>Mm_NGb^Ke<^WNHKELKLMaOI1D_B_XTbBNq^NG^eQj<^SKGJEFMMKaNFgL[O_]TLGLm[RFcbRe>^XMMIEJPIJeNG0PYK^SQeHNo^SF``Mh;aSMGKEISXIeMEgJZJ_XQNHKmYOEd^Lg>[WOKMENNSJ_QF4M[FYYMeGMn`MB`eRh=YYLBLCFQ>E_LDfFWHVYQKGOn]RFftOv9g[JDG>HLNEdE@HN_G_^YU:JrYREfrNy:kZCMJ@@LKAdI=HNcFY_WT:GrVREctPx9h[G>J=FLN<cI@GP_HW_UX:GqXNG_vLy9cYJD==DKK@bD>HM_HY]UV:Kq[KDatJ~9cZIEHBDLKE^E9HI^H]`RR<Kr_JCatI}9dYIBI9BHKDYCDHS`I`aSU:Jr^KFfqPu;bVEHKBFCMDXFDED_D`VTW;Ks[MDftKw:`TIGI<FGKE`E>EK_A`9SS3MsZQDgvPy9hZEHJ@INNBcH>FO`HZ^YV9IqVPFgsQ{:lZDLI>@MMBbK>FNbGV^VT8HpWPEduOy9f[G=J=CMO<cH=FP]HV]TV9FrXNC`vNx:eYGD>@DLL"
">`FAGN_HX]UU9JqXKCavI|;cZHEICCKLC[E9GM^H[^RS9LqZOCctI}:cYGCI:BGLBTDDHN_I]^SU9KqZHGdsLw;`YGGJ>FDKCTFCGN^Aa^RT9JsZJBgtNv<bREGJ>FAMAZGBFJ[EbDSW4KrYOAdtRw9i]GFJ<ILPEcI>FM_JY]XU<KqVOCctOz9k[FJJ@ALNAcI=FMbIU^WR<FqURCdtOy9e^C>J@BKQ>`K>GN_KW[TV;GpUMCauMx9eXGD<ACIO@]F>FM`HX^TU;IqXO@csI|9eZHDICCHPDZF7GE^KX_QS;NqYQCcuF|9cZGFI;CGOEUGAHN_IY`RR9KqVQCbqMx<fYHHJADAMFTICFDa<[aRS:MqYQDdsNz:^WIFIAEAIDWEAFL`A`XRV5NrZNAevQy:h]HEJ<HLPFdE>FM_JZ]VV<JqXOBfuO{9h[FJJ==KPAcJ@EK_JZ^UT=GrWPBfvNz9eZG@H>CJR:bG>EM_HY^UT=GqWMBduL}:bYGD>@BHS=aD>FI`JX[TU<JrZKAcuF~:dYIEH@CHPE]E;HH`JY^RR=LrZMBetH~:bXHDG<CEQGWCDII^HY^SU;LqXPBctL|;cUHFI@EBNGWFBHI^A]`RS4LrYRAdvL}:bVJFH<D@ME[E@GK^B]]RT0Pr]MCfvS|9fZIFL<FIOGdE@DJcJ]ZRV>Iq[NBivPz9jZGHJ>@JPBdH@EL`H[^US@IrYOEgvPy9d]IBM>BJN<cG@DLcGW[SW>Hr[KCiwO|9dXIDAADHMAaDCFIaEY_TS@Mr^HChvI~:eYIGLCDFNE_D@FGdH[^QU=Mr^MCfwI}9fYHCJ>CDMGZDFHG_G]^SR;Mr]KChtL|;fWFFKBE<NGZFDCFd<]_ST8Ms^NDdxK~:dYJFHAFBHF]GBFH_@^ZRT1Rr_MChwSz:fZGEL<DIMFeG@EJeJ_[MV@Kp]NElvPz9g^FFK>>GKBdGABL_H^[QVAIr]QClwNw7fZHAL>AGL>dIACKeH"
"Z_TT@Kr[MFlvNz9dZHEBAGFIBcEEDJbGZ_SV@Mr]KDkwL|9eZFDM>BFHGaHAFFcJ]_SS>Nq^RDkvK|:bYEFL=ECJH]DGDGdK^_RW;Mq]KDlvN|9fYGFL@EAMI^HGFGe=]]TT8Pq_ODjxN}9daKGJ@EDMG`GDCKdA_[QV2Rq_ODktTx9h_GDM:DJLGdF=BLiI]_MV@Lp[PDmrPu8i_EHM=>HLDdI>CMfH]`ST@JqZRDnrPu8g`G>K<AIHAcI@ALgIZ_UT@Lq[NCnrNw8f_GCE>DHGDcF@CLeI[^US@Nr^MDkqMx9f_HDM=BGIG_DAAHfG_^SS@Mr]OCmuKz9d]FCM:CGGI^FDCJgK`_SS<Nq^LCmqOz9fXHDN;EKNI`GA@IgE`_TS7Pq^OCktN{9ehJEK=EGIH`ABDKhD_^SS4Pq`OBitVs9c`D@L5DGJFeF8DJfFb]LU=PrZNBmmUt8a`DLN8<HLEeD9CKfG_^UW=Mq^RAlmTr7j`F;O9AHIBgH=DKgF]]XU=Pq`NAlkOu8c_HGG;GGGCfG>EKeG_^VW=PqcLAinQv8f]HCP;@GIGbF=GFfD`]ST=PrcP@ipLx7c]FEN4ECJHbFCEKcK`^UV<NrcL@lnRx6d]FEP:CDKHcG@GHeA_]UT8Qq`QBkqPw7bfKFL7DFFGeD;DMfE`ZVR4QqbKEvxE{$~l!79+5>@:y*'AAm=kl[U1L}_LItyE|'~h-:<,1;C=x1);As:ikYZ0L{OJKp}Ez(~h)5>*39B=u1(=Bm=flVT.LyGKEo|G{'zh13<)0:@>s+';@n:flUZ/MyEEJq|D{(yj.6<-2:>;p)(=Dm<inVW+J|MELs~F}'xk/7A(2<>@m./5En<mnWa*K~MAPv~Gx%tk!<=+6:<;o-.<Bj=olWV-H~NFHxtG~%{Z!;>(79=:q-*79q7nZT_*E|SJOuxB}'}m59;+5;A=w++;Br=ilX]0I|PKIt{E~%~m*8;,0>@;u-'BBm=elZV-L|P"
"IJq}D}'|i15=(1:B9t-'<@m;dkV[,M{KHGq~E{&}h66<*19@:p,(@Bo=ckUT,J{JGFq}Hy&xj;5:,/9@<l+'8>m9gkT^+I|MFLs|By'zj87;*38<>i++=Bo<jlVV)F}LBOqyF{'vj39>+69=>h,*8=n8mjVb(J~MEOwwD}&za-:D)18<@n.+A=o<o_RP*E{TMHwwF~%~l.7@,1=C;v+)DBq>fmUS.IzSJHszB~&}l06>,1=B;u,(:>o>dlY^0KzQIDu{D{&}m,2:)0;D8q+&BAlBclVT-K|PJFs|E}'zi17<+08C8o*):Ap<ekU`-H}MFDu|Fz&{k96;+07E:k+&>>m@fkTV(J~LIJuyD{'zl78;,36C;g)(7An;ijTa*I~NGMuuEy'{i+6<*18@<h**@>p8ikUV)J~LKNxwC~'yg/7=*43>@n,*9Br9kjU^+JzVLFuyG~'~k-5<+0<B<w+'=Cn;gjU`/L|TMEyxD~&~j/5;+/;F9u,'@Ap>fmYT+H}RJJyyD~'|l-69)2<F6s((:Ao@dkWa+L~PGFx|B~(|k%5:,.:F3n((BCpDcjVU-J~QEJwzF~&|k*7:+3:G:i(+9>o:fhUc*K~QEAztEt%yj;7<+/5F<h)(A@n>kjGT%I~DFQxvFz'ze28<+35E;j),9>p6jlSc$J}NILuyF~&{e!8;*22@;o*)>Cn:lkVW+J~WJFwyF~'~l)4:,19C:v')ACr>igTS-K~WJIyzD~'~k.6<,/:D:t)(9Aq;hiY[.J}VHI{zE~&~l-5;+2<H7r&(ADn=ejWW.J~WHI}wF~)}l(7<(5=F7m!(7Cs=fiV`+K~VEI~xE~(~n!7=*15F9l&'>BqCfjTU,J~VEN|uE~'~i-7@)37H;i&,9@p:gkT`(H~OBRyyF|(~f/8=,32D<m)-BBo6jlOX'G~QHRvuE~(}b!8@)23B=o**:@p9kjSd+H~ZKGzxF~&}l,6=+1;D;w(*7Cr<khR]/I}ZJL{wF~&~"
"m.5;+-7F=w#'>Bo<jhWS-L}YKK}wB~(~m+3<)3:E9t#*4Do=hiY]-K~YFN~vF~'|m)5:'37C8r#'CDp>hgUV*K~XDN~vD~*|n-8@%36F;p%!2Dq>ihR^,G}UDO~tE~)~p05>(04F;m'&=@o@hkPW+J~VG]}wE~)}j46A#34E;p-,7Do8jlQc,F~WEVzwE~)~e!:=+23C<p.,C>p:jlRZ*E~]JKzuE}'~n36;)59H<v$(@Ds@liSS.J~[HG~oH~)~o59>).:H=u$%5Ds@lhYX-K}]JJ~uF~'~p40A(09F;t#';Cp@iiYN,M~WFK~rDz'}m!58&27J=s!(4Bt@jiT]+M~YBG~uH~(~p!/A&.7G>r%#<FoDlgRR,O~VJN~tG~+~g!3A#04E=p$(7Cu>khR],F}XGY~mH}(~n/8B&1AG;s&+AAr9mnPT.@}_F[yvE~'~m29>'5@C9r(-9Bs:lnSa-B}bNP~{I~%~n!69-5@I>w%(3CnAudY_4GyZMS~{J~%~p(7>++>EBw()=En=rc[P3IzWJW~~B~&~j)4<(3CG>x++8Dv5obXZ0F|ZJO~{E~'~l!67(.@>=x-+;DpBoeTS.G{XD_~zF~(~j!8=)3BF>t%)9Ds6qbU[.D}VMU~{H~(~n!3=#+6ABu0';CrEpdQV/F}TF]~wI~$~i8:A-18IAv!+3Ju@pkI[.K~VK[wyF~'~_!9;.11@Ax/+>GnHqmUW,HyYROPOINSMTQLQRRXFW!WSULPLfUSSaQTOTURNHNUWQSORTQYDD!WXUOOJjQVRaLOPSUPMKLUXPNTSSRXH+AUUVJRLlQTO^NRMSSNJNNTUPCTVQTXI3QRSTPQQhLQSYPSHPVJHOLVRSBUTLRWGI]WUVKSNZ(PPVORJNUJJONVPNMWUPWWLTdXSSJRPOVPSKPRLSVNLOKVPPTWTNUWJ[cWRSLSM!dPQ=ORPYVKJIJVQUXWRNVWF_`WQURTJ!cQQ2NPQQRUMHNTTQNLQUN[G"
"S!WVVPPLhUUPaQQQUSZNJPTVQKSRUNZJ:%WTTPNNkWTP^MPMRRWOMQSVQMURRMYI!CVUQQPPmOSS^PQLQSTLQTSVPHSUSPXR'TWTTMTTiBQOYQQKLUPLVSTQQHSSQPXQG`ZUQJSVa!QTSQQMLYOLQQURNMUSTRVLTe[TUQUTRKQNFNQPNVPLNMURLPURPSVLYeZRSLRQ.WQP-MRQSVPLOJVQSUVQRUTK]eVRTSSO!aQP'NRRTPXPQNUQNKROZRWQO(QSUUTTlWVMaTQOSRYQNOTYQMVTUL[L;#SSQRPQkRVT`RRNRRYNSSSUQNSRTMYV!KTRTRRVjLSO[URJNSUOTXTUQNRUSOYV3XXTNRUWh!RVYTRJGVSMTWTTQNQSROVXIaZVTOSYb!QOTSRMGTQOTWUSMNSUTQSUTd[XPPTXU!OTFQSNLTROSQTPKOURTQQPYeZVUQSWDOON*NSRPSQPTPTQTOUQXTPS[gWSTZPR%[OT)QSSUQYVUPVSLKQN[NXVU'MQPVWUj!WWaVQJTQZVSPTUMRWRZLXXK5PRSTTVk(WO_XSKTSYSUTUROSVVVPYYDLPTMUSUi!VW]YSJMTXSUWURPTTUSMW]F[SSSVWXf!TRYXSMKSUSXYTVPUSWTRS[O_VWOUUVa!QWUVROHTSQZWSTNSSTWPOZUbVWTVSYY!PSLTSOMRRUYURTLRURYSG]YdVWSXRXJ!OV<TTRRROWYSUR]PWPZTJ[ZeRUV_QV.IPRAVSRVR^ZNQURMSNP`FUYX!MOQVY^g>XRa]RMWQZZWSXUMWSKZHYWV@QRPXSSgQZY_aROUR]ZTTVPOZUUWNZZSIPPRWXTd!XV^`SQSQ]]]VSTOZUTTOUYRRNVOZWSd!TZY`RSNPY]`WRVQ[SYVPQ[SXMVSZVTa!RYXYSSPSUWdUOTM[URYRG]V`L[OZQUT!SYVRTQOQUXbSORTXTS^R;_W_KXT^R]M%OVTTUTWRR[_STP]WWPYSCaY`NYT`MZ"
"J;PZUVTS[P`WHTUQP]GM_FT[^=HPPWXVaWVXa]STVP]YSTVOO`PF`C[W[8IRVWSSbTYZ_fSVYL__RPRPN_RU]L[WYEKONXWO`SY][gSWYJaa`PRRN_SMVLW^YHKTTWVT`RS[XdTbQL^`gSNQQaTRYORYWPERP]SSZ!P]ZYT^SMZWkSOSW`TFVTAZWT<WU]Q[N!RZ[RUQKRXVhRNUW_YJ^V4^WU<QQ_ONJ!R_^LUTYNVW`PMU_]WLVRCZYWBYW`LeEFOY^STXZOaYMSSFM_@F^HWX^!XNRQQQ[QUY`_SZXO[YSRUBPaNCc:WY^!CONNSP_VXa_fS^]M`]TOSQN`IQ]DX[]%GLSSRR]WW_[gSa^Ka^_SRNOaSFWNW^]BIPTSSRYUS^YeR`TLa`iSLPUcOIVEV_]IGHTTMPSLM]Z[S`VPZXhQLTSbWBUOB[[L@MS]NYMCP^`UTSNLXSjTLUTaXG^R6_XP9JX[FJKCP^bPUUXMW^aKJUUaTFURD[ZOGUW_Ji!JQ]aOT]YQabZQZNOSG!_EXSZ!hTKLOU]OST`bQ^_M`VONVIR`J+g@W^_(<QULMP^[V`^gQaaO^QVPVTNZADc;V_^!<HVKKQ`jV[[hQ]ZSdY`TRJP_KC]LXb]8ILTPHR[XS`]eRRVOa`dWRTW`JAVHV^[IJNWRKUTSNY^ZSYSO_XdTPOWbS;UQV^^NEJTTGWJIO^`QSZURaUfZNNWcSHUM=YYJFJYXHW!CQ_dRTWNN]e^NSL`[QDOKJ]WLJ_TWP~5%GQbUPiRV>SS/ZRM5i]YJSNTPTZYN^PTQLEYT]XI]MKV@[UV;PZQi^BpUuY]N=WROPJV`{ZJYIUV!]VN>l`Qb^N~RhUWS_SQLT>XW}[bWNLU9YiM.]dXVUUxW`T]l=FPGNLZQ}[d[AKQ:ZdS!ZY[XS=dUmRYvbBW9M6XP~Y[iHLW=Y!ODRTYPX>WQTN^vFEXYLLbX~_ehHLR@[TB>URVToBSQ}L]a^X]oJ<k[y]"
"PcIZRBY$p:QXWUWNQSUX`OHWWoML~S]YWWBMQJZUOA]TTRUPWNSSUQaQSQKKSSjXU_QOTLY[VBFUSbUOkQQUZQBSXNPHSTxXVZNQOKY`N=_TSUXS|QSQXS`SVQSIRMt[bYYKUKYbR3XYYWVOrRTOU^HKWOPFULnYc]KNOJWWS,ZRTUULaSVMYp`GWGNQUMmZlgNNXNYFRBYS]ZTUTSLDWHDNNLNDaVlXW]LPMLTMSJVTPUlPPU~RVgWJMVNOsXtZZcJNQDXGrIVVSWZNSRQRXULULWOP}TSVQ[GJULYWPEUUQUROUOSSXP^TQOGJPPmXRbRLRPYZRFOTSVRTbQNUYSEURNQPQN{WT^OMSPY[OFSRVOTSnQQTUR^UTPRIQJyXY`ZGOQXUOGQNYRTUfPRNXXITQQRMQJwX]dRMRVXUQGUMXSVSSOLMRWXSQIQKQRwV_gPLRQYNWFWPXWVSOOQIWZIROPPOZSvUY_QMPRVPNJUTQTrUPOJMVWVJPSPHeZwSX`HLRJYLnITSRTZNQQROUSMRLVQRsTiUO_FIRLXVQITTOWRPSPTRUO]TPO:KQNtUPbQKVMYYQHTTRLPSYOMRXSLTPMMLPL~US_OKQQXRQIPNUORV]PQRVTTUOQSNQH}TT_WOTZXTOIPHZSTRUONTRRSUNNSGQP{WTfNKLYXQPHQNWRSSRNPQUTNWNMRSRS{UWeQLITWPUIUSSUVXRLRQSQRSNMRKUU{RX^OHPRXQKJSSRT{NNNJRUXNKNQROX[zST_LJRLVOpLSRSSZQPOSPURQINURNdUrQP_IIUNWVRHVSNYRRTPQQVQWUPO+MRQRTP_NLVOXSPIUWOQPTSOSQWTQVONANRI~SR`TLYRWQRHQPXPPSSORURTFSMPRJRH{RP`OLLPXONENG[QUSTONSURXSNMTRRJzYN`NM<VWRPETPVVRVROSQTNDZNMSIRWyTQiQHMRWQRFRVTRRPRMKTVQ[SMLSQTYxQSZNKQTWQ"
"JGSTUSz]QNNYTPK1NPRNUW~PS]OJRNVRqKRRTRWNQOORTSSQOTQNWVuSO^IIULXTTFVSM]RQSRORUQVTPO$MSQrSP[KKYQWSNGVVQMQSSPSQUTTTOP3FQM~PR`OJRMWOTDORTQPUQPQQSTGUNOOMREzSN^JKFDWRLDSIUTSTRPMSRMYUNNUKRQzTOdKNIKXMVCQQYTUSRPSUVOESOJTNSQxSRcNLKTXORDTVTSYXSOUYSRRPOMTOSYwNUZNJRRWQLEQSTQ}TRORTSQLOOPRPVZ{PP]NJQNVRsIRQUQ^QQQRRTPRLPRQLWSoRTXBEPGWMP4cdQaZKVMS`UOKUV[TNOSWnWQC4]@eSV3XaVeT>`S]]ZTNQU[SJNRR^_QF.V9eN[0aXUUX']TcSZOMUTQSKSQSM`O=1T;hRV,U^Vb[KYW[VSTQQRIQNVYQ^]QC1K@hPP1`]UXU^UUZP[bKVQFRPQZSOjP@-N6iWN1V^UWV9XYcQRLPMXLRKWTS]]SF1Q9oSO2SZNRUHHW]UYdDSUKPRYRSZkZN;VG_UW9VXNJX^J^_POOJ`[^RLUSWGQWI6U@cLV5cWYPTacGPWTSKaXKNIQTTbXTE6T@dRU1U[_`TW[LVYY]I[UNOLQPTc_RG4Z@dJN0[YYUTfVPZWUXH^TQOQNZQP^RB1Q<dNQ3YZ]]WZXT[VXdLYQDOMWURT]QF3U>bRR/[VUUXbZTXWU[HXQIOMVZQScRH2QAeIL/ZY_XVeWTYRW_MVTUQNZWQP^VF4X;dSO1RUQUY^OS[US`POU[RIUVTTjUF:U6cHU3ZV_Xa]KWYP]eLZPERNRYTXQXD9ZBcUR/WS^bPY^CQXZVNaYMMMOVTW[SJ7WCcSM1b^cVQcYJX[W`FaXQMPPPRUZTF7Y<ePR1YV`[X`ZMUYW[IZTINKPTRT[TE5T;bRM1`YcYT`XP[XXcIZTQOOTTRN`UG5T>ePL/[Y_ZYaXS^XU[M[SMPNVZROYTC5P;dMO.`^_WW`"
"RSWSUdGWMFONVWRNcRH7Y:cFI-X[YTZaPScYTTJ_QPPOZXRPWVC<T>eKS-YT^YY]KVVQSeLTOISMS[SORXD9Y@cUO1SZb]Q`VAX[X^O]TNKKSSTUU[F:Q>cGM0dY[STaYHRYV[D_VNJMSNTQYWA7X:dSP1VZb^U^XJWYYXK^UNLNTTSSXTD:Q>bIK2_X[SW_WQYXTaF]TLOLUSSQaVD8U;cHO.YYc]Y_WQYXXVI^TMMNVWSRTTG9T@bLO.Z[ZUWZVRYXReGYOIOKVZSQeUE:V9cGP2Z[aXZ`VSZXXVL_NLQLVYRRQVJ;X<`RP/ZV]YZ_QS`WQgK]FKPLV^SSS[F:OBaOP0UZ^_RbUEUZUXHbRNFNTRSRQWB8]=cKQ0YS[VU[WGV[XWH_SKFQSUTRWXD:P=bIM0Z]cZS`XJV[R_F[TOJLVHTRUWD9X;cIO.WR[UXaVLT]XULaPNLNTZSSYUB<O<aIM/^[fZV[UO[TReE]PONMVTTQ[VF7T8bLN1YXXUXdTO[^VRJ^LLNOU]SQZVB9S7cHO.ZYbYYYPSZTUhIWILPMVZSQ`ZG:X@aOP,VS]TWcNN]^SWJ[HNPPWVRQS]F9SE_GQ,YYbSS_UFW]SXG^NLBPVQUSPXF:V=`PM0XT_]RaUFW]X[K`POJJUTSRS[F8S>`GM.[[bRT`VH[]WYJbMMHRTSTOXWE:V:bMM/YRbZVaVIYaRZI_NOLKVRTTOWE9Q=aJN,X]`SUbSJZXU[I_LLMNUXSS[YF;Q:`FP/YUaXU^TKYbQZJcKMOLVWSOKWH9W:aKL.XYbXXhPK[ZU_KPKMOQT[RN[YE;S<aHP1XU^VV_QL_`TZKaIMPKXXSPRZE4RGaNP.YU^TRdOFRYWZLbLO<NRTTXPWF7V;aNQ0X]]^Q`QFY]VXLbNPEPUMSTRYF:X<`KL1XT`RRaTG[_U[G[LNJKVQSVSZD8P=`KN,XYdWSbSGX]WYMbLMMNURSRSXF:R9aLQ*XU^VY`SI[_SZIb"
"KMNLVYRPSXG8RA_GP.ZXdXW`RIY^T^J^KMOPVZSSXWH8U<`MN/SV_O^_TI^bRYJUJMQKTWRVVXF8TE`GQ'WSdVW`NIY^T_K_HKQNYVSWORG:VH[MT5YIaYT^TEX]TUL`KLCLYATWS`D5PM_IN.UVaRSbSFW[TYLaJMDQWUUPQZD;X@_QP/ZU_XR`SFZbTYLcKNELWRSRQ]C;Q>^KP,XZcUVbSFZ[U]K^JNNKVRTLVYF;T=`JP-ZSbTW_QE[fTYJ_ILONXURPOWE:TAaKS-XYeVZ`MG^^R^KZHMOKWXRRW^G8QG`GT(WS_WUbTGU^R]KbINRLUYURTUK:DDcIP8RQcX`_PM]YQ^MXFFNLNUS`U_J5W6dIH*`X^VXZPL[^PRM[TQLbQWTWU_L4U6cHO&]W`Y_MRKa]dUHYRRL8PYSQYUJ1]2cPJ([Z_^XMSMY]ROLZSVObQ]SNVcG/S5fMO+]YZZZ!VS[Wd^J^SYK8TWSU^ZG2Y2eMI,^^^]VWSTY]RUKXSWLbVYSQY]F1W7hNM'ZZX[W5PU[WdZL[VXE<TVTVYWK1^5bMF)`[^[TXLQYYN<E[N>DaVWTRObH3U6^IP!]Z]WSdON^Ub_MbP@>;YYSSNbJ8V4cOO!Z[__V^TEXcb^K[QPJ8PVRUSZJ0Y6cII)_[_WRaUI]]RXF]QOMbR[USUbG0U9cIN)Z]_[Z[ZK][d`M]QPK8PWSUZYG0]3dML(_X]ZYaWNV[SUG[OQLcQYSOYaG.U2eNO&][_YXUUPZWdhL^RRH:TVSQ]VH/Z4cLK+[ZZYYdQMTZRWE]NJDbVXTSX_H1X6eLE!][[YQ]PP]VbfNZRWA9ZVSRVXL8`6aQN#[Z^W]eENcWL]E]MHIbUXRLQbG1X5dLQ!Z[Z]TYXGXZRRH^SJMbSZTPU]K3W6aMO!_^`YU^XG[^cdG^TQL7SWRRWZE4Z7cMH)[^^XU`TJ]]S]M_SNLaQXTRX`H1W6cLM#^W`ZZ]WM]ZebE[VPG:QVTR"
"[ZG1Y7bLL%aZ_[YcTNYURRJ^OLGcTZTOY^E0Q3eLP!_^Y[Z[SPYVdhI^NPE:XWTO[WK3^5`JB#^[^XUdQNZYPVJ^KLJ_WWTOUbH3V8dMO!ZZ_YZXQQ^ZcdKZLJL9UXSRRcG2V8cKP!]Z__T[ZJZ[c[K^UPJ:SWSPS^H8Y5dGL$_[[ZU`UIU[RXB_SKK`SVTRV]G4Z7cIN!Z^`XWYUKY]caJ]SQF:SSSQXZF6W6bIJ']X_XWcSNXZSWF^PHG`SVTPY_D4O6cHM!_[`]Z[VOVUdaJ]PNF;VWUQ[WG3[5aNK!_[]YYaSOWZPZKZNMLaU[SP]^D2V3cIM$[X_X_]TOWXefLYNQM;UYSQZZI7[8aMK%_ZaXXbON^]PWJ]LPNaUVSPT^K8Z<bIO$ZY^^S`SHU^Q]CcTNFbTXRPS`D6Y4dIN!`^^]TZTJVYd_L^SNF:SUSRYZI6Y3bFK&[^^XUdRMXZQW@_NKEaSTTPT^D9S5cHM#^W`XW]UNV[b`Q`OME:VWSRV^G7V8bJI%^ZdYWaSL]YSZ>_NKK`UXTPVbF5S6bHL![[^YZ^VKY_b`M^QOK:VXSRZ[E5Z3bLJ#[XaZW`TK[YQXG]NLO`TYSPU_H5W3aMM$WUaVbZQMYWbgNaPOM=UYQRSbI4V7eJM(_Z`^S`RJS[a`G_QP;>TUSMTXK9[5aJJ,a`^ZUcQKX]PXHbLLCaRWSNT`J:R0bFN!^_^ZUaSMX^aaH_OMF<VRTRU]D7Z1bJJ([WdZUbQLZ_S[I^MKMdTVUPR`F9S5bKL![[aXX[VI_[`_H`NOL7VZSRV_G7V5bGG%[]aXScTIZaTZJ_NLNaTYRNQ`G8X1bIK%YYcXadVJ__b]MWPML=TWSQU]I4Y5dHM*[WbX_fRKWZRXJYPKO_UXROTZO6]3`QN1c__XPdNHVZPZF`MN6cUZRMS_I5S1aHL#^^XYVeRMXWdcK^LP=8TUSJU^H9^3bHK(ZZcZUePJ[_Q]J`KKKdUSSMT`E8X4`I"
"K$[UdZV^SJ[_``F^MOM9VUSPUcG8S7bIL#[XbXVcQHX]SXJ^MJMaUZTOU_F8V7aKJ!Z]aVY_TG`b`_G_NNM:UYSRUaJ4V6bHJ*ZWbXThUHZ]T]LZPKN_UXSJO^J5X9`IN-YVeW^`UI_^b_KcSMNARUSNRfK6I2`OP!^]][VgTJSXc_LaMM9<YXQQT`G6]3bOK(`WaYSfOJTYP[I_JJCbUWTMUcB5]>_IK#VXdUU_UHX^^aJ[JPH8WVRRS_H7V7bIL&^Tc[UeRFX_S[J]ILLaVUTLR_G7T4_KL!ZXeXX^SF]_b_JaJQN;UWSVT_G8S;cFR%]XaY^eTE[^SZIZKLOaVZSRQ[K6Z8aIQ!Z[dT^[SC^`abKXPNN=SWSRReN4Y7cHM-]V`Z^jRIW]R]OXNJMbONRI]^H'^)jDK.Z_fl[[]N``UaAcYJ<H[]Tf`_K$Y+kFL.ndf^ZYSOd^Xa<]WG>G]WSda^H#Z'kKI._deg[XTQa_XdH_XFDF[[Sg^]I#Y*lII.j`ehYZXSbaYa=aWHEIY[Si_]G#Z&kMJ0dffcZ[]Sb`Y`F[VEDF[[Tlb]G!W)lIH/ebdd]ZZUabX^>`WMDH]ZSi_[I!W'lNC1dagcZ]XTe`XcE]URCE]^Sgb_G&Y+lIJ1ebdb^`YV__UeA`RYDHV_Sh]_G(W+jFH.``bl[XWKc`WWE`XO:EYYSf^_H%W)iGJ,nbd`[WULb[WUA]TO>DZVTf`^G#X)kGH-`dcg]WSNc^WXG_RNDEZWTg^^I#W(kHG,h]cgZZVPb_W]B]RMDDYYTga[G$Y(jJG-dcfe[ZXQe[VWG[TLEEYZSi^_F!U'kJG-caad[ZUQbaWfC_TMEAYYTic[I#Y&kJC0dbfe]ZTQf]VQF[RIFDX]Sgb_F'T'kJJ0d`ac^`TTaZVZE^LMFFR[TlWcF(X-kEJ0^_bj]XVGa`WXDaTN7EX[SjXaI&[,jDK.j`e^[[TI`^XX@`SN<GZYSi[`F#W+kFJ0^dce]["
"TLa^VXI`QNCCYWSj[`H$Z,kEJ-dZbe]]VNb`WZ@^RMEHW]Tl^`D$Y*kHL-abea]]YQcYX[G^RMEDX[SlabD#V(kHI.a``a[]VQb_V]A`POFIY]SmZbH%Y&kJH2`^fa^]USc[V_G]MRFDW_Sj_bE(X(lJK3`^b_a`UTb]U`CbJTEIQ^SoTdE*Z*kDI0[_bg[]XDaaWZE_UL7GY[TkSeI*X)kCK0g_da[]WE__TZ@_RL=F[XTmScF(Z*kBI0^bda^]ZGc`VZE`QJCHZYTkVdG(U(kCI0dZcc[^ZI`aT^B]PKFEYYTmXcE(Y'kDI0``ea[_ZMd]UXB]OLFJZ]TnYcF)U'kEI1_^da]]YOc_UeD_MOFF[]SoXaI*[%jJF1a_f_`bYOd]T^D^KNFHY]ToWdE-Z*lHN3`]d_``UPd_UeDcEREGX[TnUeD,U(kDH2Z`cc[_VAaaV^F`PL6GYZTjRfG+X(kDJ1fab`YZYBb`TYC_RM=I[XTmReH+X'jDH2^acc]^ZEbaU^C_QMEF]YUiTfG+X)jCI4cac`[[YGebV[F`PKEKZZUjWdF-[#jGJ0`ad_]^YJhbR^A^NMEFYYUnTdE+W#kFF0``f_ZaXKg_WcE_HOEKZ]TkZcF-[%kJF1``e_`ZWMh`TaDeGNFG]ZTjTeF-Z*lGT0_]d``bUMeaVcF_GOFJ^XTkWfB,U*kEJ.X[e^[^XAd`U_I^OK:HZ_SgUfD-T+kEH-b[da[_YCa`U^E_QMAHZ]SjUeF.[,jCJ/b^cb[[[Df`W[G`OMCJ[_ShWdH-X+iDH/ccb^][ZDfbTaE^NLEG[XThWfE,['jDI0^`b_Z`YFfbV]FbLKDL[YTlUfE.['iFH.a]g`]ZXIi`RcCbHNEF]WSkXeG0^+kFH/_Zf_jcUKh^UaDeHLEJ]YRhXcD.[+kGX0^Ycad`TJe]TdEmEMEG_VRjUj>+M+iEH/VWgYX_Y@`bU[J^KJ9FZ^TkVjC-T-iEH-_Zh[W]ZAbbU[D^"
"NMBK[_SmSgE,V*iEI/a^cc[^ZCcaU[F`NMAIZ`UiVdF-Y+iCG0dda_Z_ZBdaX_FaLLCJ[^SjYgE/b'jBI3^`d]Z_YEgcR^D[HLBI[XSjThF+^+iDH0^Zh_^_WFg]WbE^GMCM^YSkXdF.Z/jIG1^Yd_q_VGiXRaEjDMBJ[VTkYaE,Y0iCc1`Y`cmbUHj[VbF_EMCLaUUoUf<(S-iBH/YZgXW`YC`bV^IaLK9KZ]VnVfC+O,iCG2_Zi^X_ZD`bS]E`PLBH[]UkRfE+U+hEH/a]ecZ_[D``YZFaOLDKZbSkVdE-Z,iCG1bca^[^ZDcaV_F`NLEJY^TnXfF-b(iAG1]_c]WaXFgcU_D_MODK^UUmSfD*['hEH1^Xf^Z`WGh[R_EaIMCK^UUkXcH*Y.hEH0_Zbat`VJh[V`FfGNBK]SSlW`D)[.iDb3_[c``dVGd^SaEcHMCHbZUr^]+!g.~.:&ssutildX~yVZ9kiP=>e]S{cZ0!e.~.;,ytxvii_]~ych1liP=:c_RxcX.!d1~3:(svuwpo``|{[b/miM@@caRugZ,#`,~5:-yxwwom^b{}ce,mfT=>[_QvjX.%c7~98,wvwvlp]d}zac/lfM<Aa_Swi],!b2~89+yvzwgsTfyxce,mbN=:eVSwhV.!d;~8=-yuyunkQf|yab+l^NA@iaRxhY-!b:~/B-vt{skn`hx~iq.r[T>Aj_RxcZ3!f,~-9/usw~gl_I~ydc7fhP><cbNycY7!g(~)90~vtygiYS~zX]3fgQ=AcbOweW5!f.~)9/vws~jg[Xzzbe7hfP=9caNvfT7!e-~*9({ul|mk][wz`V,dfR=AdeNuhU5!d+~,:+yyuxnj[ctxd`/cdS<:ddNseW5!g1~*7#vwuudnVdv~fj,b_P;>cZPrkV:!i/~(81{xxteg[e}}id1mZT==d_NtkZ9!m:~3C.trytmsYewxcc/qNJ>D^eNu`_1!i.~-9+qqu|ek`KzzZa6hfN<DddP{"
"c_7!e-~,:.xsuxgiZQzxfa3ggP<;bcPwdY4!i/~-8,vxt{ii[U~z]b4egP=CbbMwd[7!i0~+9/xusxhj_[}zfg2jhR==ccNweW6#j1~*:-wxswlk[`yz]a2gdT<BdcNtgX8!d-~+8+uvttjlXd{vfk0k]R<;hbOre]9#i4}.81sswqon^dzyal2mUQ=>cdPqf_4!j5~+C.pswlglSd|xhr/sQR@BXdQu^`5!f-~+;!rrvzdmXKyydf3keM;>dgP|^a4!i-~+90vuvwgm_L{y[a3icM<EdeQz__4!g.~+:0sxtxhjaS{yfh2heP<<caPvdY6!j+~*7,usquhnaY{{_d2jcP<CdcOvaY4!e*~'9+xwtuhj][}ufi1l`S<;ecOubW6!i/~+:+twsrip[_yz]i1lZR<@gcOr`Z6!j.~.:+qqvqkk]`~wgq3pVR=<fdOtd]8!o/}->'qpyoipV_yv_n2tSS=BacSt^c4!i/~*8!pqxsfo]Gv{^h1l`N9EeiQx^_5#f/~+9.xuuvfm^Mywdg3kaP9>gdPyb_5$j/~,9/rutvipaQzx^d3l]O:FgeOxZ^3!g&~(:,tsttin`Tzxgl6l[O<AgdQxa[6#j+~+7*sswsfn^V}z^g0nZO=CfcOu]R6!h#~'8!tsvtcpOX~veq2mYQ@=kcMs^Y5!o-~-8*qpvrhp[Y}u^j3sSOAAhcNv^Z6#n,~,@!rpxqmp_]|ues4tTR@=cbSubf4!d1~-8!rpztfpXIwyek5iaP;BcjN{bb6!j/~,6&trwpcs^Lvv^f2mZP:BfjMx^^5$i(~*8#stttgq_P|xel5mXP<BgePxa]4$m(~+8*rovqgraQ}x]j4lWO>EgdOw^Y5#i'~,7+qrusgr[P}wdj4pVO=<fcOx_Y6$o*~+8$rqvqcq[S~w[m3pWO=ChbOu^Z8$o-~)5!qnwrhr[S}udn2tTO>@h^Oy^_6#r4~->!pmvsmrZW}q[k3zQN@BdaO{dc4!g5~/"
"7-oozocs]Itw[c6l[N9AekO}_c3!b'~+7*sovpbt_Mvudm5kXQ<AeiR|`b3#k.~.6*oqwrcu`MzuZi4nUN=DfjPz^_3$l0~,6-qmsqcr_Lztcm2mTM>=egP~_[3$n+~+8,opvpct]M{tZi2lTN=BgcQ{^]6%m1}-7+pmwoeuZM|sao2rSO=>fbQ~_]9!l0~.8+qitrmwYO{p[m3xQL@Af[P~Yh6!m5~*F'qotriwZUzsgl3{SM>Ad_R|_g/!](~+;!pmuqbv]Ksucn8nXP>@ggS}^e1!e,~-8#rlyrau]IzuYg1nTNCCekO~[b2!l1}+6!nnxrdr]Kwvam1lSN@@gkO~_f1%kD|+5!okvn_u`KuuZj0mSM@DdjR~a[3!l/}-6!mlvocs]I~sam3pQO@@fcS~Yb7!l,}3:#pfypgt]J{o[n4pRO@>k`P~ca8!m/}8@!nitq~sXL}idm4uSR=8gWO~_h7!j3~-Q!tmurg|[Tys^n1rTO>Db[PwPSV(tSEARbCNBcJJgJ4@AQI]<.hRDcT%LTO#YUVBUeY^5XDEXF;I[L+G;J_WN>V]OPK%VSX@RbNU8UH@]DM>_SSJ@KbWT!V[SXJ%URLCSaTV4ZNIYDFGY[QDBJ_XNGWZaWL&QONZZ^UU=R2DYFK!XZL@@L^TQTWX[SD!QPRZV`RS@WRDRAC:WXLCFM_[TUXWKOC!SNJ_NbPS4YEIK=:@]Y^8AC]]VjXZbRS!WSD[Q`SR;P^FFH@2MfS<CC]VKqYeDPN&aLM6VdOY7aJ>]I6GY1[[.T_UMJWMMOP(ZPY8[fYY:NQ;]K7F^EJP:SbTK:WUSSL'WLY0WcNW;RN7^J>C_O[L9UaQK9VX[UL)VLWFRcRMAUN)]GHG]ZH@FU^RJ9UXcUI#NNVXW`OPGRMCYCJ;Y[W5FY]UPHWV^SH!GRY[W^NH*RVNSCE7VfL9HTaVTRXUWPI!KWW[K_LQ5UQPI:2B]XX/MT`WXXYX[KM!MROZVbSP;WZK"
"@B=5W[V;FG`YSmWTFMQ2]PQ@Z`RVE`HAZJ*LV-V[GT_TPCVQMQR:]KY+ZaWUCSOE[K2H]GNWDQ`OK=UWSSJ0YJV4TbOTJRPB[K7IZPYQDU^SJ7UVZTH0RKYKS`QLLSR8]LHH^RM@JY^QL1VV^UE(IJWVV`RJQVTAYLM>YUQ6K[_UQIVV^TL!FKZYX_TJ!XSEQE@@]WP5JZ`QWSXUWQO9HQYRO_QN!WTPNE3>VTW'JU`XW[XTUOL!IOXZR`PPAWX;II5B]UX=LRbUVfVVKQS>]OYE]]UR@YBL[L!6VIUZKNYSS:VSNSREaLX=Y]TTKUIC]L6KUIRZKNWSR<STQULG]IW=W]OOMPMHZMELZNSWLP[NS>TSVWJETISQU[QJSSPGZONLWONRMP_SSCTSZVKEHFRVS[SJSRT!XNPJZQNOLT`PSPTS]TNCHHYVT[RLKUU9SOWEUSQIMXbTVZVS^SRBILXWP[QNERS-OOWDYRR>LWbRV`VU^SOAMNU[O]NNFUT!MQ^@RNW;NRdWWfVXFSPP`SYNYYSRB^FIXO.JQISWLGCWT>UMLRQO]MYGTZTSFLILZMQEWKUVOJCQS;UNPTPSZMWJVWOPNPLIYOWLQLMTPLSRUBUQQVQSRLVPSWPKSPOEWNZNXKQSNM[OUGUTUXQSMHSWQWSLVRS!UM]SQLKQMR`TUPUSWWQQHKVVQWRPRQW*SN]TXNPNMSbQUWVRZVQMLMWWQXPPPRV!ON[RPMOIMRdVV^UQXUSLNQUXSXNOOQW!LQ^LWPUGMQeUUbUTCUOS_QUOVUSVG^JTSNPKXMQXOI!WQ>VLIQOY]PURRVUTKPLTULRLQOPYNI+SR@VJKURYWPVSSTQTPNMQVMXQWKOXOLJQSAUMMXRYRLUTSTRNVPOGTP]WMMNVPMYTTGVOOZRXHNVVORTQXRSESP`WWINUOO`QUPUQRYQVINVVNSRTUPTJPN`ZNNPSNNcUTTVOSTQVOOUTQTRUVPXQNMaXUOON"
"NJdTT[UNTTSRPQUUVVQRSQWOKP`TKOQQMLdUT_VLHNR^_UTRSPWVGWRXQOQLQOO[PH!XRGWJHOR[^TTSRPUWLPMXRORPVPP[OL&VQCUMLRR[VSUSRRRUTPOVSPTTNOPZOMIUS>VLKWRXNOUVQRUNWSOTRRYYVJPXONZSSIVPMVSZGPVVSPURYSSOPR`[MKRWPNaUTNUOPTRXLSUUQOSVWOUTOPa_UMOTPMdTTWUNPQRWRSUURRRUWPUVOPZYLOPNOKdSS^VMQMQXQUTURURSVPTVORXWTPQUOKeUT^VJDKQb_ROQPBVUCXN^PORHWNU]RJ!_PAZ<KLU^^WURRLZVKVSZPQPNRPQ[QL:WPFVFMOTZZWTTQQVTOTQZNQRRVOU[PMPXPEWMNPVZPWTUQPULVTNTQQWXONQXPQ]TRKUVMNWXNWRTOLRQ]PUWNOWYUMTXPPbVQTVZPNVXLUTTVMTRXQVUNPZ`NOQSPPeSRWVSOJTVPUSTYNQRXOSVNPTYTNRVRKfTQ[ULPGT]PURUQLSPWOWUMRRUNQN[RMfQQYVF";
const int NB1[NH] = {2,23,-8,-2,8,-7,23,10,-8,19,-7,4,5,-1,8,-17,-3,-30,26,7,18,-15,-1,13,-28,-16,-5,27,-2,14,15,-1};
const int NW2[2 * NH] = {-192,-125,235,221,-173,95,-208,108,164,754,-201,-178,-196,-196,-110,-240,-372,-444,-89,-184,-196,-196,192,-143,-393,216,549,184,-508,-173,-542,-85,204,138,-258,-205,180,-90,169,-109,-151,-738,202,182,208,189,109,270,430,750,80,197,190,202,-187,151,588,-230,-485,-190,583,175,554,101};
const long long NB2 = -628;
//@NET-END
int16_t NW1[768][NH];
void initNet() {
    const char *c = NETW;
    for (int i = 0; i < 768; i++)
        if (i / 64 % 6 || (i % 64 >= 8 && i % 64 < 56))
            for (int j = 0; j < NH && *c; j++, c++) NW1[i][j] = *c - 33 - (*c > 34) - (*c > 63) - (*c > 92) - 46;
}

// ================================================================ board
struct Board {
    U64 bb[6], cb[2], key;
    uint8_t mb[64];
    int stm, ep, cr, half;  // side to move (0 white), en-passant square or -1, castling rights (1 K 2 Q 4 k 8 q)
    int16_t acc[2][NH];     // network first layer (without bias) from white's and black's point of view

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
        const int16_t *w0 = NW1[c * 384 + p * 64 + s], *w1 = NW1[(c ^ 1) * 384 + p * 64 + (s ^ 56)];
        for (int j = 0; j < NH; j++) acc[0][j] += d * w0[j], acc[1][j] += d * w1[j];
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
bool optMopUp = true, optScale = false;

// Score from the side to move's point of view, in centipawns.
int evaluate(const Board &b) {
    long long sum = NB2;
    for (int k = 0; k < 2; k++)
        for (int j = 0; j < NH; j++) {
            long long v = clampv(b.acc[b.stm ^ k][j] + NB1[j], 0, 64);
            sum += NW2[k * NH + j] * v * v;
        }
    int w = int(sum * 400 / (512LL * 64 * 64)) * (b.stm ? -1 : 1);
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
        if (cmd == "uci") cout << "id name QuailChess\nid author quail\noption name Hash type spin default 64 min 1 max 512\n"
                                     "option name Contempt type spin default 0 min -200 max 200\n"
                                     "option name MopUp type check default true\n"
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
