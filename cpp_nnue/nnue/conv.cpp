// Text training data ("fen | white cp | white result") -> 36-byte records:
// 32 bytes board (4 bits per square, a1 first, low nibble = even square; 0 empty, 1-6 white PNBRQK, 7-12 black),
// 1 byte side to move, int16 white score (cp), 1 byte white result x2 (0 loss, 1 draw, 2 win).
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
int main(int argc, char **argv) {
    if (argc < 2) return 1;
    FILE *out = fopen(argv[1], "wb");
    char line[512];
    long long n = 0, bad = 0;
    while (fgets(line, sizeof line, stdin)) {
        uint8_t rec[36] = {0};
        char *p = line;
        int sq = 56;
        bool ok = true;
        for (; *p && *p != ' '; p++) {
            if (*p == '/') sq -= 16;
            else if (*p >= '1' && *p <= '8') sq += *p - '0';
            else {
                const char *pc = strchr("PNBRQKpnbrqk", *p);
                if (!pc || sq < 0 || sq > 63) { ok = false; break; }
                int code = int(pc - "PNBRQKpnbrqk") + 1;
                rec[sq / 2] |= code << (4 * (sq & 1));
                sq++;
            }
        }
        if (!ok || !*p) { bad++; continue; }
        rec[32] = p[1] == 'b';
        const char *bar = strchr(p, '|');
        if (!bar) { bad++; continue; }
        int score;
        double res;
        if (sscanf(bar + 1, "%d | %lf", &score, &res) != 2) { bad++; continue; }
        int16_t s16 = (int16_t)score;
        memcpy(rec + 33, &s16, 2);
        rec[35] = (uint8_t)(res * 2 + 0.5);
        fwrite(rec, 1, 36, out);
        n++;
    }
    fclose(out);
    fprintf(stderr, "records %lld bad %lld\n", n, bad);
}
