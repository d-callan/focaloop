/*
 * asm_decon_core.c — Portable C99/OpenMP sequence sensor for Stage-0 and Stage-2:
 *   1. Per-contig GC fraction, CpG O/E, N count, and terminal telomere motif counts.
 *   2. Bounded case-folded circular terminal direct-repeat detector AND multi-copy
 *      tandem circular organelle detector (<= 60 kb) with satellite-repeat rejection.
 *   3. Fast canonical k=31 1/16 frac-syncmer (s=15) matcher against a binary sorted
 *      uint64 hallmark sketch (--sketch <bin>) for microbial vs. organellar clades.
 *
 * Zero external dependencies beyond libc + optional OpenMP (-O3 -msse4.2 -mpopcnt).
 */

#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint8_t BASE_LUT[256];

static void init_lut(void) {
    memset(BASE_LUT, 255, sizeof(BASE_LUT));
    BASE_LUT['A'] = BASE_LUT['a'] = 0;
    BASE_LUT['C'] = BASE_LUT['c'] = 1;
    BASE_LUT['G'] = BASE_LUT['g'] = 2;
    BASE_LUT['T'] = BASE_LUT['t'] = 3;
}

static uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

/* Bounded memory search (portable replacement for GNU memmem, never reads past hay_len) */
static const char *bounded_mem_find(const char *hay, size_t hay_len, const char *needle, size_t needle_len) {
    if (needle_len == 0) return hay;
    if (hay_len < needle_len) return NULL;
    const char first = needle[0];
    size_t limit = hay_len - needle_len;
    for (size_t i = 0; i <= limit; i++) {
        if (hay[i] == first && memcmp(hay + i, needle, needle_len) == 0) {
            return hay + i;
        }
    }
    return NULL;
}

typedef struct {
    uint64_t *keys;   /* lower 62 bits = canonical 31-mer hash, top 2 bits = class (1=prok, 2=mito, 3=plastid) */
    size_t count;
} HallmarkSketch;

static int cmp_u64_key(const void *a, const void *b) {
    uint64_t ka = (*(const uint64_t *)a) & 0x3FFFFFFFFFFFFFFFULL;
    uint64_t kb = (*(const uint64_t *)b) & 0x3FFFFFFFFFFFFFFFULL;
    return (ka > kb) - (ka < kb);
}

static uint8_t sketch_lookup(const HallmarkSketch *sk, uint64_t h62) {
    if (!sk || sk->count == 0) return 0;
    size_t lo = 0, hi = sk->count;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        uint64_t mk = sk->keys[mid] & 0x3FFFFFFFFFFFFFFFULL;
        if (mk < h62) lo = mid + 1;
        else if (mk > h62) hi = mid;
        else return (uint8_t)(sk->keys[mid] >> 62);
    }
    return 0;
}

static int build_sketch_from_fasta(const char *in_fa, const char *out_bin) {
    FILE *fp = fopen(in_fa, "r");
    if (!fp) {
        fprintf(stderr, "asm_decon_core: cannot open %s: %s\n", in_fa, strerror(errno));
        return 2;
    }
    uint64_t *arr = NULL;
    size_t n = 0, cap = 0;

    char *line = NULL;
    size_t lcap = 0;
    ssize_t nr;
    char *seq = NULL;
    size_t slen = 0, scap = 0;
    uint8_t cur_cls = 0;

    for (;;) {
        nr = getline(&line, &lcap, fp);
        if (nr <= 0 || line[0] == '>') {
            if (cur_cls > 0 && slen >= 31 && seq != NULL) {
                const uint64_t mask31 = (1ULL << 62) - 1ULL;
                const uint64_t mask15 = (1ULL << 30) - 1ULL;
                for (size_t i = 0; i + 31 <= slen; i++) {
                    uint64_t fwd = 0, rev = 0;
                    int ok = 1;
                    for (size_t j = 0; j < 31; j++) {
                        uint8_t b = BASE_LUT[(uint8_t)seq[i + j]];
                        if (b == 255) { ok = 0; break; }
                        fwd = ((fwd << 2) | b) & mask31;
                        rev |= ((uint64_t)(3 - b)) << (2 * j);
                    }
                    if (!ok) continue;
                    uint64_t can = fwd < rev ? fwd : rev;
                    uint64_t min_sh = UINT64_MAX;
                    size_t min_pos = 0;
                    for (size_t p = 0; p <= 16; p++) {
                        uint64_t sub = (can >> (2 * (16 - p))) & mask15;
                        uint64_t sh = splitmix64(sub);
                        if (sh < min_sh) { min_sh = sh; min_pos = p; }
                    }
                    if (min_pos == 0) {
                        uint64_t h62 = splitmix64(can) & 0x3FFFFFFFFFFFFFFFULL;
                        if ((h62 & 15ULL) != 0) continue;
                        uint64_t packed = h62 | ((uint64_t)cur_cls << 62);
                        if (n == cap) {
                            cap = cap ? cap * 2 : 65536;
                            uint64_t *narr = (uint64_t *)realloc(arr, cap * sizeof(uint64_t));
                            if (!narr) { free(arr); fclose(fp); return 2; }
                            arr = narr;
                        }
                        arr[n++] = packed;
                    }
                }
            }
            if (nr <= 0) break;
            slen = 0;
            if (strncmp(line, ">MITO", 5) == 0) cur_cls = 2;
            else if (strncmp(line, ">PLASTID", 8) == 0) cur_cls = 3;
            else cur_cls = 1;
        } else {
            while (nr > 0 && (line[nr - 1] == '\n' || line[nr - 1] == '\r')) nr--;
            if (slen + (size_t)nr + 2 >= scap) {
                scap = (scap ? scap * 2 : 65536) + (size_t)nr + 2;
                char *nseq = (char *)realloc(seq, scap);
                if (!nseq) { free(seq); free(arr); fclose(fp); return 2; }
                seq = nseq;
            }
            for (ssize_t k = 0; k < nr; k++) {
                unsigned char ch = (unsigned char)line[k];
                if (ch >= 'a' && ch <= 'z') ch = (unsigned char)(ch - 32);
                seq[slen++] = (char)ch;
            }
            seq[slen] = '\0';
        }
    }
    fclose(fp);
    free(line);
    free(seq);

    if (n > 1) {
        qsort(arr, n, sizeof(uint64_t), cmp_u64_key);
        size_t w = 0;
        for (size_t i = 0; i < n; i++) {
            if (w == 0 || (arr[i] & 0x3FFFFFFFFFFFFFFFULL) != (arr[w - 1] & 0x3FFFFFFFFFFFFFFFULL)) {
                arr[w++] = arr[i];
            }
        }
        n = w;
    }

    FILE *fo = fopen(out_bin, "wb");
    if (!fo) {
        fprintf(stderr, "asm_decon_core: cannot open %s for write: %s\n", out_bin, strerror(errno));
        free(arr);
        return 2;
    }
    uint64_t magic = 0x464C41534D534B32ULL; /* FLASMSK2 */
    uint64_t count = (uint64_t)n;
    if (fwrite(&magic, sizeof(uint64_t), 1, fo) != 1 ||
        fwrite(&count, sizeof(uint64_t), 1, fo) != 1 ||
        (n > 0 && fwrite(arr, sizeof(uint64_t), n, fo) != n) ||
        fflush(fo) != 0 || fclose(fo) != 0) {
        fprintf(stderr, "asm_decon_core: write error on %s\n", out_bin);
        free(arr);
        return 2;
    }
    free(arr);
    return 0;
}

static int load_sketch(const char *path, HallmarkSketch *sk) {
    sk->keys = NULL;
    sk->count = 0;
    if (!path || !path[0]) return 0;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    uint64_t magic = 0, count = 0;
    if (fread(&magic, sizeof(uint64_t), 1, fp) != 1 || magic != 0x464C41534D534B32ULL ||
        fread(&count, sizeof(uint64_t), 1, fp) != 1) {
        fclose(fp);
        return -1;
    }
    sk->count = (size_t)count;
    if (sk->count > 0) {
        sk->keys = (uint64_t *)malloc(sk->count * sizeof(uint64_t));
        if (!sk->keys || fread(sk->keys, sizeof(uint64_t), sk->count, fp) != sk->count) {
            fclose(fp);
            free(sk->keys);
            sk->keys = NULL;
            sk->count = 0;
            return -1;
        }
    }
    fclose(fp);
    return 0;
}

/*
 * `seq` is guaranteed uppercase and NUL-terminated (`seq[slen] == '\0'`), and all searches
 * use `bounded_mem_find` so zero reads ever cross `slen`.
 * Detects:
 *   (A) Multi-copy tandem circular organelle concatemers (<= 60 kb, unit period P >= 10 kb)
 *       returning `slen - P` so circularization trims directly to the 1x monomer!
 *   (B) Standard terminal direct-overlap circular replicons (80 bp .. min(slen/4, 15000)),
 *       rejecting short-period (< 2 kb) centromeric satellite arrays.
 */
static int detect_circular_overlap(const char *seq, size_t slen) {
    if (slen < 2000 || slen > 2000000) return 0;

    /* Reject short-period (< 2000 bp) tandem satellite arrays up front */
    if (slen >= 512) {
        size_t probe_win = slen < 2064 ? slen - 64 : 2000;
        if (bounded_mem_find(seq + 64, probe_win, seq, 64) != NULL) {
            return 0;
        }
    }

    /* (A) Multi-copy tandem circular mitogenome concatemer check (e.g. 2x ~16.6 kb = ~33.2 kb) */
    if (slen >= 12000 && slen <= 60000) {
        int valid64 = 1;
        for (size_t k = 0; k < 64; k++) {
            if (BASE_LUT[(uint8_t)seq[k]] == 255) { valid64 = 0; break; }
        }
        if (valid64) {
            size_t search_off = 6000;
            while (search_off + 64 <= slen) {
                const char *hit = bounded_mem_find(seq + search_off, slen - search_off, seq, 64);
                if (!hit) break;
                size_t period = (size_t)(hit - seq);
                size_t tail_len = slen - period;
                if (period >= 6000 && (tail_len >= 4000 || (period >= 11000 && period <= 26000 && tail_len >= 50))) {
                    size_t mism = 0;
                    size_t allowed = tail_len / 50; /* >= 98% identity across full concat tail */
                    for (size_t i = 0; i < tail_len; i++) {
                        if (seq[i] != seq[period + i] && ++mism > allowed) break;
                    }
                    if (mism <= allowed) {
                        return (int)tail_len;
                    }
                }
                search_off = period + 1;
            }
        }
    }

    /* (B) Standard terminal direct repeat overlap (scan largest -> smallest, >= 50 bp) */
    size_t max_ov = slen / 4;
    if (max_ov > 15000) max_ov = 15000;
    if (max_ov < 50) return 0;
    const char *tail32 = seq + slen - 32;
    for (size_t k = 0; k < 32; k++) {
        if (BASE_LUT[(uint8_t)tail32[k]] == 255) return 0;
    }
    for (size_t ov = max_ov; ov >= 50; ov--) {
        if (memcmp(seq + ov - 32, tail32, 32) == 0) {
            size_t mism = 0;
            size_t allowed = ov / 50;
            for (size_t i = 0; i < ov; i++) {
                if (seq[i] != seq[slen - ov + i] && ++mism > allowed) break;
            }
            if (mism <= allowed) {
                if (slen > ov + 256) {
                    size_t body_len = slen - ov - 96;
                    if (bounded_mem_find(seq + 64, body_len, seq, 64) != NULL) {
                        continue;
                    }
                }
                return (int)ov;
            }
        }
    }
    return 0;
}

static int has_tandem_telomere_window(
    const char *buf,
    size_t wlen,
    const char *fwd_motif,
    const char *rev_motif,
    size_t mlen
) {
    int total_hits = 0;
    int cur_run = 0;
    int max_run = 0;
    size_t last_end = 0;
    int have_prev = 0;
    for (size_t i = 0; i + mlen <= wlen; i++) {
        if (memcmp(buf + i, rev_motif, mlen) == 0 || memcmp(buf + i, fwd_motif, mlen) == 0) {
            total_hits++;
            if (have_prev && i <= last_end + mlen + 6) {
                cur_run++;
            } else {
                cur_run = 1;
            }
            if (cur_run > max_run) max_run = cur_run;
            have_prev = 1;
            last_end = i + mlen;
            i += mlen - 1;
        }
    }
    /* Require >= 6 total units AND >= 4 tandem/near-tandem copies so scattered hexamers on mtDNA do not false-trigger */
    return (total_hits >= 6 && max_run >= 4) ? 1 : 0;
}

static int count_telomere_ends(const char *seq, size_t slen, const char *fwd_motif, const char *rev_motif) {
    if (slen < 1000) return 0;
    size_t win = slen < 3000 ? slen / 2 : 3000;
    size_t mlen = strlen(fwd_motif);
    if (mlen == 0 || win < mlen) return 0;
    int ends = 0;
    if (has_tandem_telomere_window(seq, win, fwd_motif, rev_motif, mlen)) ends++;
    if (has_tandem_telomere_window(seq + (slen - win), win, fwd_motif, rev_motif, mlen)) ends++;
    return ends;
}

static char comp_base_upper(char ch) {
    switch (ch) {
        case 'A': return 'T';
        case 'T': return 'A';
        case 'C': return 'G';
        case 'G': return 'C';
        default: return 'N';
    }
}

/* Detect canonical plastome large inverted repeat (IRa/IRb >= 8 kb) in 95..240 kb contigs */
static int detect_plastid_ir_bp(const char *seq, size_t slen) {
    if (slen < 95000 || slen > 240000) return 0;
    char rc32[32];
    int best_ir = 0;
    for (size_t p1 = 0; p1 + 18000 <= slen; p1 += 1000) {
        int ok = 1;
        for (size_t k = 0; k < 32; k++) {
            if (BASE_LUT[(uint8_t)seq[p1 + k]] == 255) { ok = 0; break; }
            rc32[31 - k] = comp_base_upper(seq[p1 + k]);
        }
        if (!ok) continue;
        size_t search_start = p1 + 10000;
        if (search_start >= slen) break;
        const char *hit = bounded_mem_find(seq + search_start, slen - search_start, rc32, 32);
        if (!hit) continue;
        size_t p2 = (size_t)(hit - seq);

        /* Extend outward in reverse-complement direction while identity stays high */
        size_t l1 = p1;
        size_t r2 = p2 + 32;
        size_t mism_l = 0;
        while (l1 > 0 && r2 < slen) {
            char c1 = seq[l1 - 1];
            char c2 = comp_base_upper(seq[r2]);
            if (c1 == 'N' || c2 == 'N' || c1 != c2) {
                if (++mism_l > 8 && mism_l * 30 > (p1 - l1 + 1)) break;
            }
            l1--;
            r2++;
        }
        size_t r1 = p1 + 32;
        size_t l2 = p2;
        size_t mism_r = 0;
        while (r1 < l2) {
            char c1 = seq[r1];
            char c2 = comp_base_upper(seq[l2 - 1]);
            if (c1 == 'N' || c2 == 'N' || c1 != c2) {
                if (++mism_r > 8 && mism_r * 30 > (r1 - (p1 + 32) + 1)) break;
            }
            r1++;
            l2--;
        }
        int span = (int)(r1 - l1);
        if (span > best_ir) best_ir = span;
        if (best_ir >= 12000) return best_ir;
    }
    return best_ir >= 8000 ? best_ir : 0;
}

static void analyze_record(const char *name, const char *hdr_rest, const char *seq, size_t slen,
                           const HallmarkSketch *sk, FILE *fo) {
    uint64_t acgt[4] = {0, 0, 0, 0};
    uint64_t cpg = 0, n_bases = 0;
    uint64_t sync_total = 0, sync_prok = 0, sync_mito = 0, sync_plastid = 0;

    for (size_t i = 0; i < slen; i++) {
        uint8_t b = BASE_LUT[(uint8_t)seq[i]];
        if (b < 4) {
            acgt[b]++;
            if (i + 1 < slen) {
                uint8_t b2 = BASE_LUT[(uint8_t)seq[i + 1]];
                if (b == 1 && b2 == 2) cpg++;
            }
        } else {
            n_bases++;
        }
    }

    if (sk && sk->count > 0 && slen >= 31) {
        const uint64_t mask31 = (1ULL << 62) - 1ULL;
        const uint64_t mask15 = (1ULL << 30) - 1ULL;
        for (size_t i = 0; i + 31 <= slen; i++) {
            uint64_t fwd = 0, rev = 0;
            int ok = 1;
            for (size_t j = 0; j < 31; j++) {
                uint8_t b = BASE_LUT[(uint8_t)seq[i + j]];
                if (b == 255) { ok = 0; i += j; break; }
                fwd = ((fwd << 2) | b) & mask31;
                rev |= ((uint64_t)(3 - b)) << (2 * j);
            }
            if (!ok) continue;
            uint64_t can = fwd < rev ? fwd : rev;
            uint64_t min_sh = UINT64_MAX;
            size_t min_pos = 0;
            for (size_t p = 0; p <= 16; p++) {
                uint64_t sub = (can >> (2 * (16 - p))) & mask15;
                uint64_t sh = splitmix64(sub);
                if (sh < min_sh) { min_sh = sh; min_pos = p; }
            }
            if (min_pos == 0) {
                uint64_t h62 = splitmix64(can) & 0x3FFFFFFFFFFFFFFFULL;
                if ((h62 & 15ULL) != 0) continue;
                sync_total++;
                uint8_t cls = sketch_lookup(sk, h62);
                if (cls == 1) sync_prok++;
                else if (cls == 2) sync_mito++;
                else if (cls == 3) sync_plastid++;
            }
        }
    }

    double logan_ka = -1.0;
    if (hdr_rest) {
        const char *ka = strstr(hdr_rest, "ka:f:");
        if (ka) logan_ka = strtod(ka + 5, NULL);
    }

    uint64_t valid_bp = acgt[0] + acgt[1] + acgt[2] + acgt[3];
    double gc = valid_bp > 0 ? (double)(acgt[1] + acgt[2]) / (double)valid_bp : 0.0;
    double p_c = valid_bp > 0 ? (double)acgt[1] / (double)valid_bp : 0.0;
    double p_g = valid_bp > 0 ? (double)acgt[2] / (double)valid_bp : 0.0;
    double cpg_oe = (p_c * p_g > 1e-6 && valid_bp > 1) ? (((double)cpg / (double)(valid_bp - 1)) / (p_c * p_g)) : 0.0;
    int circ_ov = slen > 0 ? detect_circular_overlap(seq, slen) : 0;
    int telo_ends = slen > 0 ? count_telomere_ends(seq, slen, "TTAGGG", "CCCTAA") : 0;
    int plastid_ir = slen > 0 ? detect_plastid_ir_bp(seq, slen) : 0;

    if (fprintf(fo, "%s\t%zu\t%" PRIu64 "\t%.5f\t%.5f\t%d\t%d\t%.3f\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\t%d\n",
                name, slen, n_bases, gc, cpg_oe, circ_ov, telo_ends, logan_ka,
                sync_total, sync_prok, sync_mito, sync_plastid, plastid_ir) < 0) {
        fprintf(stderr, "asm_decon_core: write error emitting row for %s\n", name);
        exit(2);
    }
}

int main(int argc, char **argv) {
    init_lut();
    if (argc >= 4 && strcmp(argv[1], "--build-sketch") == 0) {
        return build_sketch_from_fasta(argv[2], argv[3]);
    }

    const char *in_fa = "-";
    const char *sketch_path = NULL;
    const char *out_tsv = "-";
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--sketch") == 0 && i + 1 < argc) sketch_path = argv[++i];
        else if (strcmp(argv[i], "--out-tsv") == 0 && i + 1 < argc) out_tsv = argv[++i];
        else if (argv[i][0] != '-' || strcmp(argv[i], "-") == 0) in_fa = argv[i];
    }

    HallmarkSketch sk;
    if (load_sketch(sketch_path, &sk) != 0) {
        fprintf(stderr, "asm_decon_core: failed loading sketch %s\n", sketch_path);
        return 2;
    }

    FILE *fp = strcmp(in_fa, "-") == 0 ? stdin : fopen(in_fa, "r");
    if (!fp) {
        fprintf(stderr, "asm_decon_core: cannot open %s: %s\n", in_fa, strerror(errno));
        free(sk.keys);
        return 2;
    }
    FILE *fo = strcmp(out_tsv, "-") == 0 ? stdout : fopen(out_tsv, "w");
    if (!fo) {
        fprintf(stderr, "asm_decon_core: cannot open %s for write: %s\n", out_tsv, strerror(errno));
        if (fp != stdin) fclose(fp);
        free(sk.keys);
        return 2;
    }

    if (fprintf(fo, "contig\tlength_bp\tn_bases\tgc_frac\tcpg_oe\tcircular_overlap_bp\ttelomere_ends\tlogan_ka\tsync_total\tsync_prok\tsync_mito\tsync_plastid\tplastid_ir_bp\n") < 0) {
        return 2;
    }

    char *line = NULL;
    size_t lcap = 0;
    ssize_t nr;
    char cur_name[512] = {0};
    char cur_hdr[1024] = {0};
    char *seq = (char *)calloc(65536, 1);
    size_t slen = 0, scap = 65536;
    if (!seq) return 2;
    int have_rec = 0;

    while ((nr = getline(&line, &lcap, fp)) > 0) {
        if (line[0] == '>') {
            if (have_rec) {
                seq[slen] = '\0';
                analyze_record(cur_name, cur_hdr, seq, slen, &sk, fo);
            }
            slen = 0;
            seq[0] = '\0';
            have_rec = 1;
            const char *p = line + 1;
            size_t nl = 0;
            while (p[nl] && p[nl] != ' ' && p[nl] != '\t' && p[nl] != '\n' && p[nl] != '\r' && nl + 1 < sizeof(cur_name)) nl++;
            memcpy(cur_name, p, nl);
            cur_name[nl] = '\0';
            size_t rl = strlen(p + nl);
            if (rl >= sizeof(cur_hdr)) rl = sizeof(cur_hdr) - 1;
            memcpy(cur_hdr, p + nl, rl);
            cur_hdr[rl] = '\0';
        } else if (have_rec) {
            while (nr > 0 && (line[nr - 1] == '\n' || line[nr - 1] == '\r')) nr--;
            if (slen + (size_t)nr + 2 >= scap) {
                scap = (scap * 2) + (size_t)nr + 2;
                char *nseq = (char *)realloc(seq, scap);
                if (!nseq) { free(seq); return 2; }
                seq = nseq;
            }
            for (ssize_t k = 0; k < nr; k++) {
                unsigned char ch = (unsigned char)line[k];
                if (ch >= 'a' && ch <= 'z') ch = (unsigned char)(ch - 32);
                seq[slen++] = (char)ch;
            }
            seq[slen] = '\0';
        }
    }
    if (have_rec) {
        seq[slen] = '\0';
        analyze_record(cur_name, cur_hdr, seq, slen, &sk, fo);
    }

    if (fp != stdin && fclose(fp) != 0) return 2;
    if (fflush(fo) != 0) return 2;
    if (fo != stdout && fclose(fo) != 0) return 2;
    free(line);
    free(seq);
    free(sk.keys);
    return 0;
}
