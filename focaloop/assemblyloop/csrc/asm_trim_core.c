/*
 * asm_trim_core.c — Streaming long-read (PacBio HiFi / ONT R10.4) intake filter:
 *   1. Native support for BOTH 4-line FASTQ (@) and multi-line wrapped FASTA (>),
 *      failing non-zero on truncated/corrupt FASTQ records or file I/O errors.
 *   2. Internal SMRTbell adapter / palindrome chimera detector and discarder
 *      accelerated via an L1-resident 18-bit 9-mer seed bitmask + <=10% Hamming check.
 *   3. Deterministic SplitMix64 read-name uniform-hash depth capper (--keep-frac F
 *      and/or --max-out-bp N), draining remaining stdin cleanly so upstream
 *      decompressors never die with SIGPIPE on valid archives.
 *   4. Optional single-pass FracMinHash canonical k=21 multiplicity sketch (--sketch-k21)
 *      with a 64 MiB 2-hash singleton Bloom filter for unbiased multi-gigabase genome-size
 *      estimation in constant memory.
 *
 * Portable C99 (-O3 -msse4.2 -mpopcnt), zero external headers beyond libc.
 */

#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *DEFAULT_ADAPTERS[] = {
    "ATCTCTCTCAACAACAACAACGGAGGAGGAGGAAAAGAGAGAGAT",
    "ATCTCTCTCTTTTCCTCCTCCTCCGTTGTTGTTGTTGAGAGAGAT",
    NULL
};

#define N_ADAP 2
#define N_SEEDS_PER_ADAP 5
static const size_t ADAP_OFFSETS[N_SEEDS_PER_ADAP] = {0, 9, 18, 27, 36};

#define SKETCH_K 21
#define SKETCH_KMASK ((1ULL << 42) - 1ULL)
#define SKETCH_MAX_HIST_M 4096U
#define BLOOM_U64_WORDS (1ULL << 23) /* 64 MiB = 536,870,912 bits */
#define BLOOM_BIT_MASK ((BLOOM_U64_WORDS * 64ULL) - 1ULL)

typedef struct {
    uint64_t key;   /* canonical 21-mer + 1 (0 = empty) */
    uint32_t count; /* multiplicity >= 2 */
    uint32_t pad;
} SketchSlot;

typedef struct {
    uint64_t *bloom;
    SketchSlot *slots;
    size_t cap;
    size_t used;
    uint64_t scale; /* power of two, default 512 */
} KmerSketch;

static uint8_t NT4_TABLE[256];

static void init_nt4_table(void) {
    for (int i = 0; i < 256; i++) NT4_TABLE[i] = 4;
    NT4_TABLE[(unsigned char)'A'] = 0; NT4_TABLE[(unsigned char)'a'] = 0;
    NT4_TABLE[(unsigned char)'C'] = 1; NT4_TABLE[(unsigned char)'c'] = 1;
    NT4_TABLE[(unsigned char)'G'] = 2; NT4_TABLE[(unsigned char)'g'] = 2;
    NT4_TABLE[(unsigned char)'T'] = 3; NT4_TABLE[(unsigned char)'t'] = 3;
}

static uint64_t fnv1a64(const char *s, size_t len) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static int sketch_init(KmerSketch *sk, uint64_t scale) {
    sk->scale = scale;
    sk->cap = 1ULL << 18;
    sk->used = 0;
    sk->bloom = (uint64_t *)calloc((size_t)BLOOM_U64_WORDS, sizeof(uint64_t));
    sk->slots = (SketchSlot *)calloc(sk->cap, sizeof(SketchSlot));
    if (!sk->bloom || !sk->slots) return -1;
    return 0;
}

static void sketch_free(KmerSketch *sk) {
    free(sk->bloom);
    free(sk->slots);
    sk->bloom = NULL;
    sk->slots = NULL;
}

static int sketch_grow(KmerSketch *sk) {
    size_t new_cap = sk->cap * 2;
    SketchSlot *ns = (SketchSlot *)calloc(new_cap, sizeof(SketchSlot));
    if (!ns) return -1;
    size_t mask = new_cap - 1;
    for (size_t i = 0; i < sk->cap; i++) {
        if (sk->slots[i].key != 0) {
            size_t idx = (size_t)splitmix64(sk->slots[i].key) & mask;
            while (ns[idx].key != 0) idx = (idx + 1) & mask;
            ns[idx] = sk->slots[i];
        }
    }
    free(sk->slots);
    sk->slots = ns;
    sk->cap = new_cap;
    return 0;
}

static int sketch_add(KmerSketch *sk, uint64_t canon, uint64_t kh) {
    uint64_t b1 = (kh >> 12) & BLOOM_BIT_MASK;
    uint64_t b2 = ((kh >> 35) ^ (kh >> 19)) & BLOOM_BIT_MASK;
    uint64_t m1 = 1ULL << (b1 & 63ULL);
    uint64_t m2 = 1ULL << (b2 & 63ULL);
    int seen = ((sk->bloom[b1 >> 6] & m1) != 0ULL) && ((sk->bloom[b2 >> 6] & m2) != 0ULL);
    if (!seen) {
        sk->bloom[b1 >> 6] |= m1;
        sk->bloom[b2 >> 6] |= m2;
        return 0;
    }
    if (sk->used * 10 >= sk->cap * 7) {
        if (sketch_grow(sk) != 0) return -1;
    }
    uint64_t key = canon + 1ULL;
    size_t mask = sk->cap - 1;
    size_t idx = (size_t)splitmix64(key) & mask;
    for (;;) {
        if (sk->slots[idx].key == 0ULL) {
            sk->slots[idx].key = key;
            sk->slots[idx].count = 2U;
            sk->used++;
            return 0;
        }
        if (sk->slots[idx].key == key) {
            if (sk->slots[idx].count < UINT32_MAX) sk->slots[idx].count++;
            return 0;
        }
        idx = (idx + 1) & mask;
    }
}

static int verify_adapter_at(const char *seq, size_t slen, const char *adap, size_t alen,
                             size_t seed_pos, size_t off, int max_err) {
    int64_t a_start_in_seq = (int64_t)seed_pos - (int64_t)off;
    int64_t ov_beg = a_start_in_seq < 0 ? 0 : a_start_in_seq;
    int64_t ov_end = a_start_in_seq + (int64_t)alen;
    if (ov_end > (int64_t)slen) ov_end = (int64_t)slen;
    int64_t ov_len = ov_end - ov_beg;
    if (ov_len < 35) return 0;
    int allowed = (int)(ov_len / 10);
    if (allowed > max_err) allowed = max_err;
    int mism = 0;
    for (int64_t i = ov_beg; i < ov_end; i++) {
        unsigned char c1 = (unsigned char)seq[i];
        if (c1 >= 'a' && c1 <= 'z') c1 = (unsigned char)(c1 - 32);
        char c2 = adap[i - a_start_in_seq];
        if ((char)c1 != c2 && ++mism > allowed) return 0;
    }
    return 1;
}

static int has_smrtbell_fast(const char *seq, size_t slen,
                             const uint64_t adap_mask[4096],
                             const uint32_t seed_codes[N_ADAP][N_SEEDS_PER_ADAP],
                             const size_t adap_lens[N_ADAP]) {
    if (slen < 35) return 0;
    uint32_t k9 = 0;
    int span9 = 0;
    for (size_t i = 0; i < slen; i++) {
        uint8_t b = NT4_TABLE[(unsigned char)seq[i]];
        if (b < 4) {
            k9 = ((k9 << 2) | (uint32_t)b) & 0x3ffffU;
            if (++span9 >= 9 && (adap_mask[k9 >> 6] & (1ULL << (k9 & 63U))) != 0ULL) {
                size_t seed_pos = i - 8;
                for (int a = 0; a < N_ADAP; a++) {
                    for (int s = 0; s < N_SEEDS_PER_ADAP; s++) {
                        if (seed_codes[a][s] == k9) {
                            if (verify_adapter_at(seq, slen, DEFAULT_ADAPTERS[a], adap_lens[a], seed_pos, ADAP_OFFSETS[s], 4)) {
                                return 1;
                            }
                        }
                    }
                }
            }
        } else {
            k9 = 0;
            span9 = 0;
        }
    }
    return 0;
}

static void checked_write(const void *ptr, size_t n, FILE *fp, const char *label) {
    if (n > 0 && fwrite(ptr, 1, n, fp) != n) {
        fprintf(stderr, "asm_trim_core: write error on %s: %s\n", label, strerror(errno));
        exit(2);
    }
}

static void emit_record(FILE *dst, const char *label, int is_fasta,
                        const char *hdr, size_t hlen,
                        const char *seq, size_t slen,
                        const char *plus, size_t plen,
                        const char *qual, size_t qlen) {
    checked_write(hdr, hlen, dst, label);
    if (hlen == 0 || hdr[hlen - 1] != '\n') checked_write("\n", 1, dst, label);
    checked_write(seq, slen, dst, label);
    checked_write("\n", 1, dst, label);
    if (!is_fasta) {
        checked_write(plus, plen, dst, label);
        if (plen == 0 || plus[plen - 1] != '\n') checked_write("\n", 1, dst, label);
        checked_write(qual, qlen, dst, label);
        checked_write("\n", 1, dst, label);
    }
}

int main(int argc, char **argv) {
    init_nt4_table();
    int check_smrtbell = 1;
    int min_len = 1000;
    double keep_frac = 1.0;
    uint64_t seed = 42ULL;
    uint64_t max_out_bp = 0;
    int count_only = 0;
    int do_sketch = 0;
    uint64_t sketch_scale = 512ULL;
    const char *out_reserve_fq = NULL;
    const char *out_stats = NULL;
    const char **inputs = (const char **)calloc((size_t)argc + 1, sizeof(char *));
    if (!inputs) return 2;
    int n_in = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--no-smrtbell") == 0) check_smrtbell = 0;
        else if (strcmp(argv[i], "--count-only") == 0) count_only = 1;
        else if (strcmp(argv[i], "--sketch-k21") == 0) do_sketch = 1;
        else if (strcmp(argv[i], "--sketch-scale") == 0 && i + 1 < argc) {
            uint64_t req = strtoull(argv[++i], NULL, 10);
            sketch_scale = 1ULL;
            while (sketch_scale < req && sketch_scale < (1ULL << 20)) sketch_scale <<= 1;
        }
        else if (strcmp(argv[i], "--min-len") == 0 && i + 1 < argc) min_len = atoi(argv[++i]);
        else if (strcmp(argv[i], "--keep-frac") == 0 && i + 1 < argc) keep_frac = strtod(argv[++i], NULL);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--max-out-bp") == 0 && i + 1 < argc) max_out_bp = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--out-reserve-fq") == 0 && i + 1 < argc) out_reserve_fq = argv[++i];
        else if (strcmp(argv[i], "--out-stats") == 0 && i + 1 < argc) out_stats = argv[++i];
        else if (argv[i][0] != '-' || strcmp(argv[i], "-") == 0) inputs[n_in++] = argv[i];
    }
    if (n_in == 0) inputs[n_in++] = "-";

    uint64_t adap_mask[4096];
    memset(adap_mask, 0, sizeof(adap_mask));
    uint32_t seed_codes[N_ADAP][N_SEEDS_PER_ADAP];
    size_t adap_lens[N_ADAP];
    for (int a = 0; a < N_ADAP; a++) {
        adap_lens[a] = strlen(DEFAULT_ADAPTERS[a]);
        for (int s = 0; s < N_SEEDS_PER_ADAP; s++) {
            uint32_t c9 = 0;
            for (size_t k = 0; k < 9; k++) {
                c9 = (c9 << 2) | (uint32_t)NT4_TABLE[(unsigned char)DEFAULT_ADAPTERS[a][ADAP_OFFSETS[s] + k]];
            }
            seed_codes[a][s] = c9;
            adap_mask[c9 >> 6] |= (1ULL << (c9 & 63U));
        }
    }

    KmerSketch sk = {0};
    if (do_sketch && sketch_init(&sk, sketch_scale) != 0) {
        fprintf(stderr, "asm_trim_core: out of memory initializing k=21 sketch\n");
        free((void *)inputs);
        return 2;
    }

    uint64_t keep_thresh = UINT64_MAX;
    if (keep_frac < 1.0) {
        if (keep_frac <= 0.0) keep_thresh = 0;
        else keep_thresh = (uint64_t)(keep_frac * (double)UINT64_MAX);
    }

    FILE *fp_res = NULL;
    if (out_reserve_fq) {
        fp_res = fopen(out_reserve_fq, "w");
        if (!fp_res) {
            fprintf(stderr, "asm_trim_core: cannot open %s for write: %s\n", out_reserve_fq, strerror(errno));
            sketch_free(&sk);
            free((void *)inputs);
            return 2;
        }
    }
    FILE *fs = NULL;
    if (out_stats) {
        fs = fopen(out_stats, "w");
        if (!fs) {
            fprintf(stderr, "asm_trim_core: cannot open %s for write: %s\n", out_stats, strerror(errno));
            if (fp_res) fclose(fp_res);
            sketch_free(&sk);
            free((void *)inputs);
            return 2;
        }
    }
    static char outbuf[1 << 20];
    setvbuf(stdout, outbuf, _IOFBF, sizeof(outbuf));

    uint64_t raw_reads = 0, raw_bp = 0;
    uint64_t chimera_discarded = 0, short_discarded = 0, subsampled_reserved = 0;
    uint64_t kept_reads = 0, kept_bp = 0, gc_bp = 0;
    uint64_t gc_hist_high55_reads = 0;

    char *l1 = NULL, *l2 = NULL, *l3 = NULL, *l4 = NULL;
    size_t c1 = 0, c2 = 0, c3 = 0, c4 = 0;
    char *fa_hdr = NULL;
    size_t fa_hdr_cap = 0, fa_hdr_len = 0;
    char *pend_hdr = NULL;
    size_t pend_cap = 0, pend_len = 0;
    char *fa_seq = (char *)calloc(65536, 1);
    size_t fa_seq_cap = 65536;
    if (!fa_seq) return 2;

    for (int fi = 0; fi < n_in; fi++) {
        FILE *fp = strcmp(inputs[fi], "-") == 0 ? stdin : fopen(inputs[fi], "rb");
        if (!fp) {
            fprintf(stderr, "asm_trim_core: cannot open %s: %s\n", inputs[fi], strerror(errno));
            return 2;
        }
        static char inbuf[1 << 20];
        setvbuf(fp, inbuf, _IOFBF, sizeof(inbuf));

        int have_pending_hdr = 0;
        for (;;) {
            ssize_t n1;
            if (have_pending_hdr) {
                if (pend_len + 1 > fa_hdr_cap) {
                    fa_hdr_cap = pend_len + 256;
                    fa_hdr = (char *)realloc(fa_hdr, fa_hdr_cap);
                    if (!fa_hdr) return 2;
                }
                memcpy(fa_hdr, pend_hdr, pend_len + 1);
                fa_hdr_len = pend_len;
                n1 = (ssize_t)fa_hdr_len;
                have_pending_hdr = 0;
            } else {
                n1 = getline(&l1, &c1, fp);
                if (n1 <= 0) break;
                if (n1 == 1 && l1[0] == '\n') continue;
                if (n1 == 2 && l1[0] == '\r' && l1[1] == '\n') continue;
                if ((size_t)n1 + 1 > fa_hdr_cap) {
                    fa_hdr_cap = (size_t)n1 + 256;
                    fa_hdr = (char *)realloc(fa_hdr, fa_hdr_cap);
                    if (!fa_hdr) return 2;
                }
                memcpy(fa_hdr, l1, (size_t)n1 + 1);
                fa_hdr_len = (size_t)n1;
            }

            int is_fasta = 0;
            const char *rec_hdr = fa_hdr;
            size_t rec_hlen = fa_hdr_len;
            const char *rec_seq = NULL;
            size_t rec_slen = 0;
            const char *rec_plus = "+";
            size_t rec_plen = 1;
            const char *rec_qual = NULL;
            size_t rec_qlen = 0;

            if (rec_hdr[0] == '@') {
                ssize_t n2 = getline(&l2, &c2, fp);
                ssize_t n3 = getline(&l3, &c3, fp);
                ssize_t n4 = getline(&l4, &c4, fp);
                if (n2 <= 0 || n3 <= 0 || n4 <= 0 || l3[0] != '+') {
                    fprintf(stderr, "asm_trim_core: truncated or malformed FASTQ record at read %" PRIu64 " in %s\n",
                            raw_reads + 1, inputs[fi]);
                    return 2;
                }
                while (n2 > 0 && (l2[n2 - 1] == '\n' || l2[n2 - 1] == '\r')) l2[--n2] = '\0';
                while (n4 > 0 && (l4[n4 - 1] == '\n' || l4[n4 - 1] == '\r')) l4[--n4] = '\0';
                if (n2 != n4) {
                    fprintf(stderr, "asm_trim_core: sequence/quality length mismatch (%zd != %zd) at read %" PRIu64 "\n",
                            n2, n4, raw_reads + 1);
                    return 2;
                }
                rec_seq = l2;
                rec_slen = (size_t)n2;
                rec_plus = l3;
                rec_plen = (size_t)n3;
                rec_qual = l4;
                rec_qlen = (size_t)n4;
            } else if (rec_hdr[0] == '>') {
                is_fasta = 1;
                size_t slen = 0;
                fa_seq[0] = '\0';
                ssize_t ns;
                while ((ns = getline(&l2, &c2, fp)) > 0) {
                    if (l2[0] == '>' || l2[0] == '@') {
                        if ((size_t)ns + 1 > pend_cap) {
                            pend_cap = (size_t)ns + 256;
                            pend_hdr = (char *)realloc(pend_hdr, pend_cap);
                            if (!pend_hdr) return 2;
                        }
                        memcpy(pend_hdr, l2, (size_t)ns + 1);
                        pend_len = (size_t)ns;
                        have_pending_hdr = 1;
                        break;
                    }
                    while (ns > 0 && (l2[ns - 1] == '\n' || l2[ns - 1] == '\r')) ns--;
                    if (slen + (size_t)ns + 2 >= fa_seq_cap) {
                        fa_seq_cap = (fa_seq_cap * 2) + (size_t)ns + 2;
                        fa_seq = (char *)realloc(fa_seq, fa_seq_cap);
                        if (!fa_seq) return 2;
                    }
                    if (ns > 0) {
                        memcpy(fa_seq + slen, l2, (size_t)ns);
                        slen += (size_t)ns;
                    }
                    fa_seq[slen] = '\0';
                }
                if (slen == 0) {
                    fprintf(stderr, "asm_trim_core: empty FASTA sequence at record %" PRIu64 " in %s\n",
                            raw_reads + 1, inputs[fi]);
                    return 2;
                }
                rec_seq = fa_seq;
                rec_slen = slen;
            } else {
                fprintf(stderr, "asm_trim_core: unexpected record start char '%c' in %s\n", rec_hdr[0], inputs[fi]);
                return 2;
            }

            raw_reads++;
            raw_bp += (uint64_t)rec_slen;

            if ((int)rec_slen < min_len) {
                short_discarded++;
                continue;
            }

            if (check_smrtbell && has_smrtbell_fast(rec_seq, rec_slen, adap_mask, seed_codes, adap_lens)) {
                chimera_discarded++;
                continue;
            }

            size_t qlen = 0;
            while (qlen < rec_hlen && rec_hdr[qlen] != ' ' && rec_hdr[qlen] != '\t' && rec_hdr[qlen] != '\n' && rec_hdr[qlen] != '\r') qlen++;
            uint64_t rh = splitmix64(fnv1a64(rec_hdr + 1, qlen > 1 ? qlen - 1 : qlen) ^ seed);
            int pass_cap = (keep_frac >= 1.0 || rh <= keep_thresh) && (max_out_bp == 0 || kept_bp < max_out_bp);

            if (!pass_cap) {
                subsampled_reserved++;
                if (fp_res) {
                    emit_record(fp_res, out_reserve_fq, is_fasta, rec_hdr, rec_hlen, rec_seq, rec_slen, rec_plus, rec_plen, rec_qual, rec_qlen);
                } else if (max_out_bp > 0 && kept_bp >= max_out_bp && fp == stdin) {
                    char drain[65536];
                    while (fread(drain, 1, sizeof(drain), fp) > 0) {}
                    if (ferror(fp)) return 2;
                    break;
                } else if (max_out_bp > 0 && kept_bp >= max_out_bp) {
                    break;
                }
                continue;
            }

            kept_reads++;
            kept_bp += (uint64_t)rec_slen;
            uint64_t r_gc = 0;
            if (do_sketch) {
                uint64_t fwd = 0ULL, rev = 0ULL;
                int kspan = 0;
                uint64_t smask = sketch_scale - 1ULL;
                for (size_t k = 0; k < rec_slen; k++) {
                    uint8_t b = NT4_TABLE[(unsigned char)rec_seq[k]];
                    if (b == 1 || b == 2) r_gc++;
                    if (b < 4) {
                        fwd = ((fwd << 2) | (uint64_t)b) & SKETCH_KMASK;
                        uint64_t cb = (uint64_t)(3U ^ b);
                        rev = (rev >> 2) | (cb << 40);
                        if (++kspan >= SKETCH_K) {
                            uint64_t canon = fwd < rev ? fwd : rev;
                            uint64_t kh = splitmix64(canon);
                            if ((kh & smask) == 0ULL) {
                                if (sketch_add(&sk, canon, kh) != 0) return 2;
                            }
                        }
                    } else {
                        fwd = 0ULL;
                        rev = 0ULL;
                        kspan = 0;
                    }
                }
            } else {
                for (size_t k = 0; k < rec_slen; k++) {
                    uint8_t b = NT4_TABLE[(unsigned char)rec_seq[k]];
                    if (b == 1 || b == 2) r_gc++;
                }
            }
            gc_bp += r_gc;
            if ((double)r_gc / (double)rec_slen >= 0.55) gc_hist_high55_reads++;

            if (!count_only) {
                emit_record(stdout, "stdout", is_fasta, rec_hdr, rec_hlen, rec_seq, rec_slen, rec_plus, rec_plen, rec_qual, rec_qlen);
            }
        }
        if (ferror(fp)) {
            fprintf(stderr, "asm_trim_core: read error on %s\n", inputs[fi]);
            return 2;
        }
        if (fp != stdin && fclose(fp) != 0) return 2;
        if (max_out_bp > 0 && kept_bp >= max_out_bp && !fp_res) break;
    }

    if (fs) {
        double gc_frac = kept_bp > 0 ? (double)gc_bp / (double)kept_bp : 0.0;
        if (fprintf(fs,
                    "{\n"
                    "  \"raw_reads\": %" PRIu64 ",\n"
                    "  \"raw_bp\": %" PRIu64 ",\n"
                    "  \"chimera_discarded\": %" PRIu64 ",\n"
                    "  \"short_discarded\": %" PRIu64 ",\n"
                    "  \"subsampled_reserved\": %" PRIu64 ",\n"
                    "  \"kept_reads\": %" PRIu64 ",\n"
                    "  \"kept_bp\": %" PRIu64 ",\n"
                    "  \"gc_fraction\": %.6f,\n"
                    "  \"high_gc55_reads\": %" PRIu64,
                    raw_reads, raw_bp, chimera_discarded, short_discarded,
                    subsampled_reserved, kept_reads, kept_bp, gc_frac, gc_hist_high55_reads) < 0) {
            fprintf(stderr, "asm_trim_core: failed writing stats %s\n", out_stats);
            return 2;
        }
        if (do_sketch) {
            uint64_t *hist = (uint64_t *)calloc(SKETCH_MAX_HIST_M + 1, sizeof(uint64_t));
            if (!hist) return 2;
            for (size_t i = 0; i < sk.cap; i++) {
                if (sk.slots[i].key != 0ULL) {
                    uint32_t m = sk.slots[i].count;
                    if (m > SKETCH_MAX_HIST_M) m = SKETCH_MAX_HIST_M;
                    hist[m]++;
                }
            }
            if (fprintf(fs, ",\n  \"kmer21_scale\": %" PRIu64 ",\n  \"kmer21_hist\": [", sketch_scale) < 0) {
                free(hist);
                return 2;
            }
            int first_h = 1;
            for (uint32_t m = 2; m <= SKETCH_MAX_HIST_M; m++) {
                if (hist[m] > 0ULL) {
                    if (fprintf(fs, "%s[%" PRIu32 ", %" PRIu64 "]", first_h ? "" : ", ", m, hist[m] * sketch_scale) < 0) {
                        free(hist);
                        return 2;
                    }
                    first_h = 0;
                }
            }
            free(hist);
            if (fprintf(fs, "]") < 0) return 2;
        }
        if (fprintf(fs, "\n}\n") < 0 || fflush(fs) != 0 || fclose(fs) != 0) {
            fprintf(stderr, "asm_trim_core: failed closing stats %s\n", out_stats);
            return 2;
        }
    }

    if (fp_res && (fflush(fp_res) != 0 || fclose(fp_res) != 0)) return 2;
    if (fflush(stdout) != 0) return 2;
    sketch_free(&sk);
    free(l1); free(l2); free(l3); free(l4);
    free(fa_hdr); free(pend_hdr); free(fa_seq);
    free((void *)inputs);
    return 0;
}
