/*
 * asm_hic_core.c — Streaming Hi-C SAM -> 5'-walk pairer, dynamic SplitMix64 PCR/optical
 * deduplicator (auto-rehashes above 70% occupancy), incremental wave state checkpointing,
 * YaHS PA5 emitter, 4DN .pairs emitter, and per-contig cis/trans nuclear contact accumulator.
 *
 * Also provides `--trim-junctions-fq` with full IUPAC 'N' degeneracy matching
 * (e.g. GANTANTC, GANTCGANTC, CTNATNAG, GATCGANTC), earliest-5'-junction truncation
 * (including `< min_len` 5'-chimera masking), and strict truncated-FASTQ / I/O error checks.
 *
 * Portable C99 (-O3 -msse4.2 -mpopcnt), zero external dependencies beyond libc.
 */

#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#define HIC_STATE_MAGIC 0x4849435354563031ULL /* "HICSTV01" */

typedef struct {
    char *name;
    int64_t length;
    uint64_t cis_mq0;
    uint64_t trans_mq0;
    uint64_t cis_mq_pass;
    uint64_t trans_mq_pass;
    uint64_t trans_to_macro_pass;
} ContigInfo;

typedef struct {
    ContigInfo *items;
    size_t count;
    size_t cap;
    uint32_t *ht_idx;
    size_t ht_mask;
} ContigTable;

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

static FILE *checked_fopen(const char *path, const char *mode) {
    FILE *fp = fopen(path, mode);
    if (!fp) {
        fprintf(stderr, "asm_hic_core: cannot open %s (%s): %s\n", path, mode, strerror(errno));
        exit(2);
    }
    return fp;
}

static void checked_fclose(FILE *fp, const char *label) {
    if (!fp) return;
    if (fflush(fp) != 0) {
        fprintf(stderr, "asm_hic_core: flush failed on %s: %s\n", label, strerror(errno));
        exit(2);
    }
    if (fp != stdout && fp != stdin && fclose(fp) != 0) {
        fprintf(stderr, "asm_hic_core: close failed on %s: %s\n", label, strerror(errno));
        exit(2);
    }
}

static void checked_fwrite(const void *buf, size_t len, FILE *fp, const char *label) {
    if (len > 0 && fwrite(buf, 1, len, fp) != len) {
        fprintf(stderr, "asm_hic_core: write failed on %s: %s\n", label, strerror(errno));
        exit(2);
    }
}

/* Dynamic SplitMix64 open-addressed deduplication table (rehashes at >=70% load) */
typedef struct {
    uint64_t *slots;
    size_t nslots;
    size_t mask;
    size_t used;
    int enabled;
} DedupTable;

static void dedup_init(DedupTable *dt, int bits) {
    memset(dt, 0, sizeof(*dt));
    if (bits <= 0) return;
    if (bits < 14) bits = 14;
    if (bits > 31) bits = 31;
    dt->nslots = (size_t)1ULL << bits;
    dt->mask = dt->nslots - 1;
    dt->slots = (uint64_t *)calloc(dt->nslots, sizeof(uint64_t));
    if (!dt->slots) {
        fprintf(stderr, "asm_hic_core: OOM allocating dedup table (2^%d slots)\n", bits);
        exit(2);
    }
    dt->enabled = 1;
}

static void dedup_grow(DedupTable *dt) {
    size_t new_n = dt->nslots * 2;
    uint64_t *ns = (uint64_t *)calloc(new_n, sizeof(uint64_t));
    if (!ns) {
        fprintf(stderr, "asm_hic_core: OOM growing dedup table to %zu slots\n", new_n);
        exit(2);
    }
    size_t nmask = new_n - 1;
    for (size_t i = 0; i < dt->nslots; i++) {
        uint64_t fp = dt->slots[i];
        if (fp != 0) {
            size_t s = (size_t)(fp & nmask);
            while (ns[s] != 0) s = (s + 1) & nmask;
            ns[s] = fp;
        }
    }
    free(dt->slots);
    dt->slots = ns;
    dt->nslots = new_n;
    dt->mask = nmask;
}

static int dedup_check_or_insert(DedupTable *dt, uint64_t fp) {
    if (!dt->enabled) return 0;
    if (fp == 0) fp = 1;
    size_t slot = (size_t)(fp & dt->mask);
    while (dt->slots[slot] != 0) {
        if (dt->slots[slot] == fp) return 1;
        slot = (slot + 1) & dt->mask;
    }
    if ((dt->used + 1) * 10 >= dt->nslots * 7) {
        dedup_grow(dt);
        slot = (size_t)(fp & dt->mask);
        while (dt->slots[slot] != 0) {
            slot = (slot + 1) & dt->mask;
        }
    }
    dt->slots[slot] = fp;
    dt->used++;
    return 0;
}

static void contig_table_init(ContigTable *ct) {
    ct->items = NULL;
    ct->count = 0;
    ct->cap = 0;
    ct->ht_mask = (1u << 16) - 1u;
    ct->ht_idx = (uint32_t *)calloc(ct->ht_mask + 1, sizeof(uint32_t));
    if (!ct->ht_idx) {
        fprintf(stderr, "asm_hic_core: OOM allocating contig hash\n");
        exit(2);
    }
}

static void contig_table_rehash(ContigTable *ct, size_t new_pow2) {
    uint32_t *nht = (uint32_t *)calloc(new_pow2, sizeof(uint32_t));
    if (!nht) {
        fprintf(stderr, "asm_hic_core: OOM rehashing contig table\n");
        exit(2);
    }
    size_t mask = new_pow2 - 1;
    for (size_t i = 0; i < ct->count; i++) {
        uint64_t h = fnv1a64(ct->items[i].name, strlen(ct->items[i].name));
        size_t slot = (size_t)(h & mask);
        while (nht[slot] != 0) slot = (slot + 1) & mask;
        nht[slot] = (uint32_t)(i + 1);
    }
    free(ct->ht_idx);
    ct->ht_idx = nht;
    ct->ht_mask = mask;
}

static int32_t contig_table_add(ContigTable *ct, const char *name, size_t nlen, int64_t length) {
    if ((ct->count + 1) * 2 >= (ct->ht_mask + 1)) {
        contig_table_rehash(ct, (ct->ht_mask + 1) * 2);
    }
    uint64_t h = fnv1a64(name, nlen);
    size_t slot = (size_t)(h & ct->ht_mask);
    while (ct->ht_idx[slot] != 0) {
        uint32_t idx = ct->ht_idx[slot] - 1;
        if (strlen(ct->items[idx].name) == nlen && memcmp(ct->items[idx].name, name, nlen) == 0) {
            if (length > ct->items[idx].length) ct->items[idx].length = length;
            return (int32_t)idx;
        }
        slot = (slot + 1) & ct->ht_mask;
    }
    if (ct->count == ct->cap) {
        ct->cap = ct->cap ? ct->cap * 2 : 1024;
        ct->items = (ContigInfo *)realloc(ct->items, ct->cap * sizeof(ContigInfo));
        if (!ct->items) exit(2);
    }
    char *dup = (char *)malloc(nlen + 1);
    if (!dup) exit(2);
    if (nlen > 0) memcpy(dup, name, nlen);
    dup[nlen] = '\0';
    int32_t idx = (int32_t)ct->count++;
    memset(&ct->items[idx], 0, sizeof(ContigInfo));
    ct->items[idx].name = dup;
    ct->items[idx].length = length;
    ct->ht_idx[slot] = (uint32_t)(idx + 1);
    return idx;
}

static int32_t contig_table_find(const ContigTable *ct, const char *name, size_t nlen) {
    uint64_t h = fnv1a64(name, nlen);
    size_t slot = (size_t)(h & ct->ht_mask);
    while (ct->ht_idx[slot] != 0) {
        uint32_t idx = ct->ht_idx[slot] - 1;
        if (strlen(ct->items[idx].name) == nlen && memcmp(ct->items[idx].name, name, nlen) == 0) {
            return (int32_t)idx;
        }
        slot = (slot + 1) & ct->ht_mask;
    }
    return -1;
}

typedef struct {
    int valid;
    int32_t cid;
    int64_t pos5;
    int32_t q5;
    int mapq;
    int is_rev;
} BestEndAln;

static void parse_cigar_5prime(const char *cig, size_t clen, int is_rev, int64_t pos1, int32_t *out_q5, int64_t *out_pos5) {
    if (pos1 < 1) pos1 = 1;
    if (clen == 0 || (clen == 1 && cig[0] == '*')) {
        *out_q5 = 0;
        *out_pos5 = pos1;
        return;
    }
    int64_t num = 0;
    int64_t lead_clip = 0;
    int64_t trail_clip = 0;
    int64_t r_aln = 0;
    int seen_aligned = 0;
    for (size_t i = 0; i < clen; i++) {
        unsigned char c = (unsigned char)cig[i];
        if (c >= '0' && c <= '9') {
            num = num * 10 + (c - '0');
        } else {
            if (c == 'S' || c == 'H') {
                if (!seen_aligned) lead_clip += num;
                else trail_clip += num;
            } else if (c == 'M' || c == '=' || c == 'X') {
                seen_aligned = 1;
                r_aln += num;
            } else if (c == 'D' || c == 'N') {
                seen_aligned = 1;
                r_aln += num;
            } else if (c == 'I') {
                seen_aligned = 1;
            }
            num = 0;
        }
    }
    if (!is_rev) {
        *out_q5 = (int32_t)lead_clip;
        *out_pos5 = pos1;
    } else {
        *out_q5 = (int32_t)trail_clip;
        *out_pos5 = pos1 + (r_aln > 0 ? r_aln - 1 : 0);
    }
}

/* Case-insensitive + IUPAC 'N' wildcard junction matcher */
static const char *match_iupac_motif(const char *seq, size_t slen, const char *motif, size_t mlen) {
    if (mlen == 0 || slen < mlen) return NULL;
    size_t lim = slen - mlen;
    for (size_t i = 0; i <= lim; i++) {
        size_t k = 0;
        for (; k < mlen; k++) {
            unsigned char s = (unsigned char)seq[i + k];
            if (s >= 'a' && s <= 'z') s = (unsigned char)(s - 32);
            unsigned char m = (unsigned char)motif[k];
            if (m >= 'a' && m <= 'z') m = (unsigned char)(m - 32);
            if (m == 'N') {
                if (s != 'A' && s != 'C' && s != 'G' && s != 'T') break;
            } else if (s != m) {
                break;
            }
        }
        if (k == mlen) return seq + i;
    }
    return NULL;
}

/*
 * Find the earliest (5'-most) restriction ligation junction across all motifs.
 * If the earliest junction occurs before `min_len` (`cut < min_len`), return 0
 * and set `*out_short_junc = 1` so the chimeric read is masked rather than
 * emitted untrimmed (which would mis-align the downstream 3' partner).
 */
static size_t trim_seq_at_junctions(
    const char *seq,
    size_t slen,
    char junctions[][32],
    const size_t *jlens,
    int nj,
    int min_len,
    int *out_short_junc
) {
    *out_short_junc = 0;
    size_t earliest_pos = slen;
    size_t earliest_cut = slen;
    int found = 0;
    int eff_min = (min_len > 0) ? min_len : 0;

    for (int j = 0; j < nj; j++) {
        const char *hit = match_iupac_motif(seq, slen, junctions[j], jlens[j]);
        if (hit) {
            size_t pos = (size_t)(hit - seq);
            size_t cut = pos + (jlens[j] / 2);
            if (!found || pos < earliest_pos || (pos == earliest_pos && cut < earliest_cut)) {
                found = 1;
                earliest_pos = pos;
                earliest_cut = cut;
            }
        }
    }
    if (!found) return slen;
    if (earliest_cut < (size_t)eff_min) {
        *out_short_junc = 1;
        return 0;
    }
    return earliest_cut;
}

static int parse_junction_list(const char *junction_csv, char junctions[][32], size_t *jlens) {
    int nj = 0;
    if (junction_csv && junction_csv[0] && strcmp(junction_csv, "none") != 0) {
        const char *p = junction_csv;
        while (*p && nj < 32) {
            const char *comma = strchr(p, ',');
            size_t l = comma ? (size_t)(comma - p) : strlen(p);
            if (l > 0 && l < 31) {
                memcpy(junctions[nj], p, l);
                junctions[nj][l] = '\0';
                jlens[nj] = l;
                nj++;
            }
            if (!comma) break;
            p = comma + 1;
        }
    }
    return nj;
}

static void emit_trimmed_fq_record(const char *hdr, ssize_t hlen, const char *seq_raw, ssize_t slen_raw,
                                   const char *qual_raw, int clip5, char junctions[][32], const size_t *jlens,
                                   int nj, int min_len, const char *mate_suffix) {
    ssize_t c5 = (clip5 > 0) ? (ssize_t)clip5 : 0;
    ssize_t start = (c5 < slen_raw) ? c5 : slen_raw;
    const char *seq = seq_raw + start;
    const char *qual = qual_raw + start;
    size_t slen = (size_t)(slen_raw - start);
    int short_junc = 0;
    size_t cut = trim_seq_at_junctions(seq, slen, junctions, jlens, nj, min_len, &short_junc);

    ssize_t tok = 0;
    while (tok < hlen && hdr[tok] != ' ' && hdr[tok] != '\t' && hdr[tok] != '\n' && hdr[tok] != '\r') tok++;
    if (mate_suffix) {
        if (tok > 2 && hdr[tok - 2] == '/' && (hdr[tok - 1] == '1' || hdr[tok - 1] == '2')) tok -= 2;
        checked_fwrite(hdr, (size_t)tok, stdout, "stdout");
        checked_fwrite(mate_suffix, strlen(mate_suffix), stdout, "stdout");
        checked_fwrite("\n", 1, stdout, "stdout");
    } else {
        checked_fwrite(hdr, (size_t)hlen, stdout, "stdout");
        if (hlen == 0 || hdr[hlen - 1] != '\n') checked_fwrite("\n", 1, stdout, "stdout");
    }
    if (cut == 0 || short_junc) {
        /* Preserve paired mate order while ensuring <min_len 5' chimeras or fully clipped reads stay unmapped */
        checked_fwrite("N\n+\n!\n", 6, stdout, "stdout");
    } else {
        checked_fwrite(seq, cut, stdout, "stdout");
        checked_fwrite("\n+\n", 3, stdout, "stdout");
        checked_fwrite(qual, cut, stdout, "stdout");
        checked_fwrite("\n", 1, stdout, "stdout");
    }
}

static int run_trim_junctions_fq(int clip5, const char *junction_csv, int min_len, const char *r1_path, const char *r2_path) {
    if (clip5 < 0) clip5 = 0;
    if (min_len < 0) min_len = 0;
    char junctions[32][32];
    size_t jlens[32];
    int nj = parse_junction_list(junction_csv, junctions, jlens);

    static char outbuf[1 << 20];
    setvbuf(stdout, outbuf, _IOFBF, sizeof(outbuf));

    if (r1_path && r2_path) {
        FILE *f1 = checked_fopen(r1_path, "r");
        FILE *f2 = checked_fopen(r2_path, "r");
        char *a1 = NULL, *a2 = NULL, *a3 = NULL, *a4 = NULL;
        char *b1 = NULL, *b2 = NULL, *b3 = NULL, *b4 = NULL;
        size_t ca1 = 0, ca2 = 0, ca3 = 0, ca4 = 0, cb1 = 0, cb2 = 0, cb3 = 0, cb4 = 0;
        for (;;) {
            ssize_t na1 = getline(&a1, &ca1, f1);
            ssize_t nb1 = getline(&b1, &cb1, f2);
            if (na1 <= 0 && nb1 <= 0) break;
            if (na1 <= 0 || nb1 <= 0) {
                fprintf(stderr, "asm_hic_core: paired FASTQ read-count mismatch between %s and %s\n", r1_path, r2_path);
                return 2;
            }
            ssize_t na2 = getline(&a2, &ca2, f1), na3 = getline(&a3, &ca3, f1), na4 = getline(&a4, &ca4, f1);
            ssize_t nb2 = getline(&b2, &cb2, f2), nb3 = getline(&b3, &cb3, f2), nb4 = getline(&b4, &cb4, f2);
            if (na2 <= 0 || na3 <= 0 || na4 <= 0 || nb2 <= 0 || nb3 <= 0 || nb4 <= 0 || a1[0] != '@' || b1[0] != '@' || a3[0] != '+' || b3[0] != '+') {
                fprintf(stderr, "asm_hic_core: truncated or malformed paired FASTQ record\n");
                return 2;
            }
            while (na2 > 0 && (a2[na2 - 1] == '\n' || a2[na2 - 1] == '\r')) a2[--na2] = '\0';
            while (na4 > 0 && (a4[na4 - 1] == '\n' || a4[na4 - 1] == '\r')) a4[--na4] = '\0';
            while (nb2 > 0 && (b2[nb2 - 1] == '\n' || b2[nb2 - 1] == '\r')) b2[--nb2] = '\0';
            while (nb4 > 0 && (b4[nb4 - 1] == '\n' || b4[nb4 - 1] == '\r')) b4[--nb4] = '\0';
            if (na2 != na4 || nb2 != nb4) {
                fprintf(stderr, "asm_hic_core: paired FASTQ seq/qual length mismatch\n");
                return 2;
            }
            emit_trimmed_fq_record(a1, na1, a2, na2, a4, clip5, junctions, jlens, nj, min_len, "/1");
            emit_trimmed_fq_record(b1, nb1, b2, nb2, b4, clip5, junctions, jlens, nj, min_len, "/2");
        }
        if (ferror(f1) || ferror(f2)) return 2;
        free(a1); free(a2); free(a3); free(a4);
        free(b1); free(b2); free(b3); free(b4);
        fclose(f1); fclose(f2);
        checked_fclose(stdout, "stdout");
        return 0;
    }

    char *l1 = NULL, *l2 = NULL, *l3 = NULL, *l4 = NULL;
    size_t c1 = 0, c2 = 0, c3 = 0, c4 = 0;
    ssize_t n1;
    while ((n1 = getline(&l1, &c1, stdin)) > 0) {
        if (n1 == 1 && l1[0] == '\n') continue;
        ssize_t n2 = getline(&l2, &c2, stdin);
        ssize_t n3 = getline(&l3, &c3, stdin);
        ssize_t n4 = getline(&l4, &c4, stdin);
        if (l1[0] != '@' || n2 <= 0 || n3 <= 0 || n4 <= 0 || l3[0] != '+') {
            fprintf(stderr, "asm_hic_core: truncated or malformed FASTQ record on stdin\n");
            return 2;
        }
        while (n2 > 0 && (l2[n2 - 1] == '\n' || l2[n2 - 1] == '\r')) l2[--n2] = '\0';
        while (n4 > 0 && (l4[n4 - 1] == '\n' || l4[n4 - 1] == '\r')) l4[--n4] = '\0';
        if (n2 != n4) {
            fprintf(stderr, "asm_hic_core: FASTQ seq/qual length mismatch on stdin\n");
            return 2;
        }
        emit_trimmed_fq_record(l1, n1, l2, n2, l4, clip5, junctions, jlens, nj, min_len, NULL);
    }
    if (ferror(stdin)) return 2;
    free(l1); free(l2); free(l3); free(l4);
    checked_fclose(stdout, "stdout");
    return 0;
}

typedef struct {
    uint64_t total_pairs;
    uint64_t unmapped_or_single;
    uint64_t low_mapq_uu;
    uint64_t uu_mq1;
    uint64_t dup_pairs;
    uint64_t dedup_mq0_pairs;
    uint64_t dedup_pa5_emitted;
    uint64_t cis_pass;
    uint64_t trans_pass;
} StreamStats;

static void save_hic_state(const char *path, const StreamStats *st, const ContigTable *ct, const DedupTable *dt) {
    FILE *fp = checked_fopen(path, "wb");
    uint64_t magic = HIC_STATE_MAGIC;
    uint64_t n_ctg = (uint64_t)ct->count;
    uint64_t n_dedup = (uint64_t)(dt->enabled ? dt->used : 0);
    checked_fwrite(&magic, sizeof(magic), fp, path);
    checked_fwrite(st, sizeof(*st), fp, path);
    checked_fwrite(&n_ctg, sizeof(n_ctg), fp, path);
    for (size_t i = 0; i < ct->count; i++) {
        const ContigInfo *ci = &ct->items[i];
        uint32_t nl = (uint32_t)strlen(ci->name);
        checked_fwrite(&nl, sizeof(nl), fp, path);
        if (nl > 0) checked_fwrite(ci->name, nl, fp, path);
        checked_fwrite(&ci->length, sizeof(ci->length), fp, path);
        checked_fwrite(&ci->cis_mq0, sizeof(ci->cis_mq0), fp, path);
        checked_fwrite(&ci->trans_mq0, sizeof(ci->trans_mq0), fp, path);
        checked_fwrite(&ci->cis_mq_pass, sizeof(ci->cis_mq_pass), fp, path);
        checked_fwrite(&ci->trans_mq_pass, sizeof(ci->trans_mq_pass), fp, path);
        checked_fwrite(&ci->trans_to_macro_pass, sizeof(ci->trans_to_macro_pass), fp, path);
    }
    checked_fwrite(&n_dedup, sizeof(n_dedup), fp, path);
    if (dt->enabled && dt->used > 0) {
        size_t written = 0;
        for (size_t s = 0; s < dt->nslots; s++) {
            if (dt->slots[s] != 0) {
                checked_fwrite(&dt->slots[s], sizeof(uint64_t), fp, path);
                written++;
            }
        }
        if (written != dt->used) exit(2);
    }
    checked_fclose(fp, path);
}

static void load_hic_state(const char *path, StreamStats *st, ContigTable *ct, DedupTable *dt) {
    FILE *fp = checked_fopen(path, "rb");
    uint64_t magic = 0, n_ctg = 0, n_dedup = 0;
    if (fread(&magic, sizeof(magic), 1, fp) != 1 || magic != HIC_STATE_MAGIC ||
        fread(st, sizeof(*st), 1, fp) != 1 ||
        fread(&n_ctg, sizeof(n_ctg), 1, fp) != 1) {
        fprintf(stderr, "asm_hic_core: invalid hic state %s\n", path);
        exit(2);
    }
    for (uint64_t i = 0; i < n_ctg; i++) {
        uint32_t nl = 0;
        if (fread(&nl, sizeof(nl), 1, fp) != 1 || nl > 4096) exit(2);
        char *nbuf = (char *)malloc(nl + 1);
        if (!nbuf) exit(2);
        if (nl > 0 && fread(nbuf, 1, nl, fp) != nl) exit(2);
        nbuf[nl] = '\0';
        int64_t length = 0;
        uint64_t cm0 = 0, tm0 = 0, cmp = 0, tmp = 0, tmac = 0;
        if (fread(&length, sizeof(length), 1, fp) != 1 ||
            fread(&cm0, sizeof(cm0), 1, fp) != 1 ||
            fread(&tm0, sizeof(tm0), 1, fp) != 1 ||
            fread(&cmp, sizeof(cmp), 1, fp) != 1 ||
            fread(&tmp, sizeof(tmp), 1, fp) != 1 ||
            fread(&tmac, sizeof(tmac), 1, fp) != 1) exit(2);
        int32_t cid = contig_table_add(ct, nbuf, nl, length);
        free(nbuf);
        ct->items[cid].cis_mq0 += cm0;
        ct->items[cid].trans_mq0 += tm0;
        ct->items[cid].cis_mq_pass += cmp;
        ct->items[cid].trans_mq_pass += tmp;
        ct->items[cid].trans_to_macro_pass += tmac;
    }
    if (fread(&n_dedup, sizeof(n_dedup), 1, fp) != 1) exit(2);
    for (uint64_t k = 0; k < n_dedup; k++) {
        uint64_t hv = 0;
        if (fread(&hv, sizeof(hv), 1, fp) != 1) exit(2);
        if (dt->enabled) dedup_check_or_insert(dt, hv);
    }
    fclose(fp);
}

static void flush_group(
    const char *qname,
    size_t qname_len,
    const BestEndAln *r1,
    const BestEndAln *r2,
    ContigTable *ct,
    DedupTable *dt,
    int wobble_shift,
    int min_mapq_pa5,
    int64_t macro_min_bp,
    FILE *fp_pa5,
    FILE **fp_wave,
    const char *wave_dir,
    uint64_t wave_pairs,
    uint32_t *cur_wave_idx,
    FILE *fp_pairs_mq0,
    FILE *fp_pairs_mq10,
    StreamStats *st
) {
    if (qname_len == 0) return;
    st->total_pairs++;

    if (wave_dir && wave_pairs > 0) {
        uint32_t target_wave = (uint32_t)((st->total_pairs - 1) / wave_pairs) + 1;
        if (target_wave != *cur_wave_idx || *fp_wave == NULL) {
            if (*fp_wave) checked_fclose(*fp_wave, "wave_pa5");
            char wpath[1024];
            snprintf(wpath, sizeof(wpath), "%s/wave_%03u.pa5", wave_dir, target_wave);
            *fp_wave = checked_fopen(wpath, "w");
            *cur_wave_idx = target_wave;
        }
    }

    if (!r1->valid || !r2->valid) {
        st->unmapped_or_single++;
        return;
    }

    const BestEndAln *a = r1;
    const BestEndAln *b = r2;
    if (a->cid > b->cid || (a->cid == b->cid && a->pos5 > b->pos5)) {
        a = r2;
        b = r1;
    }

    int is_uu = (a->mapq >= 1 && b->mapq >= 1);
    if (is_uu) st->uu_mq1++;
    else st->low_mapq_uu++;

    int ws = wobble_shift;
    if (ws < 0) ws = 0;
    if (ws > 30) ws = 30;
    uint64_t up1 = (uint64_t)(a->pos5 > 0 ? a->pos5 : 0);
    uint64_t up2 = (uint64_t)(b->pos5 > 0 ? b->pos5 : 0);
    uint64_t p1_bin = up1 >> ws;
    uint64_t p2_bin = up2 >> ws;
    /* Use contig-name hashes rather than arrival cid so cross-wave state hashes stay invariant */
    uint64_t ch1 = fnv1a64(ct->items[a->cid].name, strlen(ct->items[a->cid].name));
    uint64_t ch2 = fnv1a64(ct->items[b->cid].name, strlen(ct->items[b->cid].name));
    uint64_t raw_k1 = splitmix64(ch1 ^ (p1_bin << 1) ^ (uint64_t)(a->is_rev & 1));
    uint64_t raw_k2 = splitmix64(ch2 ^ (p2_bin << 1) ^ (uint64_t)(b->is_rev & 1));
    uint64_t fp = splitmix64(raw_k1 ^ splitmix64(raw_k2 + 0x517cc1b727220a95ULL));
    if (fp == 0) fp = 1;

    if (is_uu && dedup_check_or_insert(dt, fp)) {
        st->dup_pairs++;
        return;
    }

    st->dedup_mq0_pairs++;
    const char *cname1 = ct->items[a->cid].name;
    const char *cname2 = ct->items[b->cid].name;
    if (a->cid == b->cid) ct->items[a->cid].cis_mq0++;
    else {
        ct->items[a->cid].trans_mq0++;
        ct->items[b->cid].trans_mq0++;
    }

    if (fp_pairs_mq0) {
        if (fprintf(fp_pairs_mq0, "%.*s\t%s\t%" PRId64 "\t%s\t%" PRId64 "\t%c\t%c\tUU\t%d\t%d\n",
                    (int)qname_len, qname, cname1, a->pos5, cname2, b->pos5,
                    a->is_rev ? '-' : '+', b->is_rev ? '-' : '+', a->mapq, b->mapq) < 0) exit(2);
    }

    if (a->mapq >= min_mapq_pa5 && b->mapq >= min_mapq_pa5) {
        st->dedup_pa5_emitted++;
        if (a->cid == b->cid) {
            st->cis_pass++;
            ct->items[a->cid].cis_mq_pass++;
        } else {
            st->trans_pass++;
            ct->items[a->cid].trans_mq_pass++;
            ct->items[b->cid].trans_mq_pass++;
            if (ct->items[b->cid].length >= macro_min_bp) ct->items[a->cid].trans_to_macro_pass++;
            if (ct->items[a->cid].length >= macro_min_bp) ct->items[b->cid].trans_to_macro_pass++;
        }

        if (fp_pa5) {
            if (fprintf(fp_pa5, "%.*s\t%s\t%" PRId64 "\t%s\t%" PRId64 "\t%d\t%d\n",
                        (int)qname_len, qname, cname1, a->pos5, cname2, b->pos5, a->mapq, b->mapq) < 0) exit(2);
        }
        if (*fp_wave) {
            if (fprintf(*fp_wave, "%.*s\t%s\t%" PRId64 "\t%s\t%" PRId64 "\t%d\t%d\n",
                        (int)qname_len, qname, cname1, a->pos5, cname2, b->pos5, a->mapq, b->mapq) < 0) exit(2);
        }
        if (fp_pairs_mq10) {
            if (fprintf(fp_pairs_mq10, "%.*s\t%s\t%" PRId64 "\t%s\t%" PRId64 "\t%c\t%c\tUU\t%d\t%d\n",
                        (int)qname_len, qname, cname1, a->pos5, cname2, b->pos5,
                        a->is_rev ? '-' : '+', b->is_rev ? '-' : '+', a->mapq, b->mapq) < 0) exit(2);
        }
    }
}

static void write_pairs_header(FILE *fp, const ContigTable *ct) {
    if (fprintf(fp, "## pairs format v1.0.0\n#sorted: none\n") < 0) exit(2);
    for (size_t i = 0; i < ct->count; i++) {
        if (fprintf(fp, "#chromsize: %s %" PRId64 "\n", ct->items[i].name, ct->items[i].length) < 0) exit(2);
    }
    if (fprintf(fp, "#columns: readID chrom1 pos1 chrom2 pos2 strand1 strand2 pair_type mapq1 mapq2\n") < 0) exit(2);
}

typedef struct {
    int64_t cbeg;
    int64_t cend;
    int32_t scaf_id;
    int64_t sbeg;
    int64_t send;
    int is_minus;
    int next_seg;
} AgpSeg;

static int run_lift_agp_pairs(const char *agp_path, const char *in_pairs, const char *out_pairs,
                              const char *out_scaf_contacts, int64_t macro_min_bp) {
    FILE *fa = checked_fopen(agp_path, "r");
    ContigTable scafs, ctgs;
    contig_table_init(&scafs);
    contig_table_init(&ctgs);

    AgpSeg *segs = NULL;
    size_t n_segs = 0, cap_segs = 0;
    int *ctg_head = NULL;
    size_t cap_head = 0;

    char *line = NULL;
    size_t lcap = 0;
    ssize_t nr;
    while ((nr = getline(&line, &lcap, fa)) > 0) {
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
        char *f[10];
        int nf = 0;
        char *p = line;
        while (nf < 9) {
            char *tab = strchr(p, '\t');
            f[nf++] = p;
            if (!tab) break;
            *tab = '\0';
            p = tab + 1;
        }
        if (nf < 8) continue;
        for (int k = 0; k < nf; k++) {
            size_t l = strlen(f[k]);
            while (l > 0 && (f[k][l - 1] == '\n' || f[k][l - 1] == '\r')) f[k][--l] = '\0';
        }
        int64_t sbeg = strtoll(f[1], NULL, 10);
        int64_t send = strtoll(f[2], NULL, 10);
        int32_t sid = contig_table_add(&scafs, f[0], strlen(f[0]), send);
        if (f[4][0] == 'N' || f[4][0] == 'U') continue;

        int32_t cid = contig_table_add(&ctgs, f[5], strlen(f[5]), 0);
        if ((size_t)cid >= cap_head) {
            size_t nc = cap_head ? cap_head * 2 : 2048;
            while (nc <= (size_t)cid) nc *= 2;
            int *nh = (int *)realloc(ctg_head, nc * sizeof(int));
            if (!nh) exit(2);
            for (size_t j = cap_head; j < nc; j++) nh[j] = -1;
            ctg_head = nh;
            cap_head = nc;
        }
        if (n_segs == cap_segs) {
            cap_segs = cap_segs ? cap_segs * 2 : 2048;
            segs = (AgpSeg *)realloc(segs, cap_segs * sizeof(AgpSeg));
            if (!segs) exit(2);
        }
        int seg_idx = (int)n_segs++;
        segs[seg_idx].cbeg = strtoll(f[6], NULL, 10);
        segs[seg_idx].cend = strtoll(f[7], NULL, 10);
        segs[seg_idx].scaf_id = sid;
        segs[seg_idx].sbeg = sbeg;
        segs[seg_idx].send = send;
        segs[seg_idx].is_minus = (nf >= 9 && f[8][0] == '-') ? 1 : 0;
        segs[seg_idx].next_seg = ctg_head[cid];
        ctg_head[cid] = seg_idx;
    }
    fclose(fa);

    FILE *fi = checked_fopen(in_pairs, "r");
    FILE *fo = checked_fopen(out_pairs, "w");
    FILE *fc = out_scaf_contacts ? checked_fopen(out_scaf_contacts, "w") : NULL;
    write_pairs_header(fo, &scafs);

    while ((nr = getline(&line, &lcap, fi)) > 0) {
        if (line[0] == '#' || line[0] == '\n') continue;
        char *f[11];
        int nf = 0;
        char *p = line;
        while (nf < 10) {
            char *tab = strchr(p, '\t');
            f[nf++] = p;
            if (!tab) break;
            *tab = '\0';
            p = tab + 1;
        }
        if (nf < 10) continue;
        size_t llast = strlen(f[9]);
        while (llast > 0 && (f[9][llast - 1] == '\n' || f[9][llast - 1] == '\r')) f[9][--llast] = '\0';

        int32_t c1 = contig_table_find(&ctgs, f[1], strlen(f[1]));
        int32_t c2 = contig_table_find(&ctgs, f[3], strlen(f[3]));
        if (c1 < 0 || c2 < 0 || (size_t)c1 >= cap_head || (size_t)c2 >= cap_head) continue;
        int64_t p1 = strtoll(f[2], NULL, 10);
        int64_t p2 = strtoll(f[4], NULL, 10);
        if (p1 < 1) p1 = 1;
        if (p2 < 1) p2 = 1;
        char st1 = f[5][0], st2 = f[6][0];

        int sidx1 = -1, sidx2 = -1;
        for (int s = ctg_head[c1]; s >= 0; s = segs[s].next_seg) {
            if (p1 >= segs[s].cbeg && p1 <= segs[s].cend) { sidx1 = s; break; }
        }
        for (int s = ctg_head[c2]; s >= 0; s = segs[s].next_seg) {
            if (p2 >= segs[s].cbeg && p2 <= segs[s].cend) { sidx2 = s; break; }
        }
        if (sidx1 < 0 || sidx2 < 0) continue;

        int32_t sid1 = segs[sidx1].scaf_id;
        int64_t sp1 = segs[sidx1].is_minus ? (segs[sidx1].send - (p1 - segs[sidx1].cbeg)) : (segs[sidx1].sbeg + (p1 - segs[sidx1].cbeg));
        if (sp1 < 1) sp1 = 1;
        char sst1 = segs[sidx1].is_minus ? (st1 == '+' ? '-' : '+') : st1;

        int32_t sid2 = segs[sidx2].scaf_id;
        int64_t sp2 = segs[sidx2].is_minus ? (segs[sidx2].send - (p2 - segs[sidx2].cbeg)) : (segs[sidx2].sbeg + (p2 - segs[sidx2].cbeg));
        if (sp2 < 1) sp2 = 1;
        char sst2 = segs[sidx2].is_minus ? (st2 == '+' ? '-' : '+') : st2;

        const char *m1 = f[8], *m2 = f[9];
        if (sid1 > sid2 || (sid1 == sid2 && sp1 > sp2)) {
            int32_t tsid = sid1; sid1 = sid2; sid2 = tsid;
            int64_t tsp = sp1; sp1 = sp2; sp2 = tsp;
            char tst = sst1; sst1 = sst2; sst2 = tst;
            const char *tm = m1; m1 = m2; m2 = tm;
        }
        if (sid1 == sid2) {
            scafs.items[sid1].cis_mq_pass++;
        } else {
            scafs.items[sid1].trans_mq_pass++;
            scafs.items[sid2].trans_mq_pass++;
            if (scafs.items[sid2].length >= macro_min_bp) scafs.items[sid1].trans_to_macro_pass++;
            if (scafs.items[sid1].length >= macro_min_bp) scafs.items[sid2].trans_to_macro_pass++;
        }
        if (fprintf(fo, "%s\t%s\t%" PRId64 "\t%s\t%" PRId64 "\t%c\t%c\t%s\t%s\t%s\n",
                    f[0], scafs.items[sid1].name, sp1, scafs.items[sid2].name, sp2, sst1, sst2, f[7], m1, m2) < 0) exit(2);
    }
    if (ferror(fi)) return 2;
    fclose(fi);
    checked_fclose(fo, out_pairs);

    if (fc) {
        if (fprintf(fc, "contig\tlength_bp\tcis_mq0\ttrans_mq0\tcis_mq_pass\ttrans_mq_pass\ttrans_to_macro_pass\ttrans_macro_per_kb\n") < 0) exit(2);
        for (size_t i = 0; i < scafs.count; i++) {
            double kb = scafs.items[i].length > 0 ? (double)scafs.items[i].length / 1000.0 : 1.0;
            if (fprintf(fc, "%s\t%" PRId64 "\t0\t0\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\t%.4f\n",
                        scafs.items[i].name, scafs.items[i].length,
                        scafs.items[i].cis_mq_pass, scafs.items[i].trans_mq_pass,
                        scafs.items[i].trans_to_macro_pass,
                        (double)scafs.items[i].trans_to_macro_pass / kb) < 0) exit(2);
        }
        checked_fclose(fc, out_scaf_contacts);
    }

    free(line);
    free(segs);
    free(ctg_head);
    for (size_t i = 0; i < scafs.count; i++) free(scafs.items[i].name);
    free(scafs.items); free(scafs.ht_idx);
    for (size_t i = 0; i < ctgs.count; i++) free(ctgs.items[i].name);
    free(ctgs.items); free(ctgs.ht_idx);
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "--lift-agp") == 0) {
        const char *agp_p = argc >= 3 ? argv[2] : NULL;
        const char *in_p = NULL;
        const char *out_p = NULL;
        const char *out_c = NULL;
        int64_t macro_bp = 5000000LL;
        for (int i = 3; i < argc; i++) {
            if (strcmp(argv[i], "--in-pairs") == 0 && i + 1 < argc) in_p = argv[++i];
            else if (strcmp(argv[i], "--out-pairs") == 0 && i + 1 < argc) out_p = argv[++i];
            else if (strcmp(argv[i], "--out-contacts") == 0 && i + 1 < argc) out_c = argv[++i];
            else if (strcmp(argv[i], "--macro-min-bp") == 0 && i + 1 < argc) macro_bp = atoll(argv[++i]);
        }
        if (!agp_p || !in_p || !out_p) {
            fprintf(stderr, "Usage: asm_hic_core --lift-agp <agp> --in-pairs <in> --out-pairs <out> [--out-contacts <tsv>]\n");
            return 2;
        }
        return run_lift_agp_pairs(agp_p, in_p, out_p, out_c, macro_bp);
    }
    if (argc >= 2 && strcmp(argv[1], "--trim-junctions-fq") == 0) {
        int clip5 = 0;
        const char *motifs = "GATCGATC,GANTANTC,GATCANTC,GANTGATC,CTNATNAG,GATCTNAG,CTNAGATC,GANTTNAG,CTNAANTC,TTATAA";
        int min_len = 28;
        const char *r1_p = NULL;
        const char *r2_p = NULL;
        for (int i = 2; i < argc; i++) {
            if (strcmp(argv[i], "--clip5") == 0 && i + 1 < argc) clip5 = atoi(argv[++i]);
            else if (strcmp(argv[i], "--motifs") == 0 && i + 1 < argc) motifs = argv[++i];
            else if (strcmp(argv[i], "--min-len") == 0 && i + 1 < argc) min_len = atoi(argv[++i]);
            else if (strcmp(argv[i], "--interleave") == 0 && i + 2 < argc) {
                r1_p = argv[++i];
                r2_p = argv[++i];
            }
        }
        if (clip5 < 0) clip5 = 0;
        if (min_len < 0) min_len = 0;
        return run_trim_junctions_fq(clip5, motifs, min_len, r1_p, r2_p);
    }

    const char *out_pa5 = NULL;
    const char *wave_dir = NULL;
    uint64_t wave_pairs = 25000000ULL;
    const char *out_pairs_mq0 = NULL;
    const char *out_pairs_mq10 = NULL;
    const char *out_contacts = NULL;
    const char *out_stats = NULL;
    const char *in_state = NULL;
    const char *out_state = NULL;
    int min_mapq = 10;
    int dedup_bits = 28;
    int wobble_shift = 2;
    int64_t macro_min_bp = 5000000LL;
    uint64_t max_pairs = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--out-pa5") == 0 && i + 1 < argc) out_pa5 = argv[++i];
        else if (strcmp(argv[i], "--wave-dir") == 0 && i + 1 < argc) wave_dir = argv[++i];
        else if (strcmp(argv[i], "--wave-pairs") == 0 && i + 1 < argc) wave_pairs = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--out-pairs-mq0") == 0 && i + 1 < argc) out_pairs_mq0 = argv[++i];
        else if (strcmp(argv[i], "--out-pairs-mq10") == 0 && i + 1 < argc) out_pairs_mq10 = argv[++i];
        else if (strcmp(argv[i], "--out-contacts") == 0 && i + 1 < argc) out_contacts = argv[++i];
        else if (strcmp(argv[i], "--out-stats") == 0 && i + 1 < argc) out_stats = argv[++i];
        else if (strcmp(argv[i], "--in-state") == 0 && i + 1 < argc) in_state = argv[++i];
        else if (strcmp(argv[i], "--out-state") == 0 && i + 1 < argc) out_state = argv[++i];
        else if (strcmp(argv[i], "--min-mapq") == 0 && i + 1 < argc) min_mapq = atoi(argv[++i]);
        else if (strcmp(argv[i], "--dedup-bits") == 0 && i + 1 < argc) dedup_bits = atoi(argv[++i]);
        else if (strcmp(argv[i], "--wobble-shift") == 0 && i + 1 < argc) wobble_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--macro-min-bp") == 0 && i + 1 < argc) macro_min_bp = atoll(argv[++i]);
        else if (strcmp(argv[i], "--max-pairs") == 0 && i + 1 < argc) max_pairs = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            fprintf(stderr, "Usage: asm_hic_core [--out-pa5 F] [--wave-dir D --wave-pairs N] [--out-pairs-mq0 F] [--out-pairs-mq10 F] [--in-state S] [--out-state S] [--out-contacts TSV] [--out-stats JSON] [--min-mapq 10] [--dedup-bits 28]\n");
            return 0;
        }
    }

    if (wobble_shift < 0) wobble_shift = 0;
    if (wobble_shift > 30) wobble_shift = 30;

    DedupTable dt;
    dedup_init(&dt, dedup_bits);

    if (wave_dir && mkdir(wave_dir, 0775) != 0 && errno != EEXIST) {
        fprintf(stderr, "asm_hic_core: cannot mkdir %s: %s\n", wave_dir, strerror(errno));
        return 2;
    }
    FILE *fp_pa5 = out_pa5 ? (strcmp(out_pa5, "-") == 0 ? stdout : checked_fopen(out_pa5, "w")) : NULL;
    FILE *fp_wave = NULL;
    uint32_t cur_wave_idx = 0;
    FILE *fp_mq0 = out_pairs_mq0 ? checked_fopen(out_pairs_mq0, "w") : NULL;
    FILE *fp_mq10 = out_pairs_mq10 ? checked_fopen(out_pairs_mq10, "w") : NULL;
    FILE *fc = out_contacts ? checked_fopen(out_contacts, "w") : NULL;
    FILE *fs = out_stats ? checked_fopen(out_stats, "w") : NULL;
    int headers_emitted = 0;

    static char inbuf[1 << 20];
    setvbuf(stdin, inbuf, _IOFBF, sizeof(inbuf));
    if (fp_pa5 && fp_pa5 != stdout) setvbuf(fp_pa5, NULL, _IOFBF, 1 << 20);

    ContigTable ct;
    contig_table_init(&ct);
    StreamStats st;
    memset(&st, 0, sizeof(st));
    if (in_state && in_state[0]) {
        load_hic_state(in_state, &st, &ct, &dt);
    }

    char *line = NULL;
    size_t cap = 0;
    ssize_t nread;

    char cur_qname[512];
    size_t cur_qlen = 0;
    BestEndAln r1, r2;
    memset(&r1, 0, sizeof(r1));
    memset(&r2, 0, sizeof(r2));

    while ((nread = getline(&line, &cap, stdin)) > 0) {
        if (line[0] == '@') {
            if (strncmp(line, "@SQ\t", 4) == 0) {
                const char *sn = NULL;
                size_t sn_len = 0;
                int64_t ln = 0;
                const char *p = line + 4;
                while (*p) {
                    const char *tab = strchr(p, '\t');
                    size_t flen = tab ? (size_t)(tab - p) : strlen(p);
                    while (flen > 0 && (p[flen - 1] == '\n' || p[flen - 1] == '\r')) flen--;
                    if (flen > 3 && strncmp(p, "SN:", 3) == 0) {
                        sn = p + 3;
                        sn_len = flen - 3;
                    } else if (flen > 3 && strncmp(p, "LN:", 3) == 0) {
                        ln = strtoll(p + 3, NULL, 10);
                    }
                    if (!tab) break;
                    p = tab + 1;
                }
                if (sn && sn_len > 0) contig_table_add(&ct, sn, sn_len, ln);
            }
            continue;
        }

        if (!headers_emitted) {
            if (fp_mq0) write_pairs_header(fp_mq0, &ct);
            if (fp_mq10) write_pairs_header(fp_mq10, &ct);
            headers_emitted = 1;
        }

        const char *f[6];
        size_t fl[6];
        const char *p = line;
        int nf = 0;
        while (nf < 6) {
            const char *tab = strchr(p, '\t');
            if (!tab) {
                fl[nf] = strlen(p);
                while (fl[nf] > 0 && (p[fl[nf] - 1] == '\n' || p[fl[nf] - 1] == '\r')) fl[nf]--;
                f[nf++] = p;
                break;
            }
            f[nf] = p;
            fl[nf] = (size_t)(tab - p);
            nf++;
            p = tab + 1;
        }
        if (nf < 6) continue;

        size_t qlen = fl[0];
        int mate_hint = 0;
        if (qlen > 2 && f[0][qlen - 2] == '/' && (f[0][qlen - 1] == '1' || f[0][qlen - 1] == '2')) {
            mate_hint = (f[0][qlen - 1] == '1') ? 1 : 2;
            qlen -= 2;
        }
        if (qlen >= sizeof(cur_qname)) qlen = sizeof(cur_qname) - 1;

        if (cur_qlen != qlen || memcmp(cur_qname, f[0], qlen) != 0) {
            if (cur_qlen > 0) {
                flush_group(cur_qname, cur_qlen, &r1, &r2, &ct, &dt,
                            wobble_shift, min_mapq, macro_min_bp, fp_pa5, &fp_wave, wave_dir,
                            wave_pairs, &cur_wave_idx, fp_mq0, fp_mq10, &st);
                if (max_pairs > 0 && st.total_pairs >= max_pairs) {
                    cur_qlen = 0;
                    break;
                }
            }
            memcpy(cur_qname, f[0], qlen);
            cur_qname[qlen] = '\0';
            cur_qlen = qlen;
            memset(&r1, 0, sizeof(r1));
            memset(&r2, 0, sizeof(r2));
        }

        int flag = atoi(f[1]);
        if (flag & (0x4 | 0x100 | 0x200 | 0x400)) continue;
        if (fl[2] == 1 && f[2][0] == '*') continue;

        int32_t cid = contig_table_find(&ct, f[2], fl[2]);
        if (cid < 0) cid = contig_table_add(&ct, f[2], fl[2], 0);

        int64_t pos1 = strtoll(f[3], NULL, 10);
        if (pos1 < 1) pos1 = 1;
        int mapq = atoi(f[4]);
        int is_rev = (flag & 0x10) != 0;
        int32_t q5 = 0;
        int64_t pos5 = pos1;
        parse_cigar_5prime(f[5], fl[5], is_rev, pos1, &q5, &pos5);

        BestEndAln *dst = NULL;
        if (flag & 0x40 || mate_hint == 1) dst = &r1;
        else if (flag & 0x80 || mate_hint == 2) dst = &r2;
        else if (!r1.valid) dst = &r1;
        else dst = &r2;

        if (!dst->valid || q5 < dst->q5 || (q5 == dst->q5 && mapq > dst->mapq)) {
            dst->valid = 1;
            dst->cid = cid;
            dst->pos5 = pos5;
            dst->q5 = q5;
            dst->mapq = mapq;
            dst->is_rev = is_rev;
        }
    }
    if (ferror(stdin)) return 2;

    if (cur_qlen > 0) {
        flush_group(cur_qname, cur_qlen, &r1, &r2, &ct, &dt,
                    wobble_shift, min_mapq, macro_min_bp, fp_pa5, &fp_wave, wave_dir,
                    wave_pairs, &cur_wave_idx, fp_mq0, fp_mq10, &st);
    }

    if (!headers_emitted) {
        if (fp_mq0) write_pairs_header(fp_mq0, &ct);
        if (fp_mq10) write_pairs_header(fp_mq10, &ct);
    }

    if (out_state && out_state[0]) {
        save_hic_state(out_state, &st, &ct, &dt);
    }

    if (fc) {
        if (fprintf(fc, "contig\tlength_bp\tcis_mq0\ttrans_mq0\tcis_mq_pass\ttrans_mq_pass\ttrans_to_macro_pass\ttrans_macro_per_kb\n") < 0) exit(2);
        for (size_t i = 0; i < ct.count; i++) {
            double kb = ct.items[i].length > 0 ? (double)ct.items[i].length / 1000.0 : 1.0;
            if (fprintf(fc, "%s\t%" PRId64 "\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\t%.4f\n",
                        ct.items[i].name, ct.items[i].length,
                        ct.items[i].cis_mq0, ct.items[i].trans_mq0,
                        ct.items[i].cis_mq_pass, ct.items[i].trans_mq_pass,
                        ct.items[i].trans_to_macro_pass,
                        (double)ct.items[i].trans_to_macro_pass / kb) < 0) exit(2);
        }
        checked_fclose(fc, out_contacts);
    }

    if (fs) {
        double dup_rate = st.uu_mq1 > 0 ? (double)st.dup_pairs / (double)st.uu_mq1 : 0.0;
        if (fprintf(fs,
                    "{\n"
                    "  \"total_pairs\": %" PRIu64 ",\n"
                    "  \"unmapped_or_single\": %" PRIu64 ",\n"
                    "  \"low_mapq_uu\": %" PRIu64 ",\n"
                    "  \"uu_mq1\": %" PRIu64 ",\n"
                    "  \"dup_pairs\": %" PRIu64 ",\n"
                    "  \"dup_rate_of_uu\": %.6f,\n"
                    "  \"dedup_mq0_pairs\": %" PRIu64 ",\n"
                    "  \"dedup_pa5_emitted\": %" PRIu64 ",\n"
                    "  \"cis_pass\": %" PRIu64 ",\n"
                    "  \"trans_pass\": %" PRIu64 ",\n"
                    "  \"waves_written\": %u,\n"
                    "  \"min_mapq\": %d,\n"
                    "  \"dedup_nslots\": %zu,\n"
                    "  \"dedup_used\": %zu\n"
                    "}\n",
                    st.total_pairs, st.unmapped_or_single, st.low_mapq_uu, st.uu_mq1,
                    st.dup_pairs, dup_rate, st.dedup_mq0_pairs, st.dedup_pa5_emitted,
                    st.cis_pass, st.trans_pass, cur_wave_idx, min_mapq, dt.nslots, dt.used) < 0) exit(2);
        checked_fclose(fs, out_stats);
    }

    checked_fclose(fp_pa5, out_pa5 ? out_pa5 : "pa5");
    checked_fclose(fp_wave, "wave_pa5");
    checked_fclose(fp_mq0, out_pairs_mq0 ? out_pairs_mq0 : "pairs_mq0");
    checked_fclose(fp_mq10, out_pairs_mq10 ? out_pairs_mq10 : "pairs_mq10");
    free(line);
    free(dt.slots);
    for (size_t i = 0; i < ct.count; i++) free(ct.items[i].name);
    free(ct.items);
    free(ct.ht_idx);
    return 0;
}
