/*
 * chrom_core.c - Streaming 1D chromatin accumulator, PCR deduplicator,
 * Tn5 cutsite / ChIP strand cross-correlation shifter, exact RLE bedGraph
 * generator, local-lambda Poisson narrowPeak/broadPeak caller, TSS enrichment
 * scorer, and consensus-peak x sample count matrix builder (0 B BAMs).
 *
 * Portable C99/OpenMP (-O3 -msse4.2 -mpopcnt), zero external dependencies beyond libc/libm.
 */

#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef M_LN10
#define M_LN10 2.30258509299404568402
#endif
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define CFRAG_MAGIC 0x4346524731563032ULL /* "CFRG1V02" */
#define MAX_FRAG_HIST 2049
#define TSS_FLANK 1000
#define TSS_WIN (2 * TSS_FLANK + 1)

/* Explicit per-span flag bits (no collision with 1-2 bp boundary spans) */
#define SPAN_SE_PENDING 0x1u
#define SPAN_SE_REV     0x2u
#define SPAN_HOLDOUT    0x4u
#define SPAN_PAIR_CONT  0x8u

typedef struct {
    uint32_t start0;
    uint32_t end0;
    uint32_t meta;
} Span32;

typedef struct {
    uint32_t start0;
    uint32_t end0;
    uint32_t depth;
} RleSeg;

typedef struct {
    int32_t cid;
    uint32_t start0;
    uint32_t end0;
    uint32_t summit0;
    double fold_change;
    double neg_log10_p;
    double neg_log10_q;
    int score;
} PeakCall;

typedef struct {
    uint32_t pos0;
    int is_minus;
} TssSite;

typedef struct {
    char *name;
    uint32_t length;
    int is_mt;
    int is_spike;
    Span32 *spans;
    size_t n_spans;
    size_t cap_spans;
    /* Raw 1-bp Tn5/5-prime cuts for TSSE when requested */
    uint32_t *cuts;
    size_t n_cuts;
    size_t cap_cuts;
    /* Strand 5-prime tags for SE ChIP cross-correlation (first 200k tags) */
    uint32_t *plus5;
    size_t n_plus5;
    size_t cap_plus5;
    uint32_t *minus5;
    size_t n_minus5;
    size_t cap_minus5;
    /* Blacklist intervals (sorted, merged) */
    Span32 *bl;
    size_t n_bl;
    size_t cap_bl;
    /* TSS sites */
    TssSite *tss;
    size_t n_tss;
    size_t cap_tss;
} ChromContig;

typedef struct {
    ChromContig *items;
    size_t count;
    size_t cap;
    uint32_t *ht;
    size_t ht_mask;
} ContigSet;

typedef struct {
    uint64_t *slots;
    size_t nslots;
    size_t mask;
    size_t used;
    int enabled;
} DedupSet;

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

static FILE *xopen(const char *path, const char *mode) {
    FILE *fp = fopen(path, mode);
    if (!fp) {
        fprintf(stderr, "chrom_core: cannot open %s (%s): %s\n", path, mode, strerror(errno));
        exit(2);
    }
    return fp;
}

static void xclose(FILE *fp, const char *label) {
    if (!fp) return;
    if (fflush(fp) != 0) {
        fprintf(stderr, "chrom_core: flush failed on %s: %s\n", label, strerror(errno));
        exit(2);
    }
    if (fp != stdin && fp != stdout && fclose(fp) != 0) {
        fprintf(stderr, "chrom_core: close failed on %s: %s\n", label, strerror(errno));
        exit(2);
    }
}

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) {
        fprintf(stderr, "chrom_core: OOM allocating %zu bytes\n", n);
        exit(2);
    }
    return p;
}

static void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n ? n : 1, sz ? sz : 1);
    if (!p) {
        fprintf(stderr, "chrom_core: OOM calloc %zu x %zu bytes\n", n, sz);
        exit(2);
    }
    return p;
}

static void *xrealloc(void *ptr, size_t n) {
    void *p = realloc(ptr, n ? n : 1);
    if (!p) {
        fprintf(stderr, "chrom_core: OOM realloc %zu bytes\n", n);
        exit(2);
    }
    return p;
}

static size_t safe_grow_cap(size_t cur_cap, size_t need, size_t elem_sz) {
    size_t max_elems = SIZE_MAX / (elem_sz ? elem_sz : 1);
    if (need > max_elems) {
        fprintf(stderr, "chrom_core: allocation overflow (%zu * %zu)\n", need, elem_sz);
        exit(2);
    }
    size_t nc = cur_cap ? cur_cap : 1024;
    while (nc < need) {
        if (nc > max_elems / 2) {
            nc = need;
            break;
        }
        nc *= 2;
    }
    return nc;
}

static void dedup_init(DedupSet *ds, int bits) {
    memset(ds, 0, sizeof(*ds));
    if (bits <= 0) return;
    if (bits < 14) bits = 14;
    if (bits > 30) bits = 30;
    ds->nslots = (size_t)1ULL << bits;
    ds->mask = ds->nslots - 1;
    ds->slots = (uint64_t *)xcalloc(ds->nslots, sizeof(uint64_t));
    ds->enabled = 1;
}

static void dedup_free(DedupSet *ds) {
    free(ds->slots);
    memset(ds, 0, sizeof(*ds));
}

static void dedup_grow(DedupSet *ds) {
    size_t nn = ds->nslots * 2;
    uint64_t *ns = (uint64_t *)xcalloc(nn, sizeof(uint64_t));
    size_t nmask = nn - 1;
    for (size_t i = 0; i < ds->nslots; i++) {
        uint64_t fp = ds->slots[i];
        if (fp != 0) {
            size_t s = (size_t)(fp & nmask);
            while (ns[s] != 0) s = (s + 1) & nmask;
            ns[s] = fp;
        }
    }
    free(ds->slots);
    ds->slots = ns;
    ds->nslots = nn;
    ds->mask = nmask;
}

static int dedup_seen_or_add(DedupSet *ds, uint64_t fp) {
    if (!ds->enabled) return 0;
    if (fp == 0) fp = 1;
    size_t s = (size_t)(fp & ds->mask);
    while (ds->slots[s] != 0) {
        if (ds->slots[s] == fp) return 1;
        s = (s + 1) & ds->mask;
    }
    if ((ds->used + 1) * 10 >= ds->nslots * 7) {
        dedup_grow(ds);
        s = (size_t)(fp & ds->mask);
        while (ds->slots[s] != 0) s = (s + 1) & ds->mask;
    }
    ds->slots[s] = fp;
    ds->used++;
    return 0;
}

static int is_organelle_contig(const char *name) {
    if (strcasecmp(name, "chrM") == 0 || strcasecmp(name, "MT") == 0 ||
        strcasecmp(name, "chrMT") == 0 || strcasecmp(name, "M") == 0 ||
        strcasecmp(name, "chrC") == 0 || strcasecmp(name, "Pt") == 0 ||
        strcasecmp(name, "Pltd") == 0 || strcasecmp(name, "NC_012920.1") == 0) {
        return 1;
    }
    return 0;
}

static int matches_spike_prefix(const char *name, const char *spike_prefixes) {
    if (!spike_prefixes || !spike_prefixes[0]) return 0;
    const char *p = spike_prefixes;
    while (*p) {
        const char *comma = strchr(p, ',');
        size_t l = comma ? (size_t)(comma - p) : strlen(p);
        if (l > 0 && strncasecmp(name, p, l) == 0) return 1;
        if (!comma) break;
        p = comma + 1;
    }
    return 0;
}

static void contig_set_init(ContigSet *cs) {
    memset(cs, 0, sizeof(*cs));
    cs->ht_mask = (1u << 14) - 1u;
    cs->ht = (uint32_t *)xcalloc(cs->ht_mask + 1, sizeof(uint32_t));
}

static void contig_set_free(ContigSet *cs) {
    for (size_t i = 0; i < cs->count; i++) {
        free(cs->items[i].name);
        free(cs->items[i].spans);
        free(cs->items[i].cuts);
        free(cs->items[i].plus5);
        free(cs->items[i].minus5);
        free(cs->items[i].bl);
        free(cs->items[i].tss);
    }
    free(cs->items);
    free(cs->ht);
    memset(cs, 0, sizeof(*cs));
}

static void contig_set_rehash(ContigSet *cs, size_t npow2) {
    uint32_t *nht = (uint32_t *)xcalloc(npow2, sizeof(uint32_t));
    size_t mask = npow2 - 1;
    for (size_t i = 0; i < cs->count; i++) {
        uint64_t h = fnv1a64(cs->items[i].name, strlen(cs->items[i].name));
        size_t s = (size_t)(h & mask);
        while (nht[s] != 0) s = (s + 1) & mask;
        nht[s] = (uint32_t)(i + 1);
    }
    free(cs->ht);
    cs->ht = nht;
    cs->ht_mask = mask;
}

static int32_t contig_set_add(ContigSet *cs, const char *name, size_t nlen, uint32_t length, const char *spike_prefixes) {
    if ((cs->count + 1) * 2 >= (cs->ht_mask + 1)) {
        contig_set_rehash(cs, (cs->ht_mask + 1) * 2);
    }
    uint64_t h = fnv1a64(name, nlen);
    size_t s = (size_t)(h & cs->ht_mask);
    while (cs->ht[s] != 0) {
        uint32_t idx = cs->ht[s] - 1;
        if (strlen(cs->items[idx].name) == nlen && memcmp(cs->items[idx].name, name, nlen) == 0) {
            if (length > cs->items[idx].length) cs->items[idx].length = length;
            return (int32_t)idx;
        }
        s = (s + 1) & cs->ht_mask;
    }
    if (cs->count == cs->cap) {
        cs->cap = safe_grow_cap(cs->cap, cs->count + 1, sizeof(ChromContig));
        cs->items = (ChromContig *)xrealloc(cs->items, cs->cap * sizeof(ChromContig));
    }
    char *dup = (char *)xmalloc(nlen + 1);
    if (nlen > 0) memcpy(dup, name, nlen);
    dup[nlen] = '\0';
    int32_t idx = (int32_t)cs->count++;
    memset(&cs->items[idx], 0, sizeof(ChromContig));
    cs->items[idx].name = dup;
    cs->items[idx].length = length;
    cs->items[idx].is_mt = is_organelle_contig(dup);
    cs->items[idx].is_spike = matches_spike_prefix(dup, spike_prefixes);
    cs->ht[s] = (uint32_t)(idx + 1);
    return idx;
}

static int32_t contig_set_find(const ContigSet *cs, const char *name, size_t nlen) {
    uint64_t h = fnv1a64(name, nlen);
    size_t s = (size_t)(h & cs->ht_mask);
    while (cs->ht[s] != 0) {
        uint32_t idx = cs->ht[s] - 1;
        if (strlen(cs->items[idx].name) == nlen && memcmp(cs->items[idx].name, name, nlen) == 0) {
            return (int32_t)idx;
        }
        s = (s + 1) & cs->ht_mask;
    }
    return -1;
}

static void push_span_meta(ChromContig *c, uint32_t s0, uint32_t e0, uint32_t meta) {
    if (e0 <= s0) return;
    if (c->n_spans == c->cap_spans) {
        c->cap_spans = safe_grow_cap(c->cap_spans, c->n_spans + 1, sizeof(Span32));
        c->spans = (Span32 *)xrealloc(c->spans, c->cap_spans * sizeof(Span32));
    }
    c->spans[c->n_spans].start0 = s0;
    c->spans[c->n_spans].end0 = e0;
    c->spans[c->n_spans].meta = meta;
    c->n_spans++;
}

static void push_u32(uint32_t **arr, size_t *n, size_t *cap, uint32_t val) {
    if (*n == *cap) {
        *cap = safe_grow_cap(*cap, *n + 1, sizeof(uint32_t));
        *arr = (uint32_t *)xrealloc(*arr, (*cap) * sizeof(uint32_t));
    }
    (*arr)[(*n)++] = val;
}

static int cmp_span32(const void *a, const void *b) {
    const Span32 *sa = (const Span32 *)a;
    const Span32 *sb = (const Span32 *)b;
    if (sa->start0 != sb->start0) return (sa->start0 < sb->start0) ? -1 : 1;
    if (sa->end0 != sb->end0) return (sa->end0 < sb->end0) ? -1 : 1;
    return 0;
}

static int cmp_u32(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a;
    uint32_t y = *(const uint32_t *)b;
    return (x < y) ? -1 : (x > y ? 1 : 0);
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a;
    uint64_t y = *(const uint64_t *)b;
    return (x < y) ? -1 : (x > y ? 1 : 0);
}

static void load_blacklist_bed(ContigSet *cs, const char *bed_path, const char *spike_prefixes) {
    if (!bed_path || !bed_path[0]) return;
    FILE *fp = xopen(bed_path, "r");
    char *line = NULL;
    size_t cap = 0;
    ssize_t nr;
    while ((nr = getline(&line, &cap, fp)) > 0) {
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r' ||
            strncmp(line, "track", 5) == 0 || strncmp(line, "browser", 7) == 0) continue;
        char *tab1 = strchr(line, '\t');
        if (!tab1) continue;
        char *tab2 = strchr(tab1 + 1, '\t');
        if (!tab2) continue;
        int64_t s0 = strtoll(tab1 + 1, NULL, 10);
        int64_t e0 = strtoll(tab2 + 1, NULL, 10);
        if (s0 < 0) s0 = 0;
        if (e0 > (int64_t)UINT32_MAX) e0 = (int64_t)UINT32_MAX;
        if (e0 <= s0) continue;
        int32_t cid = contig_set_add(cs, line, (size_t)(tab1 - line), 0, spike_prefixes);
        ChromContig *c = &cs->items[cid];
        if (c->n_bl == c->cap_bl) {
            c->cap_bl = safe_grow_cap(c->cap_bl, c->n_bl + 1, sizeof(Span32));
            c->bl = (Span32 *)xrealloc(c->bl, c->cap_bl * sizeof(Span32));
        }
        c->bl[c->n_bl].start0 = (uint32_t)s0;
        c->bl[c->n_bl].end0 = (uint32_t)e0;
        c->bl[c->n_bl].meta = 0;
        c->n_bl++;
    }
    free(line);
    fclose(fp);
    for (size_t i = 0; i < cs->count; i++) {
        ChromContig *c = &cs->items[i];
        if (c->n_bl > 1) {
            qsort(c->bl, c->n_bl, sizeof(Span32), cmp_span32);
            size_t w = 0;
            for (size_t j = 1; j < c->n_bl; j++) {
                if (c->bl[j].start0 <= c->bl[w].end0) {
                    if (c->bl[j].end0 > c->bl[w].end0) c->bl[w].end0 = c->bl[j].end0;
                } else {
                    c->bl[++w] = c->bl[j];
                }
            }
            c->n_bl = w + 1;
        }
    }
}

/* Overlap check against sorted + merged (strictly monotonic start0 & end0) spans */
static int overlaps_merged_spans(const Span32 *arr, size_t n, uint32_t s0, uint32_t e0) {
    if (n == 0 || e0 <= s0) return 0;
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (arr[mid].end0 <= s0) lo = mid + 1;
        else hi = mid;
    }
    return (lo < n && arr[lo].start0 < e0) ? 1 : 0;
}

static void load_tss_bed(ContigSet *cs, const char *bed_path, const char *spike_prefixes) {
    if (!bed_path || !bed_path[0]) return;
    FILE *fp = xopen(bed_path, "r");
    char *line = NULL;
    size_t cap = 0;
    ssize_t nr;
    while ((nr = getline(&line, &cap, fp)) > 0) {
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
        char *f[7];
        int nf = 0;
        char *p = line;
        while (nf < 6) {
            char *tab = strchr(p, '\t');
            f[nf++] = p;
            if (!tab) break;
            *tab = '\0';
            p = tab + 1;
        }
        if (nf < 3) continue;
        int64_t s0 = strtoll(f[1], NULL, 10);
        if (s0 < 0 || s0 > (int64_t)UINT32_MAX) continue;
        int is_minus = (nf >= 6 && f[5][0] == '-') ? 1 : 0;
        int32_t cid = contig_set_add(cs, f[0], strlen(f[0]), 0, spike_prefixes);
        ChromContig *c = &cs->items[cid];
        if (c->n_tss == c->cap_tss) {
            c->cap_tss = safe_grow_cap(c->cap_tss, c->n_tss + 1, sizeof(TssSite));
            c->tss = (TssSite *)xrealloc(c->tss, c->cap_tss * sizeof(TssSite));
        }
        c->tss[c->n_tss].pos0 = (uint32_t)s0;
        c->tss[c->n_tss].is_minus = is_minus;
        c->n_tss++;
    }
    free(line);
    fclose(fp);
}

static int64_t cigar_ref_len(const char *cig, size_t clen) {
    if (clen == 0 || (clen == 1 && cig[0] == '*')) return 0;
    int64_t num = 0;
    int64_t rlen = 0;
    for (size_t i = 0; i < clen; i++) {
        unsigned char c = (unsigned char)cig[i];
        if (c >= '0' && c <= '9') {
            num = num * 10 + (c - '0');
        } else {
            if (c == 'M' || c == '=' || c == 'X' || c == 'D' || c == 'N') {
                rlen += num;
            }
            num = 0;
        }
    }
    return rlen;
}

typedef struct {
    int valid;
    int32_t cid;
    int64_t start0;
    int64_t end0;
    int mapq;
    int is_rev;
} MateAln;

typedef struct {
    uint64_t raw_records;
    uint64_t mapped_primary_records;
    uint64_t mt_records;
    uint64_t blacklist_dropped;
    uint64_t spike_raw_fragments;
    uint64_t spike_dedup_fragments;
    uint64_t primary_raw_fragments;
    uint64_t dup_fragments;
    uint64_t dedup_fragments;
    uint64_t discovery_fragments;
    uint64_t holdout_fragments;
    uint64_t emitted_spans;
    uint64_t discovery_spans;
    uint64_t holdout_spans;
    uint64_t frag_hist[MAX_FRAG_HIST];
} SampleStats;

static void write_dedup_fingerprints(FILE *fp, const DedupSet *ds, const char *path) {
    uint64_t n = (ds && ds->enabled) ? (uint64_t)ds->used : 0ULL;
    if (fwrite(&n, sizeof(n), 1, fp) != 1) {
        fprintf(stderr, "chrom_core: write error in %s\n", path);
        exit(2);
    }
    if (n > 0) {
        uint64_t written = 0;
        for (size_t s = 0; s < ds->nslots; s++) {
            if (ds->slots[s] != 0) {
                if (fwrite(&ds->slots[s], sizeof(uint64_t), 1, fp) != 1) exit(2);
                written++;
            }
        }
        if (written != n) exit(2);
    }
}

static void read_dedup_fingerprints(FILE *fp, DedupSet *ds, const char *path) {
    uint64_t n = 0;
    if (fread(&n, sizeof(n), 1, fp) != 1) {
        fprintf(stderr, "chrom_core: truncated dedup table in %s\n", path);
        exit(2);
    }
    for (uint64_t k = 0; k < n; k++) {
        uint64_t hv = 0;
        if (fread(&hv, sizeof(hv), 1, fp) != 1) exit(2);
        if (ds && ds->enabled) dedup_seen_or_add(ds, hv);
    }
}

/* Write / read compact binary .cfrag snapshot (v2: preserves flags, cuts, SE tags, and dedup sets) */
static void save_cfrag(
    const char *path,
    const ContigSet *cs,
    const SampleStats *st,
    int estimated_d,
    double tsse,
    const DedupSet *ds,
    const DedupSet *spike_ds
) {
    FILE *fp = xopen(path, "wb");
    uint64_t magic = CFRAG_MAGIC;
    uint32_t n_ctg = (uint32_t)cs->count;
    if (fwrite(&magic, sizeof(magic), 1, fp) != 1 ||
        fwrite(&n_ctg, sizeof(n_ctg), 1, fp) != 1 ||
        fwrite(&estimated_d, sizeof(estimated_d), 1, fp) != 1 ||
        fwrite(&tsse, sizeof(tsse), 1, fp) != 1 ||
        fwrite(st, sizeof(*st), 1, fp) != 1) {
        fprintf(stderr, "chrom_core: write error in %s\n", path);
        exit(2);
    }
    for (size_t i = 0; i < cs->count; i++) {
        const ChromContig *c = &cs->items[i];
        uint32_t nlen = (uint32_t)strlen(c->name);
        uint64_t nsp = (uint64_t)c->n_spans;
        uint64_t ncuts = (uint64_t)c->n_cuts;
        uint64_t np5 = (uint64_t)c->n_plus5;
        uint64_t nm5 = (uint64_t)c->n_minus5;
        if (fwrite(&nlen, sizeof(nlen), 1, fp) != 1 ||
            (nlen > 0 && fwrite(c->name, 1, nlen, fp) != nlen) ||
            fwrite(&c->length, sizeof(c->length), 1, fp) != 1 ||
            fwrite(&c->is_mt, sizeof(c->is_mt), 1, fp) != 1 ||
            fwrite(&c->is_spike, sizeof(c->is_spike), 1, fp) != 1 ||
            fwrite(&nsp, sizeof(nsp), 1, fp) != 1 ||
            fwrite(&ncuts, sizeof(ncuts), 1, fp) != 1 ||
            fwrite(&np5, sizeof(np5), 1, fp) != 1 ||
            fwrite(&nm5, sizeof(nm5), 1, fp) != 1) {
            fprintf(stderr, "chrom_core: contig write error in %s\n", path);
            exit(2);
        }
        if (nsp > 0 && fwrite(c->spans, sizeof(Span32), c->n_spans, fp) != c->n_spans) exit(2);
        if (ncuts > 0 && fwrite(c->cuts, sizeof(uint32_t), c->n_cuts, fp) != c->n_cuts) exit(2);
        if (np5 > 0 && fwrite(c->plus5, sizeof(uint32_t), c->n_plus5, fp) != c->n_plus5) exit(2);
        if (nm5 > 0 && fwrite(c->minus5, sizeof(uint32_t), c->n_minus5, fp) != c->n_minus5) exit(2);
    }
    write_dedup_fingerprints(fp, ds, path);
    write_dedup_fingerprints(fp, spike_ds, path);
    xclose(fp, path);
}

static void load_cfrag_into(
    const char *path,
    ContigSet *cs,
    SampleStats *st_accum,
    DedupSet *ds,
    DedupSet *spike_ds,
    int *out_est_d,
    double *out_tsse,
    const char *spike_prefixes
) {
    FILE *fp = xopen(path, "rb");
    uint64_t magic = 0;
    uint32_t n_ctg = 0;
    int est_d = 200;
    double tsse = 0.0;
    SampleStats st_in;
    if (fread(&magic, sizeof(magic), 1, fp) != 1 || magic != CFRAG_MAGIC ||
        fread(&n_ctg, sizeof(n_ctg), 1, fp) != 1 ||
        fread(&est_d, sizeof(est_d), 1, fp) != 1 ||
        fread(&tsse, sizeof(tsse), 1, fp) != 1 ||
        fread(&st_in, sizeof(st_in), 1, fp) != 1) {
        fprintf(stderr, "chrom_core: invalid or corrupt cfrag %s\n", path);
        exit(2);
    }
    if (out_est_d) *out_est_d = est_d;
    if (out_tsse) *out_tsse = tsse;
    if (st_accum) {
        st_accum->raw_records += st_in.raw_records;
        st_accum->mapped_primary_records += st_in.mapped_primary_records;
        st_accum->mt_records += st_in.mt_records;
        st_accum->blacklist_dropped += st_in.blacklist_dropped;
        st_accum->spike_raw_fragments += st_in.spike_raw_fragments;
        st_accum->spike_dedup_fragments += st_in.spike_dedup_fragments;
        st_accum->primary_raw_fragments += st_in.primary_raw_fragments;
        st_accum->dup_fragments += st_in.dup_fragments;
        st_accum->dedup_fragments += st_in.dedup_fragments;
        st_accum->discovery_fragments += st_in.discovery_fragments;
        st_accum->holdout_fragments += st_in.holdout_fragments;
        st_accum->emitted_spans += st_in.emitted_spans;
        st_accum->discovery_spans += st_in.discovery_spans;
        st_accum->holdout_spans += st_in.holdout_spans;
        for (int k = 0; k < MAX_FRAG_HIST; k++) st_accum->frag_hist[k] += st_in.frag_hist[k];
    }

    size_t max_sp = SIZE_MAX / sizeof(Span32);
    size_t max_u32 = SIZE_MAX / sizeof(uint32_t);

    for (uint32_t i = 0; i < n_ctg; i++) {
        uint32_t nlen = 0;
        uint32_t length = 0;
        int is_mt = 0, is_spike = 0;
        uint64_t nsp = 0, ncuts = 0, np5 = 0, nm5 = 0;
        if (fread(&nlen, sizeof(nlen), 1, fp) != 1 || nlen > 4096) exit(2);
        char *nbuf = (char *)xmalloc((size_t)nlen + 1);
        if (nlen > 0 && fread(nbuf, 1, nlen, fp) != nlen) exit(2);
        nbuf[nlen] = '\0';
        if (fread(&length, sizeof(length), 1, fp) != 1 ||
            fread(&is_mt, sizeof(is_mt), 1, fp) != 1 ||
            fread(&is_spike, sizeof(is_spike), 1, fp) != 1 ||
            fread(&nsp, sizeof(nsp), 1, fp) != 1 ||
            fread(&ncuts, sizeof(ncuts), 1, fp) != 1 ||
            fread(&np5, sizeof(np5), 1, fp) != 1 ||
            fread(&nm5, sizeof(nm5), 1, fp) != 1) exit(2);

        if (nsp > (uint64_t)max_sp || ncuts > (uint64_t)max_u32 || np5 > (uint64_t)max_u32 || nm5 > (uint64_t)max_u32) {
            fprintf(stderr, "chrom_core: cfrag array count overflow in %s\n", path);
            exit(2);
        }

        int32_t cid = contig_set_add(cs, nbuf, nlen, length, spike_prefixes);
        free(nbuf);
        ChromContig *c = &cs->items[cid];
        if (is_mt) c->is_mt = 1;
        if (is_spike) c->is_spike = 1;

        if (nsp > 0) {
            if ((size_t)nsp > max_sp - c->n_spans) exit(2);
            size_t need = c->n_spans + (size_t)nsp;
            if (need > c->cap_spans) {
                c->cap_spans = safe_grow_cap(c->cap_spans, need, sizeof(Span32));
                c->spans = (Span32 *)xrealloc(c->spans, c->cap_spans * sizeof(Span32));
            }
            if (fread(c->spans + c->n_spans, sizeof(Span32), (size_t)nsp, fp) != (size_t)nsp) exit(2);
            /* First span of a newly concatenated replicate cannot continue a previous file's pair */
            c->spans[c->n_spans].meta &= ~SPAN_PAIR_CONT;
            c->n_spans += (size_t)nsp;
        }
        if (ncuts > 0) {
            if ((size_t)ncuts > max_u32 - c->n_cuts) exit(2);
            size_t need = c->n_cuts + (size_t)ncuts;
            if (need > c->cap_cuts) {
                c->cap_cuts = safe_grow_cap(c->cap_cuts, need, sizeof(uint32_t));
                c->cuts = (uint32_t *)xrealloc(c->cuts, c->cap_cuts * sizeof(uint32_t));
            }
            if (fread(c->cuts + c->n_cuts, sizeof(uint32_t), (size_t)ncuts, fp) != (size_t)ncuts) exit(2);
            c->n_cuts += (size_t)ncuts;
        }
        if (np5 > 0) {
            if ((size_t)np5 > max_u32 - c->n_plus5) exit(2);
            size_t need = c->n_plus5 + (size_t)np5;
            if (need > c->cap_plus5) {
                c->cap_plus5 = safe_grow_cap(c->cap_plus5, need, sizeof(uint32_t));
                c->plus5 = (uint32_t *)xrealloc(c->plus5, c->cap_plus5 * sizeof(uint32_t));
            }
            if (fread(c->plus5 + c->n_plus5, sizeof(uint32_t), (size_t)np5, fp) != (size_t)np5) exit(2);
            c->n_plus5 += (size_t)np5;
        }
        if (nm5 > 0) {
            if ((size_t)nm5 > max_u32 - c->n_minus5) exit(2);
            size_t need = c->n_minus5 + (size_t)nm5;
            if (need > c->cap_minus5) {
                c->cap_minus5 = safe_grow_cap(c->cap_minus5, need, sizeof(uint32_t));
                c->minus5 = (uint32_t *)xrealloc(c->minus5, c->cap_minus5 * sizeof(uint32_t));
            }
            if (fread(c->minus5 + c->n_minus5, sizeof(uint32_t), (size_t)nm5, fp) != (size_t)nm5) exit(2);
            c->n_minus5 += (size_t)nm5;
        }
    }
    read_dedup_fingerprints(fp, ds, path);
    read_dedup_fingerprints(fp, spike_ds, path);
    fclose(fp);
}

/* Estimate SE ChIP fragment length d via +/- strand 10-bp binned cross-correlation */
static int estimate_se_extsize(const ContigSet *cs) {
    const int bin_bp = 10;
    const int min_lag = 5;   /* 50 bp */
    const int max_lag = 45;  /* 450 bp */
    double lag_corr[46];
    memset(lag_corr, 0, sizeof(lag_corr));
    size_t total_tags = 0;

    for (size_t i = 0; i < cs->count; i++) {
        const ChromContig *c = &cs->items[i];
        if (c->is_mt || c->is_spike || c->n_plus5 < 50 || c->n_minus5 < 50 || c->length < 2000) continue;
        total_tags += c->n_plus5 + c->n_minus5;
        uint32_t *p = (uint32_t *)xmalloc(c->n_plus5 * sizeof(uint32_t));
        uint32_t *m = (uint32_t *)xmalloc(c->n_minus5 * sizeof(uint32_t));
        memcpy(p, c->plus5, c->n_plus5 * sizeof(uint32_t));
        memcpy(m, c->minus5, c->n_minus5 * sizeof(uint32_t));
        qsort(p, c->n_plus5, sizeof(uint32_t), cmp_u32);
        qsort(m, c->n_minus5, sizeof(uint32_t), cmp_u32);

        uint32_t *pb_idx = (uint32_t *)xmalloc(c->n_plus5 * sizeof(uint32_t));
        uint32_t *pb_cnt = (uint32_t *)xmalloc(c->n_plus5 * sizeof(uint32_t));
        size_t npb = 0;
        for (size_t k = 0; k < c->n_plus5; k++) {
            uint32_t b = p[k] / (uint32_t)bin_bp;
            if (npb > 0 && pb_idx[npb - 1] == b) pb_cnt[npb - 1]++;
            else { pb_idx[npb] = b; pb_cnt[npb] = 1; npb++; }
        }
        uint32_t *mb_idx = (uint32_t *)xmalloc(c->n_minus5 * sizeof(uint32_t));
        uint32_t *mb_cnt = (uint32_t *)xmalloc(c->n_minus5 * sizeof(uint32_t));
        size_t nmb = 0;
        for (size_t k = 0; k < c->n_minus5; k++) {
            uint32_t b = m[k] / (uint32_t)bin_bp;
            if (nmb > 0 && mb_idx[nmb - 1] == b) mb_cnt[nmb - 1]++;
            else { mb_idx[nmb] = b; mb_cnt[nmb] = 1; nmb++; }
        }

        for (int lag = min_lag; lag <= max_lag; lag++) {
            size_t ip = 0, im = 0;
            uint64_t dot = 0;
            while (ip < npb && im < nmb) {
                uint64_t target = (uint64_t)pb_idx[ip] + (uint64_t)lag;
                if (target == (uint64_t)mb_idx[im]) {
                    dot += (uint64_t)pb_cnt[ip] * (uint64_t)mb_cnt[im];
                    ip++;
                    im++;
                } else if (target < (uint64_t)mb_idx[im]) {
                    ip++;
                } else {
                    im++;
                }
            }
            lag_corr[lag] += (double)dot;
        }

        free(p); free(m);
        free(pb_idx); free(pb_cnt);
        free(mb_idx); free(mb_cnt);
    }

    if (total_tags < 500) return 200;
    int best_lag = 20;
    double best_val = -1.0;
    for (int lag = 8; lag <= max_lag; lag++) {
        double sm = 0.25 * lag_corr[lag - 1] + 0.50 * lag_corr[lag] +
                    0.25 * (lag < max_lag ? lag_corr[lag + 1] : lag_corr[lag]);
        if (sm > best_val) {
            best_val = sm;
            best_lag = lag;
        }
    }
    return (best_val > 0.0) ? (best_lag * bin_bp) : 200;
}

static double compute_tss_enrichment(ContigSet *cs) {
    double profile[TSS_WIN];
    memset(profile, 0, sizeof(profile));
    size_t n_sites = 0;
    for (size_t i = 0; i < cs->count; i++) {
        ChromContig *c = &cs->items[i];
        if (c->is_mt || c->is_spike || c->n_tss == 0 || c->n_cuts == 0) continue;
        if (c->n_cuts > 1) qsort(c->cuts, c->n_cuts, sizeof(uint32_t), cmp_u32);
        for (size_t t = 0; t < c->n_tss; t++) {
            int64_t center = (int64_t)c->tss[t].pos0;
            if (center < TSS_FLANK || (c->length > 0 && center + TSS_FLANK >= (int64_t)c->length)) continue;
            uint32_t win_lo = (uint32_t)(center - TSS_FLANK);
            uint32_t win_hi = (uint32_t)(center + TSS_FLANK);
            size_t lo = 0, hi = c->n_cuts;
            while (lo < hi) {
                size_t mid = lo + (hi - lo) / 2;
                if (c->cuts[mid] < win_lo) lo = mid + 1;
                else hi = mid;
            }
            n_sites++;
            for (size_t k = lo; k < c->n_cuts && c->cuts[k] <= win_hi; k++) {
                int64_t rel = (int64_t)c->cuts[k] - center;
                if (c->tss[t].is_minus) rel = -rel;
                int idx = (int)(rel + TSS_FLANK);
                if (idx >= 0 && idx < TSS_WIN) profile[idx] += 1.0;
            }
        }
    }
    if (n_sites == 0) return 0.0;
    double flank_sum = 0.0;
    for (int i = 0; i < 100; i++) {
        flank_sum += profile[i] + profile[TSS_WIN - 1 - i];
    }
    double flank_mean = flank_sum / 200.0;
    /* Scale minimum flank floor proportionally to n_sites so sparse mammalian GTFs never blow up */
    double min_flank = 1e-4 * (double)n_sites;
    if (min_flank < 0.05) min_flank = 0.05;
    if (flank_mean < min_flank) flank_mean = min_flank;

    double best_smooth = 0.0;
    for (int i = 25; i < TSS_WIN - 25; i++) {
        double s = 0.0;
        for (int w = -25; w <= 25; w++) s += profile[i + w];
        double avg = (s / 51.0) / flank_mean;
        if (avg > best_smooth) best_smooth = avg;
    }
    return best_smooth;
}

/* Convert unsorted Span32 intervals on one contig into exact sorted RLE step segments (shrunk via xrealloc) */
static size_t build_contig_rle(const Span32 *spans, size_t n_spans, uint32_t ctg_len, int exclude_holdout, RleSeg **out_rle) {
    *out_rle = NULL;
    if (n_spans == 0) return 0;
    size_t nev = 0;
    if (n_spans > (SIZE_MAX / sizeof(uint64_t)) / 2) exit(2);
    uint64_t *ev = (uint64_t *)xmalloc(2 * n_spans * sizeof(uint64_t));
    for (size_t i = 0; i < n_spans; i++) {
        if (exclude_holdout && (spans[i].meta & SPAN_HOLDOUT)) continue;
        uint32_t s = spans[i].start0;
        uint32_t e = spans[i].end0;
        if (ctg_len > 0 && e > ctg_len) e = ctg_len;
        if (e <= s) continue;
        ev[nev++] = ((uint64_t)s << 1) | 0ULL;
        ev[nev++] = ((uint64_t)e << 1) | 1ULL;
    }
    if (nev == 0) {
        free(ev);
        return 0;
    }
    qsort(ev, nev, sizeof(uint64_t), cmp_u64);

    RleSeg *rle = (RleSeg *)xmalloc((nev + 1) * sizeof(RleSeg));
    size_t nrle = 0;
    int64_t cur_depth = 0;
    uint32_t prev_pos = (uint32_t)(ev[0] >> 1);
    size_t i = 0;
    while (i < nev) {
        uint32_t pos = (uint32_t)(ev[i] >> 1);
        if (pos > prev_pos && cur_depth > 0) {
            if (nrle > 0 && rle[nrle - 1].end0 == prev_pos && rle[nrle - 1].depth == (uint32_t)cur_depth) {
                rle[nrle - 1].end0 = pos;
            } else {
                rle[nrle].start0 = prev_pos;
                rle[nrle].end0 = pos;
                rle[nrle].depth = (uint32_t)cur_depth;
                nrle++;
            }
        }
        while (i < nev && (uint32_t)(ev[i] >> 1) == pos) {
            if (ev[i] & 1ULL) cur_depth--;
            else cur_depth++;
            i++;
        }
        prev_pos = pos;
    }
    free(ev);
    if (nrle == 0) {
        free(rle);
        return 0;
    }
    if (nrle < nev + 1) {
        rle = (RleSeg *)xrealloc(rle, nrle * sizeof(RleSeg));
    }
    *out_rle = rle;
    return nrle;
}

static double sum_spans_area(const Span32 *spans, size_t n_spans, uint32_t ctg_len, int exclude_holdout) {
    double tot = 0.0;
    for (size_t i = 0; i < n_spans; i++) {
        if (exclude_holdout && (spans[i].meta & SPAN_HOLDOUT)) continue;
        uint32_t s = spans[i].start0;
        uint32_t e = spans[i].end0;
        if (ctg_len > 0 && e > ctg_len) e = ctg_len;
        if (e > s) tot += (double)(e - s);
    }
    return tot;
}

/* Exact integral of RLE pileup over [win_s, win_e) using prefix-sum + binary search */
static double rle_window_area(const RleSeg *rle, const double *pref, size_t n, int64_t win_s, int64_t win_e) {
    if (n == 0 || win_e <= win_s) return 0.0;
    uint32_t ws = (win_s < 0) ? 0u : (win_s > (int64_t)UINT32_MAX ? UINT32_MAX : (uint32_t)win_s);
    uint32_t we = (win_e > (int64_t)UINT32_MAX) ? UINT32_MAX : (uint32_t)win_e;
    if (we <= ws || we <= rle[0].start0 || ws >= rle[n - 1].end0) return 0.0;

    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (rle[mid].end0 <= ws) lo = mid + 1;
        else hi = mid;
    }
    size_t idx_l = lo;

    lo = idx_l;
    hi = n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (rle[mid].start0 < we) lo = mid + 1;
        else hi = mid;
    }
    if (lo <= idx_l) return 0.0;
    size_t idx_r = lo - 1;

    if (idx_l == idx_r) {
        uint32_t a = (ws > rle[idx_l].start0) ? ws : rle[idx_l].start0;
        uint32_t b = (we < rle[idx_l].end0) ? we : rle[idx_l].end0;
        return (b > a) ? (double)(b - a) * (double)rle[idx_l].depth : 0.0;
    }

    double area = 0.0;
    uint32_t a0 = (ws > rle[idx_l].start0) ? ws : rle[idx_l].start0;
    area += (double)(rle[idx_l].end0 - a0) * (double)rle[idx_l].depth;
    if (idx_r > idx_l + 1) {
        area += pref[idx_r] - pref[idx_l + 1];
    }
    uint32_t b1 = (we < rle[idx_r].end0) ? we : rle[idx_r].end0;
    area += (double)(b1 - rle[idx_r].start0) * (double)rle[idx_r].depth;
    return area;
}

/* Exact -log10(P(Poisson(lam) > k_obs)) = -log10(P(Poisson(lam) >= k_obs + 1)) across all lam regimes */
static double poisson_neg_log10_sf(uint32_t k_obs, double lam) {
    if (k_obs == 0 || lam <= 0.0) return 0.0;
    uint64_t k_in = (uint64_t)k_obs + 1ULL;
    double k = (double)k_in;
    if (k <= lam) {
        if (lam > 50.0) {
            double kc = k - 0.5;
            double d2 = (kc > 0.0) ? 2.0 * (kc * log1p((kc - lam) / lam) - (kc - lam)) : 2.0 * lam;
            double w = -sqrt(d2 > 0.0 ? d2 : 0.0);
            double p = 0.5 * erfc(w / 1.4142135623730951);
            if (p >= 1.0) return 0.0;
            if (p < 1e-300) p = 1e-300;
            return -log10(p);
        }
        double term = exp(-lam);
        double cdf_lt_k = term;
        for (uint64_t j = 1; j < k_in; j++) {
            term *= lam / (double)j;
            cdf_lt_k += term;
        }
        double sf = 1.0 - cdf_lt_k;
        if (sf <= 1e-300) sf = 1e-300;
        if (sf >= 1.0) return 0.0;
        return -log10(sf);
    }

    /* k > lam: exact positive-term series when lam <= 1e6 (~9*sqrt(lam) <= 9000 terms < 32768) */
    if (lam <= 1.0e6) {
        double log_pmf = k * log(lam) - lam - lgamma(k + 1.0);
        double sum = 1.0;
        double term = 1.0;
        int converged = 0;
        for (int m = 1; m <= 32768; m++) {
            term *= lam / (k + (double)m);
            sum += term;
            if (term < sum * 1e-15) {
                converged = 1;
                break;
            }
        }
        if (converged) {
            double log_sf = log_pmf + log(sum);
            if (log_sf >= 0.0) return 0.0;
            return -log_sf / M_LN10;
        }
    }

    /* Continuity-corrected Poisson deviance saddlepoint tail for ultra-large lam (>1e6) */
    double kc = k - 0.5;
    double d2 = 2.0 * (kc * log1p((kc - lam) / lam) - (kc - lam));
    if (d2 <= 0.0) return 0.0;
    double x = sqrt(0.5 * d2);
    double log_sf;
    if (x < 25.0) {
        double sf = 0.5 * erfc(x);
        if (sf <= 0.0) sf = 1e-300;
        log_sf = log(sf);
    } else {
        double inv2 = 1.0 / (2.0 * x * x);
        double corr = 1.0 - inv2 * (1.0 - 3.0 * inv2 * (1.0 - 5.0 * inv2));
        if (corr < 0.5) corr = 0.5;
        log_sf = -x * x - 0.5 * log(M_PI) - log(2.0 * x) + log(corr);
    }
    if (log_sf >= 0.0) return 0.0;
    return -log_sf / M_LN10;
}

typedef struct {
    double neg_log10_p;
    double neg_log10_q;
    double lam;
    uint64_t bp;
    size_t ctg_idx;
    size_t rle_idx;
} ScoredRun;

static int cmp_scored_p_desc(const void *a, const void *b) {
    const ScoredRun *sa = (const ScoredRun *)a;
    const ScoredRun *sb = (const ScoredRun *)b;
    if (sa->neg_log10_p > sb->neg_log10_p) return -1;
    if (sa->neg_log10_p < sb->neg_log10_p) return 1;
    if (sa->ctg_idx != sb->ctg_idx) return (sa->ctg_idx < sb->ctg_idx) ? -1 : 1;
    return (sa->rle_idx < sb->rle_idx) ? -1 : (sa->rle_idx > sb->rle_idx ? 1 : 0);
}

static int cmp_peak_coord(const void *a, const void *b) {
    const PeakCall *pa = (const PeakCall *)a;
    const PeakCall *pb = (const PeakCall *)b;
    if (pa->cid != pb->cid) return (pa->cid < pb->cid) ? -1 : 1;
    if (pa->start0 != pb->start0) return (pa->start0 < pb->start0) ? -1 : 1;
    if (pa->end0 != pb->end0) return (pa->end0 < pb->end0) ? -1 : 1;
    return 0;
}

typedef struct {
    size_t idx;
    const char *name;
} ContigNameIdx;

static int cmp_contig_name_idx(const void *a, const void *b) {
    const ContigNameIdx *ca = (const ContigNameIdx *)a;
    const ContigNameIdx *cb = (const ContigNameIdx *)b;
    int c = strcmp(ca->name, cb->name);
    if (c != 0) return c;
    return (ca->idx < cb->idx) ? -1 : (ca->idx > cb->idx ? 1 : 0);
}

/* Build RLE across primary contigs, write normalized bedGraph, call narrowPeak/broadPeak */
static size_t run_pileup_and_peaks(
    const ContigSet *treat_cs,
    const ContigSet *ctrl_cs,
    int assay_code,
    double gsize,
    int extsize,
    double qval_thresh,
    int broad_mode,
    int nolambda,
    int call_summits,
    int exclude_holdout,
    double norm_scale,
    const char *out_bedgraph,
    const char *out_peaks,
    PeakCall **out_peak_arr
) {
    size_t n_ctg = treat_cs->count;
    RleSeg **t_rle = (RleSeg **)xcalloc(n_ctg, sizeof(RleSeg *));
    size_t *t_nrle = (size_t *)xcalloc(n_ctg, sizeof(size_t));
    double **t_pref = (double **)xcalloc(n_ctg, sizeof(double *));

    double total_t_area = 0.0;
    double total_c_area = 0.0;
    double sum_ctg_len = 0.0;

    for (size_t i = 0; i < n_ctg; i++) {
        const ChromContig *tc = &treat_cs->items[i];
        if (!tc->is_mt && !tc->is_spike) {
            sum_ctg_len += (double)tc->length;
            if (ctrl_cs) {
                int32_t cc_idx = contig_set_find(ctrl_cs, tc->name, strlen(tc->name));
                if (cc_idx >= 0) {
                    const ChromContig *cc = &ctrl_cs->items[cc_idx];
                    total_c_area += sum_spans_area(cc->spans, cc->n_spans, tc->length, 0);
                }
            }
        }
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(+:total_t_area)
#endif
    for (size_t i = 0; i < n_ctg; i++) {
        const ChromContig *tc = &treat_cs->items[i];
        if (tc->is_mt || tc->is_spike) continue;
        t_nrle[i] = build_contig_rle(tc->spans, tc->n_spans, tc->length, exclude_holdout, &t_rle[i]);
        if (t_nrle[i] > 0) {
            t_pref[i] = (double *)xmalloc((t_nrle[i] + 1) * sizeof(double));
            t_pref[i][0] = 0.0;
            for (size_t j = 0; j < t_nrle[i]; j++) {
                double a = (double)(t_rle[i][j].end0 - t_rle[i][j].start0) * (double)t_rle[i][j].depth;
                t_pref[i][j + 1] = t_pref[i][j] + a;
            }
            total_t_area += t_pref[i][t_nrle[i]];
        }
    }

    if (out_bedgraph && out_bedgraph[0]) {
        FILE *fbg = xopen(out_bedgraph, "w");
        ContigNameIdx *ord = (ContigNameIdx *)xmalloc((n_ctg ? n_ctg : 1) * sizeof(ContigNameIdx));
        for (size_t i = 0; i < n_ctg; i++) {
            ord[i].idx = i;
            ord[i].name = treat_cs->items[i].name;
        }
        if (n_ctg > 1) qsort(ord, n_ctg, sizeof(ContigNameIdx), cmp_contig_name_idx);
        for (size_t oi = 0; oi < n_ctg; oi++) {
            size_t i = ord[oi].idx;
            const ChromContig *tc = &treat_cs->items[i];
            if (tc->is_mt || tc->is_spike) continue;
            for (size_t j = 0; j < t_nrle[i]; j++) {
                double val = (double)t_rle[i][j].depth * norm_scale;
                if (fprintf(fbg, "%s\t%u\t%u\t%.6g\n", tc->name, t_rle[i][j].start0, t_rle[i][j].end0, val) < 0) exit(2);
            }
        }
        free(ord);
        xclose(fbg, out_bedgraph);
    }

    double eff_g = (gsize > 0.0) ? gsize : (sum_ctg_len > 0.0 ? 0.88 * sum_ctg_len : 1e7);
    if (eff_g < 1000.0) eff_g = 1000.0;
    double lambda_bg = total_t_area / eff_g;
    if (lambda_bg < 1e-6) lambda_bg = 1e-6;
    double ctrl_ratio = (ctrl_cs && total_c_area > 0.0) ? (total_t_area / total_c_area) : 0.0;
    int has_ctrl = (ctrl_cs != NULL && total_c_area > 0.0);

    size_t *ctg_off = (size_t *)xcalloc(n_ctg + 1, sizeof(size_t));
    for (size_t i = 0; i < n_ctg; i++) ctg_off[i + 1] = ctg_off[i] + t_nrle[i];
    size_t tot_runs = ctg_off[n_ctg];

    double **rle_nlp = (double **)xcalloc(n_ctg, sizeof(double *));
    double **rle_nlq = (double **)xcalloc(n_ctg, sizeof(double *));
    double **rle_lam = (double **)xcalloc(n_ctg, sizeof(double *));
    for (size_t i = 0; i < n_ctg; i++) {
        if (t_nrle[i] > 0) {
            rle_nlp[i] = (double *)xcalloc(t_nrle[i], sizeof(double));
            rle_nlq[i] = (double *)xcalloc(t_nrle[i], sizeof(double));
            rle_lam[i] = (double *)xcalloc(t_nrle[i], sizeof(double));
        }
    }

    ScoredRun *scored = (tot_runs > 0) ? (ScoredRun *)xmalloc(tot_runs * sizeof(ScoredRun)) : NULL;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (size_t i = 0; i < n_ctg; i++) {
        size_t m = t_nrle[i];
        if (m == 0) continue;
        const ChromContig *tc = &treat_cs->items[i];

        /* Build control RLE transiently for this contig only and free immediately after scoring */
        RleSeg *c_rle_i = NULL;
        size_t c_nrle_i = 0;
        double *c_pref_i = NULL;
        if (has_ctrl) {
            int32_t cc_idx = contig_set_find(ctrl_cs, tc->name, strlen(tc->name));
            if (cc_idx >= 0) {
                const ChromContig *cc = &ctrl_cs->items[cc_idx];
                c_nrle_i = build_contig_rle(cc->spans, cc->n_spans, tc->length, 0, &c_rle_i);
                if (c_nrle_i > 0) {
                    c_pref_i = (double *)xmalloc((c_nrle_i + 1) * sizeof(double));
                    c_pref_i[0] = 0.0;
                    for (size_t cj = 0; cj < c_nrle_i; cj++) {
                        double ca = (double)(c_rle_i[cj].end0 - c_rle_i[cj].start0) * (double)c_rle_i[cj].depth;
                        c_pref_i[cj + 1] = c_pref_i[cj] + ca;
                    }
                }
            }
        }

        int64_t half_d = (extsize > 20 ? extsize : 200) / 2;
        for (size_t j = 0; j < m; j++) {
            int64_t mid = ((int64_t)t_rle[i][j].start0 + (int64_t)t_rle[i][j].end0) / 2;
            double lam = lambda_bg;
            if (!nolambda) {
                if (has_ctrl) {
                    double cd = rle_window_area(c_rle_i, c_pref_i, c_nrle_i, mid - half_d, mid + half_d) / (double)(2 * half_d) * ctrl_ratio;
                    double c1k = rle_window_area(c_rle_i, c_pref_i, c_nrle_i, mid - 500, mid + 500) / 1000.0 * ctrl_ratio;
                    double c5k = rle_window_area(c_rle_i, c_pref_i, c_nrle_i, mid - 2500, mid + 2500) / 5000.0 * ctrl_ratio;
                    double c10k = rle_window_area(c_rle_i, c_pref_i, c_nrle_i, mid - 5000, mid + 5000) / 10000.0 * ctrl_ratio;
                    if (cd > lam) lam = cd;
                    if (c1k > lam) lam = c1k;
                    if (c5k > lam) lam = c5k;
                    if (c10k > lam) lam = c10k;
                } else {
                    double t10k = rle_window_area(t_rle[i], t_pref[i], m, mid - 5000, mid + 5000) / 10000.0;
                    if (t10k > lam) lam = t10k;
                }
            }
            double nlp = poisson_neg_log10_sf(t_rle[i][j].depth, lam);
            rle_lam[i][j] = lam;
            rle_nlp[i][j] = nlp;
            size_t slot = ctg_off[i] + j;
            scored[slot].neg_log10_p = nlp;
            scored[slot].neg_log10_q = 0.0;
            scored[slot].lam = lam;
            scored[slot].bp = (uint64_t)(t_rle[i][j].end0 - t_rle[i][j].start0);
            scored[slot].ctg_idx = i;
            scored[slot].rle_idx = j;
        }

        free(c_rle_i);
        free(c_pref_i);
        free(t_pref[i]);
        t_pref[i] = NULL;
    }

    /* Genome-wide Benjamini-Hochberg base-pair FDR: pq_n = max(eff_g, active_span_bp) */
    if (tot_runs > 0) {
        double active_span_bp = 0.0;
        for (size_t u = 0; u < tot_runs; u++) {
            active_span_bp += (double)scored[u].bp;
        }
        double pq_n = (active_span_bp > eff_g) ? active_span_bp : eff_g;
        double log10_pq_n = log10(pq_n);

        if (tot_runs > 1) qsort(scored, tot_runs, sizeof(ScoredRun), cmp_scored_p_desc);
        uint64_t rank_k = 1;
        double pre_q = 1e300;
        size_t k = 0;
        while (k < tot_runs) {
            size_t k2 = k;
            double p0 = scored[k].neg_log10_p;
            uint64_t grp_bp = 0;
            while (k2 < tot_runs && fabs(scored[k2].neg_log10_p - p0) <= 1e-12) {
                grp_bp += scored[k2].bp;
                k2++;
            }
            double nlq = p0 + log10((double)rank_k) - log10_pq_n;
            if (nlq > pre_q) nlq = pre_q;
            if (nlq < 0.0) nlq = 0.0;
            pre_q = nlq;
            for (size_t u = k; u < k2; u++) {
                scored[u].neg_log10_q = nlq;
                rle_nlq[scored[u].ctg_idx][scored[u].rle_idx] = nlq;
            }
            rank_k += grp_bp;
            k = k2;
        }
    }
    free(scored);
    free(ctg_off);

    double nlq_core = -log10(qval_thresh > 0.0 ? qval_thresh : 0.05);
    double nlq_link = broad_mode ? -log10(qval_thresh * 2.0 < 0.25 ? qval_thresh * 2.0 : 0.10) : nlq_core;
    uint64_t max_gap = broad_mode ? (uint64_t)(4 * (extsize > 50 ? extsize : 200)) : 100ULL;
    uint32_t min_len = 200u;
    if (!broad_mode) {
        if (assay_code == 0) min_len = 115u;
        else if (assay_code == 2) min_len = 20u;
        else min_len = (uint32_t)(extsize >= 100 ? (extsize > 200 ? 200 : extsize) : 100);
    }

    PeakCall *peaks = NULL;
    size_t n_peaks = 0, cap_peaks = 0;

    for (size_t i = 0; i < n_ctg; i++) {
        size_t m = t_nrle[i];
        if (m == 0) continue;
        size_t j = 0;
        while (j < m) {
            if (rle_nlq[i][j] < nlq_link) {
                j++;
                continue;
            }
            size_t j_start = j;
            size_t j_end = j;
            uint32_t p_start = t_rle[i][j].start0;
            uint32_t p_end = t_rle[i][j].end0;
            int has_core = (rle_nlq[i][j] >= nlq_core) ? 1 : 0;

            while (j_end + 1 < m) {
                size_t nx = j_end + 1;
                if (rle_nlq[i][nx] >= nlq_link && (uint64_t)t_rle[i][nx].start0 <= (uint64_t)p_end + max_gap) {
                    j_end = nx;
                    p_end = t_rle[i][nx].end0;
                    if (rle_nlq[i][nx] >= nlq_core) has_core = 1;
                } else if (rle_nlq[i][nx] < nlq_link) {
                    size_t look = nx + 1;
                    while (look < m && (uint64_t)t_rle[i][look].start0 <= (uint64_t)p_end + max_gap && rle_nlq[i][look] < nlq_link) {
                        look++;
                    }
                    if (look < m && (uint64_t)t_rle[i][look].start0 <= (uint64_t)p_end + max_gap && rle_nlq[i][look] >= nlq_link) {
                        j_end = look;
                        p_end = t_rle[i][look].end0;
                        if (rle_nlq[i][look] >= nlq_core) has_core = 1;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }

            if (has_core && (p_end - p_start) >= min_len) {
                size_t seg_s = j_start;
                while (seg_s <= j_end) {
                    size_t seg_e = j_end;
                    if (call_summits && !broad_mode && (uint64_t)(p_end - t_rle[i][seg_s].start0) >= 360ULL) {
                        uint32_t peak1_d = 0;
                        size_t peak1_k = seg_s;
                        size_t valley_k = seg_s;
                        uint32_t valley_d = UINT32_MAX;
                        for (size_t k = seg_s; k <= j_end; k++) {
                            uint32_t d = t_rle[i][k].depth;
                            if (valley_d == UINT32_MAX) {
                                /* Rising/plateau phase of first summit (must reach nlq_core before anchoring valley) */
                                if (d >= peak1_d && (rle_nlq[i][k] >= nlq_core || peak1_d == 0)) {
                                    if (rle_nlq[i][k] >= nlq_core) {
                                        peak1_d = d;
                                        peak1_k = k;
                                    }
                                } else if (peak1_d > 0 &&
                                           (uint64_t)d * 100ULL <= (uint64_t)peak1_d * 82ULL &&
                                           (uint64_t)t_rle[i][k].start0 >= (uint64_t)t_rle[i][peak1_k].end0 + 50ULL) {
                                    valley_d = d;
                                    valley_k = k;
                                }
                            } else {
                                /* Valley phase: update deepest trough FIRST, otherwise check rise to second summit */
                                if (d < valley_d) {
                                    valley_d = d;
                                    valley_k = k;
                                } else if ((uint64_t)d * 82ULL >= (uint64_t)valley_d * 100ULL &&
                                           rle_nlq[i][k] >= nlq_core &&
                                           (uint64_t)t_rle[i][k].end0 >= (uint64_t)t_rle[i][valley_k].end0 + 50ULL) {
                                    uint32_t split_min = (min_len > 120u) ? min_len : 120u;
                                    if (valley_k > seg_s &&
                                        (t_rle[i][valley_k - 1].end0 - t_rle[i][seg_s].start0) >= split_min &&
                                        (p_end - t_rle[i][valley_k].start0) >= split_min) {
                                        seg_e = valley_k - 1;
                                        break;
                                    }
                                }
                            }
                        }
                    }

                    uint32_t sub_start = t_rle[i][seg_s].start0;
                    uint32_t sub_end = t_rle[i][seg_e].end0;
                    uint32_t max_d = 0;
                    size_t best_k = seg_s;
                    int sub_core = 0;
                    for (size_t k = seg_s; k <= seg_e; k++) {
                        if (rle_nlq[i][k] >= nlq_core) sub_core = 1;
                        if (t_rle[i][k].depth > max_d ||
                            (t_rle[i][k].depth == max_d && rle_nlp[i][k] > rle_nlp[i][best_k])) {
                            max_d = t_rle[i][k].depth;
                            best_k = k;
                        }
                    }
                    if (sub_core && sub_end > sub_start && (sub_end - sub_start) >= (min_len / 2)) {
                        uint32_t summit0 = t_rle[i][best_k].start0 + (t_rle[i][best_k].end0 - t_rle[i][best_k].start0) / 2u;
                        if (summit0 < sub_start) summit0 = sub_start;
                        if (summit0 >= sub_end) summit0 = sub_end - 1u;
                        double lam_s = rle_lam[i][best_k];
                        double fc = ((double)max_d + 1.0) / (lam_s + 1.0);
                        double nlp_s = rle_nlp[i][best_k];
                        double nlq_s = rle_nlq[i][best_k];
                        int sc = (int)(10.0 * nlq_s + 0.5);
                        if (sc > 1000) sc = 1000;
                        if (sc < 1) sc = 1;

                        if (n_peaks == cap_peaks) {
                            cap_peaks = safe_grow_cap(cap_peaks, n_peaks + 1, sizeof(PeakCall));
                            peaks = (PeakCall *)xrealloc(peaks, cap_peaks * sizeof(PeakCall));
                        }
                        peaks[n_peaks].cid = (int32_t)i;
                        peaks[n_peaks].start0 = sub_start;
                        peaks[n_peaks].end0 = sub_end;
                        peaks[n_peaks].summit0 = summit0;
                        peaks[n_peaks].fold_change = fc;
                        peaks[n_peaks].neg_log10_p = nlp_s;
                        peaks[n_peaks].neg_log10_q = nlq_s;
                        peaks[n_peaks].score = sc;
                        n_peaks++;
                    }
                    seg_s = seg_e + 1;
                }
            }
            j = j_end + 1;
        }
    }

    if (n_peaks > 1) qsort(peaks, n_peaks, sizeof(PeakCall), cmp_peak_coord);

    if (out_peaks && out_peaks[0]) {
        FILE *fpk = xopen(out_peaks, "w");
        for (size_t p = 0; p < n_peaks; p++) {
            const char *cname = treat_cs->items[peaks[p].cid].name;
            if (broad_mode) {
                if (fprintf(fpk, "%s\t%u\t%u\tpeak_%zu\t%d\t.\t%.5f\t%.5f\t%.5f\n",
                            cname, peaks[p].start0, peaks[p].end0, p + 1, peaks[p].score,
                            peaks[p].fold_change, peaks[p].neg_log10_p, peaks[p].neg_log10_q) < 0) exit(2);
            } else {
                uint32_t rel_sum = peaks[p].summit0 - peaks[p].start0;
                if (fprintf(fpk, "%s\t%u\t%u\tpeak_%zu\t%d\t.\t%.5f\t%.5f\t%.5f\t%u\n",
                            cname, peaks[p].start0, peaks[p].end0, p + 1, peaks[p].score,
                            peaks[p].fold_change, peaks[p].neg_log10_p, peaks[p].neg_log10_q, rel_sum) < 0) exit(2);
            }
        }
        xclose(fpk, out_peaks);
    }

    for (size_t i = 0; i < n_ctg; i++) {
        free(t_rle[i]);
        free(t_pref[i]);
        free(rle_nlp[i]);
        free(rle_nlq[i]);
        free(rle_lam[i]);
    }
    free(t_rle); free(t_nrle); free(t_pref);
    free(rle_nlp); free(rle_nlq); free(rle_lam);

    if (out_peak_arr) *out_peak_arr = peaks;
    else free(peaks);
    return n_peaks;
}

static uint64_t count_spans_in_peaks(const ContigSet *cs, const PeakCall *peaks, size_t n_peaks, int exclude_holdout) {
    if (n_peaks == 0) return 0;
    size_t n_ctg = cs->count;
    size_t *p_beg = (size_t *)xcalloc(n_ctg, sizeof(size_t));
    size_t *p_end = (size_t *)xcalloc(n_ctg, sizeof(size_t));
    size_t k = 0;
    while (k < n_peaks) {
        int32_t cid = peaks[k].cid;
        size_t k2 = k + 1;
        while (k2 < n_peaks && peaks[k2].cid == cid) k2++;
        if (cid >= 0 && (size_t)cid < n_ctg) {
            p_beg[cid] = k;
            p_end[cid] = k2;
        }
        k = k2;
    }

    uint64_t in_peaks = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(+:in_peaks)
#endif
    for (size_t c = 0; c < n_ctg; c++) {
        size_t b = p_beg[c], e = p_end[c];
        if (b >= e) continue;
        size_t np = e - b;
        /* Merge overlapping peak intervals on contig c so binary search on end0 is strictly monotonic */
        Span32 *pk_sp = (Span32 *)xmalloc(np * sizeof(Span32));
        for (size_t j = 0; j < np; j++) {
            pk_sp[j].start0 = peaks[b + j].start0;
            pk_sp[j].end0 = peaks[b + j].end0;
            pk_sp[j].meta = 0;
        }
        qsort(pk_sp, np, sizeof(Span32), cmp_span32);
        size_t w = 0;
        for (size_t j = 1; j < np; j++) {
            if (pk_sp[j].start0 <= pk_sp[w].end0) {
                if (pk_sp[j].end0 > pk_sp[w].end0) pk_sp[w].end0 = pk_sp[j].end0;
            } else {
                pk_sp[++w] = pk_sp[j];
            }
        }
        size_t n_merged = w + 1;

        const ChromContig *ctg = &cs->items[c];
        for (size_t s = 0; s < ctg->n_spans; s++) {
            if (exclude_holdout && (ctg->spans[s].meta & SPAN_HOLDOUT)) continue;
            if (overlaps_merged_spans(pk_sp, n_merged, ctg->spans[s].start0, ctg->spans[s].end0)) {
                in_peaks++;
            }
        }
        free(pk_sp);
    }
    free(p_beg);
    free(p_end);
    return in_peaks;
}

static void bump_span_counters(SampleStats *st, uint32_t hold_flag) {
    st->emitted_spans++;
    if (hold_flag & SPAN_HOLDOUT) st->holdout_spans++;
    else st->discovery_spans++;
}

static void record_fragment_spans(
    int assay_code, /* 0=atac, 1=chip, 2=cutandrun */
    int is_paired,
    ChromContig *c,
    int64_t f_start0,
    int64_t f_end0,
    int is_rev_se,
    int extsize,
    int tn5_window,
    int need_tss,
    uint32_t hold_flag,
    SampleStats *st
) {
    int64_t limit = (c->length > 0) ? (int64_t)c->length : (int64_t)UINT32_MAX;
    if (limit > (int64_t)UINT32_MAX) limit = (int64_t)UINT32_MAX;

    if (assay_code == 0 || assay_code == 2) {
        /*
         * ATAC-seq (+4 / -5 bp Tn5 cutsite shift) and CUT&RUN (MNase/Tn5 cleavage ends):
         * Coalesce overlapping paired cutsite windows from the same <2*half_w molecule into
         * a single [min_s, max_e) span so a single DNA molecule never contributes depth=2
         * (inflating variance Var(2X)=4*mu under an independent Poisson model).
         */
        int64_t half_w = (assay_code == 0)
            ? ((tn5_window > 10 ? tn5_window : 200) / 2)
            : ((extsize > 10 ? extsize : 200) / 2);

        if (is_paired) {
            int64_t raw_c1 = (assay_code == 0) ? (f_start0 + 4) : f_start0;
            int64_t raw_c2 = (assay_code == 0) ? (f_end0 - 5) : f_end0;
            int64_t c_lo = (raw_c1 <= raw_c2) ? raw_c1 : raw_c2;
            int64_t c_hi = (raw_c1 <= raw_c2) ? raw_c2 : raw_c1;

            if (need_tss && c->n_tss > 0 && !(hold_flag & SPAN_HOLDOUT)) {
                if (c_lo >= 0 && c_lo < limit) push_u32(&c->cuts, &c->n_cuts, &c->cap_cuts, (uint32_t)c_lo);
                if (c_hi >= 0 && c_hi < limit) push_u32(&c->cuts, &c->n_cuts, &c->cap_cuts, (uint32_t)c_hi);
            }

            int v1 = (c_lo >= 0 && c_lo < limit);
            int v2 = (c_hi >= 0 && c_hi < limit);
            int64_t s1 = c_lo - half_w; if (s1 < 0) s1 = 0;
            int64_t e1 = c_lo + half_w; if (e1 > limit) e1 = limit;
            int64_t s2 = c_hi - half_w; if (s2 < 0) s2 = 0;
            int64_t e2 = c_hi + half_w; if (e2 > limit) e2 = limit;
            if (e1 <= s1) v1 = 0;
            if (e2 <= s2) v2 = 0;

            if (v1 && v2) {
                if (s2 <= e1) {
                    /* Sub-2*half_w fragment: center one 2*half_w footprint on fragment midpoint (depth=1, zero 350bp smearing) */
                    int64_t mid_c = c_lo + (c_hi - c_lo) / 2;
                    int64_t cm_s = mid_c - half_w; if (cm_s < 0) cm_s = 0;
                    int64_t cm_e = mid_c + half_w; if (cm_e > limit) cm_e = limit;
                    if (cm_e > cm_s) {
                        push_span_meta(c, (uint32_t)cm_s, (uint32_t)cm_e, hold_flag);
                        bump_span_counters(st, hold_flag);
                    }
                } else {
                    push_span_meta(c, (uint32_t)s1, (uint32_t)e1, hold_flag);
                    bump_span_counters(st, hold_flag);
                    push_span_meta(c, (uint32_t)s2, (uint32_t)e2, hold_flag | SPAN_PAIR_CONT);
                    bump_span_counters(st, hold_flag);
                }
            } else if (v1) {
                push_span_meta(c, (uint32_t)s1, (uint32_t)e1, hold_flag);
                bump_span_counters(st, hold_flag);
            } else if (v2) {
                push_span_meta(c, (uint32_t)s2, (uint32_t)e2, hold_flag);
                bump_span_counters(st, hold_flag);
            }
        } else {
            int64_t cut = (assay_code == 0)
                ? (is_rev_se ? (f_end0 - 5) : (f_start0 + 4))
                : (is_rev_se ? f_end0 : f_start0);
            if (cut >= 0 && cut < limit) {
                int64_t s = cut - half_w; if (s < 0) s = 0;
                int64_t e = cut + half_w; if (e > limit) e = limit;
                if (e > s) {
                    push_span_meta(c, (uint32_t)s, (uint32_t)e, hold_flag);
                    bump_span_counters(st, hold_flag);
                }
                if (need_tss && c->n_tss > 0 && !(hold_flag & SPAN_HOLDOUT)) {
                    push_u32(&c->cuts, &c->n_cuts, &c->cap_cuts, (uint32_t)cut);
                }
            }
        }
    } else {
        /* ChIP-seq: exact PE fragment for paired-end, or 5'->3' strand extension by extsize for single-end */
        if (is_paired) {
            int64_t s = f_start0 < 0 ? 0 : f_start0;
            int64_t e = f_end0 > limit ? limit : f_end0;
            if (e > s) {
                push_span_meta(c, (uint32_t)s, (uint32_t)e, hold_flag);
                bump_span_counters(st, hold_flag);
            }
        } else {
            if (extsize > 0) {
                int64_t s = is_rev_se ? (f_end0 - extsize) : f_start0;
                int64_t e = is_rev_se ? f_end0 : (f_start0 + extsize);
                if (s < 0) s = 0;
                if (e > limit) e = limit;
                if (e > s) {
                    push_span_meta(c, (uint32_t)s, (uint32_t)e, hold_flag);
                    bump_span_counters(st, hold_flag);
                }
            } else {
                /* Record explicit SPAN_SE_PENDING | SPAN_SE_REV flags (never colliding with 1-2 bp spans) */
                int64_t raw_p5 = is_rev_se ? f_end0 : f_start0;
                if (raw_p5 < 0) raw_p5 = 0;
                if (raw_p5 >= limit) raw_p5 = limit - 1;
                if (raw_p5 >= 0) {
                    uint32_t p5 = (uint32_t)raw_p5;
                    uint32_t flg = hold_flag | SPAN_SE_PENDING | (is_rev_se ? SPAN_SE_REV : 0u);
                    push_span_meta(c, p5, p5 + 1u, flg);
                    bump_span_counters(st, hold_flag);
                    if (!(hold_flag & SPAN_HOLDOUT)) {
                        if (!is_rev_se && c->n_plus5 < 200000) push_u32(&c->plus5, &c->n_plus5, &c->cap_plus5, p5);
                        else if (is_rev_se && c->n_minus5 < 200000) push_u32(&c->minus5, &c->n_minus5, &c->cap_minus5, p5);
                    }
                }
            }
        }
    }
}

static void flush_sam_qgroup(
    const MateAln *r1,
    const MateAln *r2,
    int is_pe_group,
    ContigSet *cs,
    DedupSet *ds,
    DedupSet *spike_ds,
    int assay_code,
    int cutandrun_class, /* 0=all, 1=tf_120, 2=nucleosome */
    int extsize,
    int tn5_window,
    int min_frag,
    int max_frag,
    int need_tss,
    int holdout_mod,
    SampleStats *st
) {
    if (is_pe_group) {
        if (!r1->valid || !r2->valid) return;
        if (r1->cid != r2->cid || r1->is_rev == r2->is_rev) return;
        const MateAln *mf = (!r1->is_rev) ? r1 : r2;
        const MateAln *mr = r1->is_rev ? r1 : r2;
        /* Enforce inward FR orientation (allowing <=15 bp 3' adapter dovetail on ultra-short fragments) */
        if (mf->start0 > mr->end0 || mf->start0 > mr->start0 + 15) return;
        ChromContig *c = &cs->items[r1->cid];
        if (c->is_mt) {
            st->mt_records += 2;
            return;
        }
        int64_t fs = (r1->start0 < r2->start0) ? r1->start0 : r2->start0;
        int64_t fe = (r1->end0 > r2->end0) ? r1->end0 : r2->end0;
        if (fs < 0) fs = 0;
        if (fe > (int64_t)UINT32_MAX) fe = (int64_t)UINT32_MAX;
        int64_t flen = fe - fs;
        if (flen < min_frag || flen > max_frag) return;
        if (assay_code == 2) {
            if (cutandrun_class == 1 && flen > 120) return;
            if (cutandrun_class == 2 && flen < 150) return;
        }

        uint64_t ctg_h = fnv1a64(c->name, strlen(c->name));
        if (c->is_spike) {
            st->spike_raw_fragments++;
            uint64_t h1 = splitmix64(ctg_h ^ (uint64_t)fs);
            uint64_t fp = splitmix64(h1 ^ ((uint64_t)fe << 2) ^ 1ULL);
            if (!dedup_seen_or_add(spike_ds, fp)) st->spike_dedup_fragments++;
            return;
        }
        if (c->n_bl > 0 && overlaps_merged_spans(c->bl, c->n_bl, (uint32_t)fs, (uint32_t)fe)) {
            st->blacklist_dropped++;
            return;
        }
        st->primary_raw_fragments++;
        uint64_t h1 = splitmix64(ctg_h ^ (uint64_t)fs);
        uint64_t fp = splitmix64(h1 ^ ((uint64_t)fe << 2) ^ 3ULL);
        if (dedup_seen_or_add(ds, fp)) {
            st->dup_fragments++;
            return;
        }
        st->dedup_fragments++;
        uint64_t mol_h = splitmix64(ctg_h ^ ((uint64_t)fs << 21) ^ (uint64_t)fe ^ 0x9e3779b97f4a7c15ULL);
        uint32_t hold_flag = (holdout_mod > 1 && (mol_h % (uint64_t)holdout_mod) == 0ULL) ? SPAN_HOLDOUT : 0u;
        if (hold_flag) st->holdout_fragments++;
        else st->discovery_fragments++;

        if (flen >= 0 && flen < MAX_FRAG_HIST) st->frag_hist[flen]++;
        else if (flen >= MAX_FRAG_HIST) st->frag_hist[MAX_FRAG_HIST - 1]++;
        record_fragment_spans(assay_code, 1, c, fs, fe, 0, extsize, tn5_window, need_tss, hold_flag, st);
        return;
    }

    const MateAln *m = r1->valid ? r1 : (r2->valid ? r2 : NULL);
    if (!m) return;
    ChromContig *c = &cs->items[m->cid];
    if (c->is_mt) {
        st->mt_records++;
        return;
    }
    int64_t ms = (m->start0 < 0) ? 0 : m->start0;
    int64_t me = (m->end0 > (int64_t)UINT32_MAX) ? (int64_t)UINT32_MAX : m->end0;
    if (me <= ms) return;

    uint64_t ctg_h = fnv1a64(c->name, strlen(c->name));
    uint64_t p5 = (uint64_t)(m->is_rev ? me : ms);
    if (c->is_spike) {
        st->spike_raw_fragments++;
        uint64_t fp = splitmix64(ctg_h ^ (p5 << 1) ^ (uint64_t)(m->is_rev & 1) ^ 5ULL);
        if (!dedup_seen_or_add(spike_ds, fp)) st->spike_dedup_fragments++;
        return;
    }
    if (c->n_bl > 0 && overlaps_merged_spans(c->bl, c->n_bl, (uint32_t)ms, (uint32_t)me)) {
        st->blacklist_dropped++;
        return;
    }
    st->primary_raw_fragments++;
    uint64_t fp = splitmix64(ctg_h ^ (p5 << 1) ^ (uint64_t)(m->is_rev & 1) ^ 7ULL);
    if (dedup_seen_or_add(ds, fp)) {
        st->dup_fragments++;
        return;
    }
    st->dedup_fragments++;
    uint64_t mol_h = splitmix64(ctg_h ^ ((uint64_t)ms << 21) ^ ((uint64_t)me << 1) ^ (uint64_t)(m->is_rev & 1));
    uint32_t hold_flag = (holdout_mod > 1 && (mol_h % (uint64_t)holdout_mod) == 0ULL) ? SPAN_HOLDOUT : 0u;
    if (hold_flag) st->holdout_fragments++;
    else st->discovery_fragments++;

    int64_t rlen = me - ms;
    if (rlen >= 0 && rlen < MAX_FRAG_HIST) st->frag_hist[rlen]++;
    record_fragment_spans(assay_code, 0, c, ms, me, m->is_rev, extsize, tn5_window, need_tss, hold_flag, st);
}

static int parse_sam_mate_mq(const char *opt_fields) {
    if (!opt_fields || !opt_fields[0]) return -1;
    const char *p = opt_fields;
    while (*p) {
        if (strncmp(p, "MQ:i:", 5) == 0) {
            char *endp = NULL;
            long v = strtol(p + 5, &endp, 10);
            if (endp != p + 5 && v >= 0 && v <= 255) return (int)v;
        }
        const char *tab = strchr(p, '\t');
        if (!tab) break;
        p = tab + 1;
    }
    return -1;
}

static int cmd_stream(int argc, char **argv) {
    const char *sam_path = "-";
    const char *assay = "atac";
    const char *cnr_class_str = "all";
    int min_mapq = 10;
    int dedup_bits = 22;
    int extsize = 200;
    int tn5_window = 200;
    int min_frag = 10;
    int max_frag = 1000;
    int holdout_mod = 10;
    const char *spike_prefix = "";
    const char *blacklist_bed = "";
    const char *tss_bed = "";
    double gsize = 0.0;
    double qval = 0.05;
    int broad = 0;
    int nolambda = 0;
    const char *norm_mode = "spmr";
    double spike_scale = 0.0;
    const char *in_cfrag = "";
    const char *out_cfrag = "";
    const char **ctrl_cfrags = (const char **)xmalloc((size_t)argc * sizeof(char *));
    int n_ctrl_cfrags = 0;
    const char *out_bg = "";
    const char *out_peaks = "";
    const char *out_sizes = "";
    const char *out_hist = "";
    const char *out_stats = "";
    int skip_peaks = 0;
    int coord_bam = 0;

    int in_ctrl_list = 0;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--control-cfrags") == 0) { in_ctrl_list = 1; continue; }
        if (strncmp(argv[i], "--", 2) == 0) in_ctrl_list = 0;
        if (strcmp(argv[i], "--sam") == 0 && i + 1 < argc) sam_path = argv[++i];
        else if (strcmp(argv[i], "--assay") == 0 && i + 1 < argc) assay = argv[++i];
        else if (strcmp(argv[i], "--cutandrun-class") == 0 && i + 1 < argc) cnr_class_str = argv[++i];
        else if (strcmp(argv[i], "--min-mapq") == 0 && i + 1 < argc) min_mapq = atoi(argv[++i]);
        else if (strcmp(argv[i], "--dedup-bits") == 0 && i + 1 < argc) dedup_bits = atoi(argv[++i]);
        else if (strcmp(argv[i], "--extsize") == 0 && i + 1 < argc) extsize = atoi(argv[++i]);
        else if (strcmp(argv[i], "--tn5-window") == 0 && i + 1 < argc) tn5_window = atoi(argv[++i]);
        else if (strcmp(argv[i], "--min-frag") == 0 && i + 1 < argc) min_frag = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-frag") == 0 && i + 1 < argc) max_frag = atoi(argv[++i]);
        else if (strcmp(argv[i], "--holdout-mod") == 0 && i + 1 < argc) holdout_mod = atoi(argv[++i]);
        else if (strcmp(argv[i], "--spike-prefix") == 0 && i + 1 < argc) spike_prefix = argv[++i];
        else if (strcmp(argv[i], "--blacklist") == 0 && i + 1 < argc) blacklist_bed = argv[++i];
        else if (strcmp(argv[i], "--tss-bed") == 0 && i + 1 < argc) tss_bed = argv[++i];
        else if (strcmp(argv[i], "--gsize") == 0 && i + 1 < argc) gsize = atof(argv[++i]);
        else if (strcmp(argv[i], "--qval") == 0 && i + 1 < argc) qval = atof(argv[++i]);
        else if (strcmp(argv[i], "--broad") == 0) broad = 1;
        else if (strcmp(argv[i], "--nolambda") == 0) nolambda = 1;
        else if (strcmp(argv[i], "--skip-peaks") == 0) skip_peaks = 1;
        else if (strcmp(argv[i], "--coord-bam") == 0) coord_bam = 1;
        else if (strcmp(argv[i], "--norm") == 0 && i + 1 < argc) norm_mode = argv[++i];
        else if (strcmp(argv[i], "--spike-scale") == 0 && i + 1 < argc) spike_scale = atof(argv[++i]);
        else if (strcmp(argv[i], "--in-cfrag") == 0 && i + 1 < argc) in_cfrag = argv[++i];
        else if (strcmp(argv[i], "--out-cfrag") == 0 && i + 1 < argc) out_cfrag = argv[++i];
        else if (strcmp(argv[i], "--control-cfrag") == 0 && i + 1 < argc) ctrl_cfrags[n_ctrl_cfrags++] = argv[++i];
        else if (strcmp(argv[i], "--out-bedgraph") == 0 && i + 1 < argc) out_bg = argv[++i];
        else if (strcmp(argv[i], "--out-peaks") == 0 && i + 1 < argc) out_peaks = argv[++i];
        else if (strcmp(argv[i], "--out-chrom-sizes") == 0 && i + 1 < argc) out_sizes = argv[++i];
        else if (strcmp(argv[i], "--out-frag-hist") == 0 && i + 1 < argc) out_hist = argv[++i];
        else if (strcmp(argv[i], "--out-stats") == 0 && i + 1 < argc) out_stats = argv[++i];
        else if (in_ctrl_list) ctrl_cfrags[n_ctrl_cfrags++] = argv[i];
    }

    int assay_code = 0;
    if (strcmp(assay, "chip") == 0) assay_code = 1;
    else if (strcmp(assay, "cutandrun") == 0) assay_code = 2;

    int cnr_class = 0;
    if (strcmp(cnr_class_str, "tf_120") == 0) cnr_class = 1;
    else if (strcmp(cnr_class_str, "nucleosome") == 0) cnr_class = 2;

    ContigSet cs;
    contig_set_init(&cs);
    DedupSet ds, spike_ds;
    dedup_init(&ds, dedup_bits);
    dedup_init(&spike_ds, dedup_bits > 18 ? 18 : dedup_bits);
    SampleStats st;
    memset(&st, 0, sizeof(st));

    int prev_est_d = 0;
    if (in_cfrag[0]) {
        load_cfrag_into(in_cfrag, &cs, &st, &ds, &spike_ds, &prev_est_d, NULL, spike_prefix);
    }
    load_blacklist_bed(&cs, blacklist_bed, spike_prefix);
    int need_tss = (tss_bed[0] != '\0') ? 1 : 0;
    load_tss_bed(&cs, tss_bed, spike_prefix);

    FILE *fin = (strcmp(sam_path, "-") == 0) ? stdin : xopen(sam_path, "r");
    static char inbuf[1 << 20];
    setvbuf(fin, inbuf, _IOFBF, sizeof(inbuf));

    char *line = NULL;
    size_t cap = 0;
    ssize_t nread;
    char cur_qname[512];
    size_t cur_qlen = 0;
    MateAln r1, r2;
    memset(&r1, 0, sizeof(r1));
    memset(&r2, 0, sizeof(r2));
    int header_so_coord = 0;
    uint64_t paired_mapped_seen = 0;
    uint64_t pe_qgroups_matched = 0;

    while ((nread = getline(&line, &cap, fin)) > 0) {
        if (line[0] == '@') {
            if (strncmp(line, "@HD\t", 4) == 0 && strstr(line, "SO:coordinate") != NULL) {
                header_so_coord = 1;
            }
            if (strncmp(line, "@SQ\t", 4) == 0) {
                const char *sn = NULL;
                size_t sn_len = 0;
                uint32_t ln = 0;
                const char *p = line + 4;
                while (*p) {
                    const char *tab = strchr(p, '\t');
                    size_t fl = tab ? (size_t)(tab - p) : strlen(p);
                    while (fl > 0 && (p[fl - 1] == '\n' || p[fl - 1] == '\r')) fl--;
                    if (fl > 3 && strncmp(p, "SN:", 3) == 0) { sn = p + 3; sn_len = fl - 3; }
                    else if (fl > 3 && strncmp(p, "LN:", 3) == 0) {
                        int64_t v = strtoll(p + 3, NULL, 10);
                        ln = (v > 0 && v <= (int64_t)UINT32_MAX) ? (uint32_t)v : 0u;
                    }
                    if (!tab) break;
                    p = tab + 1;
                }
                if (sn && sn_len > 0) contig_set_add(&cs, sn, sn_len, ln, spike_prefix);
            }
            continue;
        }

        st.raw_records++;
        const char *f[11];
        size_t fl[11];
        const char *opt_tags = NULL;
        const char *p = line;
        int nf = 0;
        while (nf < 11) {
            const char *tab = strchr(p, '\t');
            if (!tab) {
                fl[nf] = strlen(p);
                while (fl[nf] > 0 && (p[fl[nf] - 1] == '\n' || p[fl[nf] - 1] == '\r')) fl[nf]--;
                f[nf++] = p;
                p = NULL;
                break;
            }
            f[nf] = p;
            fl[nf] = (size_t)(tab - p);
            nf++;
            p = tab + 1;
        }
        if (nf == 11 && p && *p) opt_tags = p;
        if (nf < 6) continue;

        size_t qlen = fl[0];
        if (qlen > 2 && f[0][qlen - 2] == '/' && (f[0][qlen - 1] == '1' || f[0][qlen - 1] == '2')) qlen -= 2;
        if (qlen >= sizeof(cur_qname)) qlen = sizeof(cur_qname) - 1;

        int flag = atoi(f[1]);
        int is_paired_rec = (flag & 0x1) != 0;

        if (!is_paired_rec || coord_bam) {
            if (cur_qlen > 0) {
                if (r1.valid && r2.valid) pe_qgroups_matched++;
                flush_sam_qgroup(&r1, &r2, 1, &cs, &ds, &spike_ds, assay_code, cnr_class, extsize, tn5_window, min_frag, max_frag, need_tss, holdout_mod, &st);
                cur_qlen = 0;
                memset(&r1, 0, sizeof(r1));
                memset(&r2, 0, sizeof(r2));
            }
        } else if (cur_qlen != qlen || (qlen > 0 && memcmp(cur_qname, f[0], qlen) != 0)) {
            if (cur_qlen > 0) {
                if (r1.valid && r2.valid) pe_qgroups_matched++;
                flush_sam_qgroup(&r1, &r2, 1, &cs, &ds, &spike_ds, assay_code, cnr_class, extsize, tn5_window, min_frag, max_frag, need_tss, holdout_mod, &st);
            }
            if (qlen > 0) memcpy(cur_qname, f[0], qlen);
            cur_qname[qlen] = '\0';
            cur_qlen = qlen;
            memset(&r1, 0, sizeof(r1));
            memset(&r2, 0, sizeof(r2));
        }

        if (flag & (0x4 | 0x100 | 0x200 | 0x400 | 0x800)) continue;
        if (fl[2] == 1 && f[2][0] == '*') continue;
        st.mapped_primary_records++;

        int32_t cid = contig_set_find(&cs, f[2], fl[2]);
        if (cid < 0) cid = contig_set_add(&cs, f[2], fl[2], 0, spike_prefix);
        if (cs.items[cid].is_mt) {
            st.mt_records++;
            continue;
        }

        int mapq = atoi(f[4]);
        if (mapq < min_mapq) continue;

        int64_t pos1 = strtoll(f[3], NULL, 10);
        if (pos1 < 1) pos1 = 1;
        int64_t rlen = cigar_ref_len(f[5], fl[5]);
        if (rlen < 1) rlen = 1;
        int64_t start0 = pos1 - 1;
        int64_t end0 = start0 + rlen;
        int is_rev = (flag & 0x10) != 0;

        if (!is_paired_rec) {
            MateAln se = {1, cid, start0, end0, mapq, is_rev};
            MateAln empty = {0, 0, 0, 0, 0, 0};
            flush_sam_qgroup(&se, &empty, 0, &cs, &ds, &spike_ds, assay_code, cnr_class, extsize, tn5_window, min_frag, max_frag, need_tss, holdout_mod, &st);
        } else if (coord_bam) {
            if ((flag & 0x8) != 0 || nf < 9) continue;
            int same_ctg = (fl[6] == 1 && f[6][0] == '=') || (fl[6] == fl[2] && memcmp(f[6], f[2], fl[2]) == 0);
            if (!same_ctg) continue;
            /* Enforce inward FR orientation (!is_rev on leftmost mate, mate_is_rev) and mate MAPQ tag MQ:i: when present */
            int mate_is_rev = (flag & 0x20) != 0;
            if (is_rev || !mate_is_rev) continue;
            if (opt_tags) {
                int mate_mq = parse_sam_mate_mq(opt_tags);
                if (mate_mq >= 0 && mate_mq < min_mapq) continue;
            }
            int64_t pnext = strtoll(f[7], NULL, 10);
            int64_t tlen = strtoll(f[8], NULL, 10);
            if (tlen > 0 || (tlen == 0 && pnext == pos1)) {
                int64_t frag_len = (tlen > 0) ? tlen : rlen;
                int64_t span_r = (rlen < frag_len) ? rlen : frag_len;
                MateAln syn1 = {1, cid, start0, start0 + span_r, mapq, 0};
                MateAln syn2 = {1, cid, start0 + frag_len - span_r, start0 + frag_len, mapq, 1};
                flush_sam_qgroup(&syn1, &syn2, 1, &cs, &ds, &spike_ds, assay_code, cnr_class, extsize, tn5_window, min_frag, max_frag, need_tss, holdout_mod, &st);
            }
        } else {
            paired_mapped_seen++;
            MateAln *dst = (flag & 0x40) ? &r1 : ((flag & 0x80) ? &r2 : (!r1.valid ? &r1 : &r2));
            if (!dst->valid || mapq > dst->mapq) {
                dst->valid = 1;
                dst->cid = cid;
                dst->start0 = start0;
                dst->end0 = end0;
                dst->mapq = mapq;
                dst->is_rev = is_rev;
            }
        }
    }
    if (cur_qlen > 0) {
        if (r1.valid && r2.valid) pe_qgroups_matched++;
        flush_sam_qgroup(&r1, &r2, 1, &cs, &ds, &spike_ds, assay_code, cnr_class, extsize, tn5_window, min_frag, max_frag, need_tss, holdout_mod, &st);
    }
    free(line);
    if (fin != stdin) fclose(fin);

    if (!coord_bam &&
        ((header_so_coord && paired_mapped_seen >= 2) ||
         (paired_mapped_seen >= 40 && pe_qgroups_matched * 3 < paired_mapped_seen))) {
        fprintf(stderr,
            "chrom_core stream: coordinate-sorted paired alignments detected without --coord-bam "
            "(%" PRIu64 " adjacent mate pairs formed across %" PRIu64 " paired alignments), pass --coord-bam or name-grouped SAM\n",
            pe_qgroups_matched, paired_mapped_seen);
        free(ctrl_cfrags);
        dedup_free(&ds);
        dedup_free(&spike_ds);
        contig_set_free(&cs);
        return 2;
    }

    /* Resolve SE ChIP auto extsize strictly on spans marked SPAN_SE_PENDING */
    int eff_extsize = extsize;
    if (assay_code == 1 && extsize <= 0) {
        eff_extsize = estimate_se_extsize(&cs);
        if (eff_extsize <= 0 && prev_est_d > 0) eff_extsize = prev_est_d;
        for (size_t i = 0; i < cs.count; i++) {
            ChromContig *c = &cs.items[i];
            int64_t limit = (c->length > 0) ? (int64_t)c->length : (int64_t)UINT32_MAX;
            for (size_t s = 0; s < c->n_spans; s++) {
                if (c->spans[s].meta & SPAN_SE_PENDING) {
                    int rev = (c->spans[s].meta & SPAN_SE_REV) != 0;
                    int64_t p5 = (int64_t)c->spans[s].start0;
                    int64_t ns = rev ? (p5 - eff_extsize) : p5;
                    int64_t ne = rev ? p5 : (p5 + eff_extsize);
                    if (ns < 0) ns = 0;
                    if (ne > limit) ne = limit;
                    if (ne <= ns) ne = (ns + 1 <= limit) ? (ns + 1) : limit;
                    if (ne > ns) {
                        c->spans[s].start0 = (uint32_t)ns;
                        c->spans[s].end0 = (uint32_t)ne;
                    }
                    c->spans[s].meta &= ~(SPAN_SE_PENDING | SPAN_SE_REV);
                }
            }
        }
    }
    if (eff_extsize <= 0) eff_extsize = (assay_code == 0) ? tn5_window : 200;

    double tsse = need_tss ? compute_tss_enrichment(&cs) : 0.0;

    if (out_cfrag[0]) {
        save_cfrag(out_cfrag, &cs, &st, eff_extsize, tsse, &ds, &spike_ds);
    }

    if (out_sizes[0]) {
        FILE *fsz = xopen(out_sizes, "w");
        for (size_t i = 0; i < cs.count; i++) {
            if (!cs.items[i].is_mt && !cs.items[i].is_spike && cs.items[i].length > 0) {
                if (fprintf(fsz, "%s\t%u\n", cs.items[i].name, cs.items[i].length) < 0) exit(2);
            }
        }
        xclose(fsz, out_sizes);
    }

    if (out_hist[0]) {
        FILE *fh = xopen(out_hist, "w");
        if (fprintf(fh, "fragment_length\tcount\n") < 0) exit(2);
        for (int k = 0; k < MAX_FRAG_HIST; k++) {
            if (st.frag_hist[k] > 0) {
                if (fprintf(fh, "%d\t%" PRIu64 "\n", k, st.frag_hist[k]) < 0) exit(2);
            }
        }
        xclose(fh, out_hist);
    }

    int excl_hold = (holdout_mod > 1) ? 1 : 0;
    double scale = 1.0;
    uint64_t active_spans = excl_hold ? st.discovery_spans : st.emitted_spans;
    uint64_t active_frags = excl_hold ? st.discovery_fragments : st.dedup_fragments;
    uint64_t denom_units = (assay_code == 0 || assay_code == 2) ? active_spans : active_frags;
    if (strcmp(norm_mode, "spikein") == 0) {
        if (spike_scale > 0.0) {
            scale = spike_scale;
        } else if (st.spike_dedup_fragments > 0) {
            scale = 10000.0 / (double)st.spike_dedup_fragments;
        } else {
            fprintf(stderr, "chrom_core stream: --norm spikein requires >0 deduplicated spike-in fragments (got 0)\n");
            free(ctrl_cfrags);
            dedup_free(&ds);
            dedup_free(&spike_ds);
            contig_set_free(&cs);
            return 2;
        }
    } else if (strcmp(norm_mode, "cpm") == 0 || strcmp(norm_mode, "spmr") == 0) {
        scale = 1000000.0 / (double)(denom_units > 0 ? denom_units : 1);
    }

    size_t n_peaks = 0;
    uint64_t frip_num = 0;
    if (!skip_peaks && (out_bg[0] || out_peaks[0] || out_stats[0])) {
        ContigSet ctrl_cs;
        int use_ctrl = 0;
        if (n_ctrl_cfrags > 0) {
            contig_set_init(&ctrl_cs);
            for (int ci = 0; ci < n_ctrl_cfrags; ci++) {
                load_cfrag_into(ctrl_cfrags[ci], &ctrl_cs, NULL, NULL, NULL, NULL, NULL, spike_prefix);
            }
            use_ctrl = 1;
        }
        PeakCall *pk_arr = NULL;
        n_peaks = run_pileup_and_peaks(
            &cs, use_ctrl ? &ctrl_cs : NULL, assay_code, gsize, eff_extsize, qval, broad, nolambda, 1, excl_hold,
            scale, out_bg, out_peaks, &pk_arr
        );
        frip_num = count_spans_in_peaks(&cs, pk_arr, n_peaks, excl_hold);
        free(pk_arr);
        if (use_ctrl) contig_set_free(&ctrl_cs);
    }

    if (out_stats[0]) {
        uint64_t hist_tot = 0, nfr_cnt = 0, mono_cnt = 0;
        double weighted_sum = 0.0;
        for (int k = 1; k < MAX_FRAG_HIST; k++) {
            hist_tot += st.frag_hist[k];
            weighted_sum += (double)k * (double)st.frag_hist[k];
            if (k < 120) nfr_cnt += st.frag_hist[k];
            else if (k >= 150 && k <= 250) mono_cnt += st.frag_hist[k];
        }
        int median_len = 0;
        uint64_t half_tot = (hist_tot + 1) / 2, acc = 0;
        for (int k = 1; k < MAX_FRAG_HIST; k++) {
            acc += st.frag_hist[k];
            if (acc >= half_tot && hist_tot > 0) { median_len = k; break; }
        }
        double mean_len = hist_tot > 0 ? (weighted_sum / (double)hist_tot) : (double)eff_extsize;
        double dup_rate = st.primary_raw_fragments > 0 ? ((double)st.dup_fragments / (double)st.primary_raw_fragments) : 0.0;
        double mt_frac = st.mapped_primary_records > 0 ? ((double)st.mt_records / (double)st.mapped_primary_records) : 0.0;
        double frip = active_spans > 0 ? ((double)frip_num / (double)active_spans) : 0.0;
        double nfr_frac = hist_tot > 0 ? ((double)nfr_cnt / (double)hist_tot) : 0.0;
        double mono_frac = hist_tot > 0 ? ((double)mono_cnt / (double)hist_tot) : 0.0;

        FILE *fs = xopen(out_stats, "w");
        if (fprintf(fs,
            "{\n"
            "  \"assay\": \"%s\",\n"
            "  \"cutandrun_class\": \"%s\",\n"
            "  \"raw_records\": %" PRIu64 ",\n"
            "  \"mapped_primary_records\": %" PRIu64 ",\n"
            "  \"mt_records\": %" PRIu64 ",\n"
            "  \"mt_fraction\": %.6f,\n"
            "  \"blacklist_dropped\": %" PRIu64 ",\n"
            "  \"spike_raw_fragments\": %" PRIu64 ",\n"
            "  \"spike_dedup_fragments\": %" PRIu64 ",\n"
            "  \"primary_raw_fragments\": %" PRIu64 ",\n"
            "  \"dup_fragments\": %" PRIu64 ",\n"
            "  \"dup_rate\": %.6f,\n"
            "  \"dedup_fragments\": %" PRIu64 ",\n"
            "  \"discovery_fragments\": %" PRIu64 ",\n"
            "  \"holdout_fragments\": %" PRIu64 ",\n"
            "  \"emitted_spans\": %" PRIu64 ",\n"
            "  \"discovery_spans\": %" PRIu64 ",\n"
            "  \"holdout_spans\": %" PRIu64 ",\n"
            "  \"mean_fragment_length\": %.2f,\n"
            "  \"median_fragment_length\": %d,\n"
            "  \"nfr_fraction\": %.6f,\n"
            "  \"mononucleosome_fraction\": %.6f,\n"
            "  \"estimated_extsize\": %d,\n"
            "  \"tss_enrichment\": %.4f,\n"
            "  \"scale_factor\": %.8f,\n"
            "  \"called_peaks\": %zu,\n"
            "  \"spans_in_peaks\": %" PRIu64 ",\n"
            "  \"frip\": %.6f\n"
            "}\n",
            assay, cnr_class_str, st.raw_records, st.mapped_primary_records, st.mt_records, mt_frac,
            st.blacklist_dropped, st.spike_raw_fragments, st.spike_dedup_fragments,
            st.primary_raw_fragments, st.dup_fragments, dup_rate, st.dedup_fragments,
            st.discovery_fragments, st.holdout_fragments, st.emitted_spans,
            st.discovery_spans, st.holdout_spans, mean_len, median_len, nfr_frac, mono_frac,
            eff_extsize, tsse, scale, n_peaks, frip_num, frip
        ) < 0) exit(2);
        xclose(fs, out_stats);
    }

    free(ctrl_cfrags);
    dedup_free(&ds);
    dedup_free(&spike_ds);
    contig_set_free(&cs);
    return 0;
}

/* Pool multiple .cfrag snapshots into one combined .cfrag (used for multi-replicate Input/IgG background controls) */
static int cmd_merge_cfrags(int argc, char **argv) {
    const char **in_files = (const char **)xmalloc((size_t)argc * sizeof(char *));
    int nin = 0;
    const char *out_cfrag = "";
    int mode = 0;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--in-cfrags") == 0) { mode = 1; continue; }
        if (strncmp(argv[i], "--", 2) == 0) mode = 0;
        if (strcmp(argv[i], "--out-cfrag") == 0 && i + 1 < argc) out_cfrag = argv[++i];
        else if (mode == 1) in_files[nin++] = argv[i];
    }
    if (nin == 0 || !out_cfrag[0]) {
        fprintf(stderr, "chrom_core merge-cfrags: require --in-cfrags <f1...> --out-cfrag <out.cfrag>\n");
        free(in_files);
        return 2;
    }

    ContigSet cs;
    contig_set_init(&cs);
    SampleStats st;
    memset(&st, 0, sizeof(st));
    double sum_d = 0.0;
    int nd = 0;
    double sum_tsse = 0.0;
    int nt = 0;

    for (int k = 0; k < nin; k++) {
        int est_d = 0;
        double tsse = 0.0;
        load_cfrag_into(in_files[k], &cs, &st, NULL, NULL, &est_d, &tsse, "");
        if (est_d > 0) { sum_d += (double)est_d; nd++; }
        if (tsse > 0.0) { sum_tsse += tsse; nt++; }
    }
    int avg_d = (nd > 0) ? (int)(sum_d / (double)nd + 0.5) : 200;
    double avg_tsse = (nt > 0) ? (sum_tsse / (double)nt) : 0.0;
    save_cfrag(out_cfrag, &cs, &st, avg_d, avg_tsse, NULL, NULL);

    contig_set_free(&cs);
    free(in_files);
    return 0;
}

/* Pool multiple .cfrag snapshots (replicates) for pooled peak calling & group-average normalized bedGraph */
static int cmd_callpeaks(int argc, char **argv) {
    const char **t_files = (const char **)xmalloc((size_t)argc * sizeof(char *));
    const char **c_files = (const char **)xmalloc((size_t)argc * sizeof(char *));
    int nt = 0, nc = 0;
    const char *assay = "chip";
    double gsize = 0.0;
    int extsize = 200;
    double qval = 0.05;
    int broad = 0;
    int nolambda = 0;
    int holdout_mod = 10;
    const char *norm_mode = "spmr";
    double spike_scale = 0.0;
    const char *spike_prefix = "";
    const char *out_bg = "";
    const char *out_peaks = "";

    int mode = 0; /* 1=treat, 2=ctrl */
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--treat-cfrags") == 0 || strcmp(argv[i], "--treat-cfrag") == 0) { mode = 1; continue; }
        if (strcmp(argv[i], "--control-cfrags") == 0 || strcmp(argv[i], "--control-cfrag") == 0) { mode = 2; continue; }
        if (strncmp(argv[i], "--", 2) == 0) mode = 0;
        if (strcmp(argv[i], "--assay") == 0 && i + 1 < argc) assay = argv[++i];
        else if (strcmp(argv[i], "--gsize") == 0 && i + 1 < argc) gsize = atof(argv[++i]);
        else if (strcmp(argv[i], "--extsize") == 0 && i + 1 < argc) extsize = atoi(argv[++i]);
        else if (strcmp(argv[i], "--qval") == 0 && i + 1 < argc) qval = atof(argv[++i]);
        else if (strcmp(argv[i], "--holdout-mod") == 0 && i + 1 < argc) holdout_mod = atoi(argv[++i]);
        else if (strcmp(argv[i], "--norm") == 0 && i + 1 < argc) norm_mode = argv[++i];
        else if (strcmp(argv[i], "--spike-scale") == 0 && i + 1 < argc) spike_scale = atof(argv[++i]);
        else if (strcmp(argv[i], "--spike-prefix") == 0 && i + 1 < argc) spike_prefix = argv[++i];
        else if (strcmp(argv[i], "--broad") == 0) broad = 1;
        else if (strcmp(argv[i], "--nolambda") == 0) nolambda = 1;
        else if (strcmp(argv[i], "--out-bedgraph") == 0 && i + 1 < argc) out_bg = argv[++i];
        else if (strcmp(argv[i], "--out-peaks") == 0 && i + 1 < argc) out_peaks = argv[++i];
        else if (mode == 1) t_files[nt++] = argv[i];
        else if (mode == 2) c_files[nc++] = argv[i];
    }
    if (nt == 0) {
        fprintf(stderr, "chrom_core callpeaks: need at least one --treat-cfrags file\n");
        free(t_files); free(c_files);
        return 2;
    }

    ContigSet t_cs, c_cs;
    contig_set_init(&t_cs);
    SampleStats t_st;
    memset(&t_st, 0, sizeof(t_st));
    double sum_est_d = 0.0;
    int n_est_d = 0;
    for (int k = 0; k < nt; k++) {
        int file_est_d = 0;
        load_cfrag_into(t_files[k], &t_cs, &t_st, NULL, NULL, &file_est_d, NULL, spike_prefix);
        if (file_est_d > 0) {
            sum_est_d += (double)file_est_d;
            n_est_d++;
        }
    }
    int eff_extsize = extsize;
    if (eff_extsize <= 0) {
        eff_extsize = (n_est_d > 0) ? (int)(sum_est_d / (double)n_est_d + 0.5) : 200;
    }
    if (nc > 0) {
        contig_set_init(&c_cs);
        for (int k = 0; k < nc; k++) {
            load_cfrag_into(c_files[k], &c_cs, NULL, NULL, NULL, NULL, NULL, spike_prefix);
        }
    }
    int assay_code = 1;
    if (strcmp(assay, "atac") == 0) assay_code = 0;
    else if (strcmp(assay, "cutandrun") == 0) assay_code = 2;
    int excl_hold = (holdout_mod > 1) ? 1 : 0;
    uint64_t active_sp = excl_hold ? t_st.discovery_spans : t_st.emitted_spans;
    uint64_t active_fr = excl_hold ? t_st.discovery_fragments : t_st.dedup_fragments;
    uint64_t denom_units = (assay_code == 0 || assay_code == 2) ? active_sp : active_fr;
    double scale = 1.0;
    if (strcmp(norm_mode, "spikein") == 0) {
        if (spike_scale > 0.0) {
            scale = spike_scale;
        } else if (t_st.spike_dedup_fragments > 0) {
            scale = 10000.0 / (double)t_st.spike_dedup_fragments;
        } else {
            fprintf(stderr, "chrom_core callpeaks: --norm spikein requires >0 deduplicated spike-in fragments (got 0)\n");
            contig_set_free(&t_cs);
            if (nc > 0) contig_set_free(&c_cs);
            free(t_files);
            free(c_files);
            return 2;
        }
    } else if (strcmp(norm_mode, "cpm") == 0 || strcmp(norm_mode, "spmr") == 0) {
        scale = 1000000.0 / (double)(denom_units > 0 ? denom_units : 1);
    }
    run_pileup_and_peaks(&t_cs, nc > 0 ? &c_cs : NULL, assay_code, gsize, eff_extsize, qval, broad, nolambda, 1, excl_hold, scale, out_bg, out_peaks, NULL);

    contig_set_free(&t_cs);
    if (nc > 0) contig_set_free(&c_cs);
    free(t_files);
    free(c_files);
    return 0;
}

typedef struct {
    int32_t cid;
    uint32_t start0;
    uint32_t end0;
    int rep_id;
    int ncols;
    char strand;
    double score_val;
    double sig_val;
    double p_val;
    double q_val;
    int64_t summit_abs0;
} RepPeak;

static int cmp_rep_peak(const void *a, const void *b) {
    const RepPeak *pa = (const RepPeak *)a;
    const RepPeak *pb = (const RepPeak *)b;
    if (pa->cid != pb->cid) return (pa->cid < pb->cid) ? -1 : 1;
    if (pa->start0 != pb->start0) return (pa->start0 < pb->start0) ? -1 : 1;
    if (pa->end0 != pb->end0) return (pa->end0 < pb->end0) ? -1 : 1;
    return 0;
}

/* Replicate consensus peak merging: union of overlapping peaks supported by >= min_reps replicates */
static int cmd_consensus(int argc, char **argv) {
    const char **peak_files = (const char **)xmalloc((size_t)argc * sizeof(char *));
    int npf = 0;
    int min_reps = 2;
    int merge_gap = 0;
    const char *out_bed = "";
    const char *pooled_bed = "";

    int in_peaks = 0;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--peaks") == 0) { in_peaks = 1; continue; }
        if (strncmp(argv[i], "--", 2) == 0) in_peaks = 0;
        if (strcmp(argv[i], "--min-reps") == 0 && i + 1 < argc) min_reps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--merge-gap") == 0 && i + 1 < argc) merge_gap = atoi(argv[++i]);
        else if (strcmp(argv[i], "--pooled-peaks") == 0 && i + 1 < argc) pooled_bed = argv[++i];
        else if (strcmp(argv[i], "--out-bed") == 0 && i + 1 < argc) out_bed = argv[++i];
        else if (in_peaks) peak_files[npf++] = argv[i];
    }
    if (npf == 0 || !out_bed[0]) {
        fprintf(stderr, "chrom_core consensus: require --peaks <bed...> and --out-bed <bed>\n");
        free(peak_files);
        return 2;
    }
    if (min_reps > npf) min_reps = npf;
    if (min_reps < 1) min_reps = 1;
    if (merge_gap < 0) merge_gap = 0;

    ContigSet cs;
    contig_set_init(&cs);
    RepPeak *all_p = NULL;
    size_t n_all = 0, cap_all = 0;

    for (int r = 0; r < npf; r++) {
        FILE *fp = xopen(peak_files[r], "r");
        char *line = NULL;
        size_t cap = 0;
        while (getline(&line, &cap, fp) > 0) {
            if (line[0] == '#' || line[0] == '\n' || line[0] == '\r' ||
                strncmp(line, "track", 5) == 0 || strncmp(line, "browser", 7) == 0) continue;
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
            if (nf < 3) continue;
            size_t last_l = strlen(f[nf - 1]);
            while (last_l > 0 && (f[nf - 1][last_l - 1] == '\n' || f[nf - 1][last_l - 1] == '\r')) {
                f[nf - 1][--last_l] = '\0';
            }
            int64_t s0 = strtoll(f[1], NULL, 10);
            int64_t e0 = strtoll(f[2], NULL, 10);
            if (s0 < 0 || e0 <= s0 || e0 > (int64_t)UINT32_MAX) continue;
            double sc = (nf >= 5) ? atof(f[4]) : 100.0;
            char st_ch = (nf >= 6 && (f[5][0] == '+' || f[5][0] == '-' || f[5][0] == '.')) ? f[5][0] : '.';
            double sig = (nf >= 7) ? atof(f[6]) : 0.0;
            double pv = (nf >= 8) ? atof(f[7]) : -1.0;
            double qv = (nf >= 9) ? atof(f[8]) : -1.0;
            int64_t sum_abs = -1;
            if (nf >= 10) {
                int64_t rel_s = strtoll(f[9], NULL, 10);
                if (rel_s >= 0) sum_abs = s0 + rel_s;
            }
            int32_t cid = contig_set_add(&cs, f[0], strlen(f[0]), 0, "");
            if (n_all == cap_all) {
                cap_all = safe_grow_cap(cap_all, n_all + 1, sizeof(RepPeak));
                all_p = (RepPeak *)xrealloc(all_p, cap_all * sizeof(RepPeak));
            }
            all_p[n_all].cid = cid;
            all_p[n_all].start0 = (uint32_t)s0;
            all_p[n_all].end0 = (uint32_t)e0;
            all_p[n_all].rep_id = r;
            all_p[n_all].ncols = nf;
            all_p[n_all].strand = st_ch;
            all_p[n_all].score_val = sc;
            all_p[n_all].sig_val = sig;
            all_p[n_all].p_val = pv;
            all_p[n_all].q_val = qv;
            all_p[n_all].summit_abs0 = sum_abs;
            n_all++;
        }
        free(line);
        fclose(fp);
    }

    /* Optional pooled peaks: keep pooled intervals overlapping >= min_reps individual peak files using prefix-max max_end0 */
    if (pooled_bed[0] && n_all > 0) {
        if (n_all > 1) qsort(all_p, n_all, sizeof(RepPeak), cmp_rep_peak);

        size_t n_ctg = cs.count;
        size_t *c_beg = (size_t *)xcalloc(n_ctg, sizeof(size_t));
        size_t *c_end = (size_t *)xcalloc(n_ctg, sizeof(size_t));
        uint32_t *max_end0 = (uint32_t *)xmalloc(n_all * sizeof(uint32_t));
        size_t pos = 0;
        while (pos < n_all) {
            int32_t cid = all_p[pos].cid;
            size_t p2 = pos;
            uint32_t cur_mx = 0;
            while (p2 < n_all && all_p[p2].cid == cid) {
                if (all_p[p2].end0 > cur_mx) cur_mx = all_p[p2].end0;
                max_end0[p2] = cur_mx;
                p2++;
            }
            if (cid >= 0 && (size_t)cid < n_ctg) {
                c_beg[cid] = pos;
                c_end[cid] = p2;
            }
            pos = p2;
        }

        FILE *fp = xopen(pooled_bed, "r");
        FILE *fo = xopen(out_bed, "w");
        uint8_t *seen_rep = (uint8_t *)xmalloc((size_t)npf);
        char *line = NULL;
        size_t cap = 0;
        size_t emitted = 0;
        while (getline(&line, &cap, fp) > 0) {
            if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
            char *orig = strdup(line);
            if (!orig) exit(2);
            char *tab1 = strchr(line, '\t');
            char *tab2 = tab1 ? strchr(tab1 + 1, '\t') : NULL;
            if (!tab1 || !tab2) { free(orig); continue; }
            int32_t cid = contig_set_find(&cs, line, (size_t)(tab1 - line));
            uint32_t s0 = (uint32_t)strtoul(tab1 + 1, NULL, 10);
            uint32_t e0 = (uint32_t)strtoul(tab2 + 1, NULL, 10);
            if (cid >= 0 && (size_t)cid < n_ctg && e0 > s0 && c_beg[cid] < c_end[cid]) {
                memset(seen_rep, 0, (size_t)npf);
                /* Binary search first RepPeak on cid with prefix-maximum max_end0 > s0 */
                size_t lo = c_beg[cid], hi = c_end[cid];
                while (lo < hi) {
                    size_t mid = lo + (hi - lo) / 2;
                    if (max_end0[mid] <= s0) lo = mid + 1;
                    else hi = mid;
                }
                uint64_t len_pool = (uint64_t)(e0 - s0);
                int nrep_hit = 0;
                for (size_t k = lo; k < c_end[cid] && all_p[k].start0 < e0; k++) {
                    if (all_p[k].end0 > s0 && !seen_rep[all_p[k].rep_id]) {
                        uint32_t ov_s = (all_p[k].start0 > s0) ? all_p[k].start0 : s0;
                        uint32_t ov_e = (all_p[k].end0 < e0) ? all_p[k].end0 : e0;
                        if (ov_e > ov_s) {
                            uint64_t ov = (uint64_t)(ov_e - ov_s);
                            uint64_t len_rep = (uint64_t)(all_p[k].end0 - all_p[k].start0);
                            uint64_t min_l = (len_pool < len_rep) ? len_pool : len_rep;
                            /* ENCODE naive overlap: >=50% of the shorter interval */
                            if (ov * 2ULL >= min_l) {
                                seen_rep[all_p[k].rep_id] = 1;
                                nrep_hit++;
                            }
                        }
                    }
                }
                if (nrep_hit >= min_reps) {
                    emitted++;
                    char *f[11];
                    int nf = 0;
                    char *p = orig;
                    while (nf < 10) {
                        char *t = strchr(p, '\t');
                        f[nf++] = p;
                        if (!t) break;
                        *t = '\0';
                        p = t + 1;
                    }
                    if (nf >= 4) {
                        size_t ll = strlen(f[nf - 1]);
                        while (ll > 0 && (f[nf - 1][ll - 1] == '\n' || f[nf - 1][ll - 1] == '\r')) f[nf - 1][--ll] = '\0';
                        fprintf(fo, "%s\t%s\t%s\tconsensus_peak_%zu", f[0], f[1], f[2], emitted);
                        for (int col = 4; col < nf; col++) fprintf(fo, "\t%s", f[col]);
                        fprintf(fo, "\n");
                    }
                }
            }
            free(orig);
        }
        free(line);
        free(seen_rep);
        free(c_beg);
        free(c_end);
        free(max_end0);
        fclose(fp);
        xclose(fo, out_bed);
        free(all_p);
        contig_set_free(&cs);
        free(peak_files);
        return 0;
    }

    if (n_all > 1) qsort(all_p, n_all, sizeof(RepPeak), cmp_rep_peak);
    FILE *fo = xopen(out_bed, "w");
    uint8_t *seen_rep = (uint8_t *)xmalloc((size_t)npf);
    size_t i = 0, emitted = 0;
    while (i < n_all) {
        int32_t cid = all_p[i].cid;
        uint32_t cs0 = all_p[i].start0;
        uint32_t ce0 = all_p[i].end0;
        double max_sc = all_p[i].score_val;
        double max_sig = all_p[i].sig_val;
        double max_p = all_p[i].p_val;
        double max_q = all_p[i].q_val;
        int max_ncols = all_p[i].ncols;
        char best_strand = all_p[i].strand;
        size_t best_k = i;

        memset(seen_rep, 0, (size_t)npf);
        seen_rep[all_p[i].rep_id] = 1;
        size_t j = i + 1;
        while (j < n_all && all_p[j].cid == cid && (uint64_t)all_p[j].start0 <= (uint64_t)ce0 + (uint64_t)merge_gap) {
            if (min_reps >= 2 && merge_gap == 0) {
                uint32_t ov_s = (all_p[j].start0 > cs0) ? all_p[j].start0 : cs0;
                uint32_t ov_e = (all_p[j].end0 < ce0) ? all_p[j].end0 : ce0;
                uint64_t ov = (ov_e > ov_s) ? (uint64_t)(ov_e - ov_s) : 0ULL;
                uint64_t len_c = (uint64_t)(ce0 - cs0);
                uint64_t len_r = (uint64_t)(all_p[j].end0 - all_p[j].start0);
                uint64_t min_l = (len_c < len_r) ? len_c : len_r;
                if (ov * 2ULL < min_l) break;
            }
            if (all_p[j].end0 > ce0) ce0 = all_p[j].end0;
            if (all_p[j].score_val > max_sc) max_sc = all_p[j].score_val;
            if (all_p[j].sig_val > max_sig) max_sig = all_p[j].sig_val;
            if (all_p[j].p_val > max_p) max_p = all_p[j].p_val;
            if (all_p[j].q_val > max_q) max_q = all_p[j].q_val;
            if (all_p[j].ncols > max_ncols) max_ncols = all_p[j].ncols;
            if (all_p[j].q_val > all_p[best_k].q_val ||
                (all_p[j].q_val == all_p[best_k].q_val && all_p[j].score_val > all_p[best_k].score_val)) {
                best_k = j;
                best_strand = all_p[j].strand;
            }
            seen_rep[all_p[j].rep_id] = 1;
            j++;
        }
        int nrep_hit = 0;
        for (int r = 0; r < npf; r++) if (seen_rep[r]) nrep_hit++;
        if (nrep_hit >= min_reps) {
            emitted++;
            int sc_i = (int)(max_sc + 0.5);
            if (sc_i > 1000) sc_i = 1000;
            if (sc_i < 1) sc_i = 1;
            if (max_ncols >= 10) {
                int64_t sum_abs = all_p[best_k].summit_abs0;
                uint32_t sum0 = (sum_abs >= (int64_t)cs0 && sum_abs < (int64_t)ce0)
                    ? (uint32_t)sum_abs
                    : (cs0 + (ce0 - cs0) / 2u);
                uint32_t rel_sum = sum0 - cs0;
                if (fprintf(fo, "%s\t%u\t%u\tconsensus_peak_%zu\t%d\t%c\t%.5f\t%.5f\t%.5f\t%u\n",
                            cs.items[cid].name, cs0, ce0, emitted, sc_i, best_strand,
                            max_sig, max_p, max_q, rel_sum) < 0) exit(2);
            } else if (max_ncols == 9) {
                if (fprintf(fo, "%s\t%u\t%u\tconsensus_peak_%zu\t%d\t%c\t%.5f\t%.5f\t%.5f\n",
                            cs.items[cid].name, cs0, ce0, emitted, sc_i, best_strand,
                            max_sig, max_p, max_q) < 0) exit(2);
            } else {
                if (fprintf(fo, "%s\t%u\t%u\tconsensus_peak_%zu\t%d\t%c\n",
                            cs.items[cid].name, cs0, ce0, emitted, sc_i, best_strand) < 0) exit(2);
            }
        }
        i = j;
    }
    free(seen_rep);
    xclose(fo, out_bed);
    free(all_p);
    contig_set_free(&cs);
    free(peak_files);
    return 0;
}

typedef struct {
    int32_t cid;
    uint32_t start0;
    uint32_t end0;
    char *peak_id;
} ConsensusPeak;

typedef struct {
    uint32_t start0;
    uint32_t end0;
    uint32_t max_end0;
    size_t pk_row;
} ContigPeakEntry;

static int cmp_contig_peak_entry(const void *a, const void *b) {
    const ContigPeakEntry *pa = (const ContigPeakEntry *)a;
    const ContigPeakEntry *pb = (const ContigPeakEntry *)b;
    if (pa->start0 != pb->start0) return (pa->start0 < pb->start0) ? -1 : 1;
    if (pa->end0 != pb->end0) return (pa->end0 < pb->end0) ? -1 : 1;
    return (pa->pk_row < pb->pk_row) ? -1 : (pa->pk_row > pb->pk_row ? 1 : 0);
}

static int is_matrix_option_flag(const char *arg) {
    return strcmp(arg, "--peaks") == 0 ||
           strcmp(arg, "--cfrags") == 0 ||
           strcmp(arg, "--sample-ids") == 0 ||
           strcmp(arg, "--out-counts") == 0 ||
           strcmp(arg, "--out-holdout") == 0 ||
           strcmp(arg, "--out-frip") == 0 ||
           strcmp(arg, "--holdout-mod") == 0;
}

/* Build Consensus-Peak x Sample fragment count matrix (discovery + 10% holdout) + per-sample FRiP */
static int cmd_matrix(int argc, char **argv) {
    const char *peaks_bed = "";
    const char **cfrags = (const char **)xmalloc((size_t)argc * sizeof(char *));
    const char **sids = (const char **)xmalloc((size_t)argc * sizeof(char *));
    int nc = 0, ns = 0;
    const char *out_counts = "";
    const char *out_holdout = "";
    const char *out_frip = "";
    int holdout_mod = 10;

    int mode = 0;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--cfrags") == 0) { mode = 1; continue; }
        if (strcmp(argv[i], "--sample-ids") == 0) { mode = 2; continue; }
        if (is_matrix_option_flag(argv[i])) mode = 0;
        if (strcmp(argv[i], "--peaks") == 0 && i + 1 < argc) peaks_bed = argv[++i];
        else if (strcmp(argv[i], "--out-counts") == 0 && i + 1 < argc) out_counts = argv[++i];
        else if (strcmp(argv[i], "--out-holdout") == 0 && i + 1 < argc) out_holdout = argv[++i];
        else if (strcmp(argv[i], "--out-frip") == 0 && i + 1 < argc) out_frip = argv[++i];
        else if (strcmp(argv[i], "--holdout-mod") == 0 && i + 1 < argc) holdout_mod = atoi(argv[++i]);
        else if (mode == 1) {
            if (strncmp(argv[i], "--", 2) == 0) {
                fprintf(stderr, "chrom_core matrix: unexpected flag '%s' in --cfrags\n", argv[i]);
                free(cfrags); free(sids);
                return 2;
            }
            cfrags[nc++] = argv[i];
        } else if (mode == 2) {
            if (argv[i][0] == '-' || strchr(argv[i], '/') != NULL || strchr(argv[i], '\t') != NULL || strchr(argv[i], '\n') != NULL) {
                fprintf(stderr, "chrom_core matrix: unsafe sample_id '%s'\n", argv[i]);
                free(cfrags); free(sids);
                return 2;
            }
            sids[ns++] = argv[i];
        }
    }
    if (!peaks_bed[0] || nc == 0 || nc != ns || !out_counts[0]) {
        fprintf(stderr, "chrom_core matrix: require --peaks <bed> --cfrags <...> --sample-ids <...> --out-counts <tsv>\n");
        free(cfrags); free(sids);
        return 2;
    }

    ContigSet ref_cs;
    contig_set_init(&ref_cs);
    ConsensusPeak *pks = NULL;
    size_t npk = 0, cap_pk = 0;

    FILE *fp = xopen(peaks_bed, "r");
    char *line = NULL;
    size_t lcap = 0;
    while (getline(&line, &lcap, fp) > 0) {
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r' ||
            strncmp(line, "track", 5) == 0 || strncmp(line, "browser", 7) == 0) continue;
        char *f[5];
        int nf = 0;
        char *p = line;
        while (nf < 5) {
            char *t = strchr(p, '\t');
            f[nf++] = p;
            if (!t) break;
            *t = '\0';
            p = t + 1;
        }
        if (nf < 3) continue;
        int64_t s0_raw = strtoll(f[1], NULL, 10);
        int64_t e0_raw = strtoll(f[2], NULL, 10);
        if (s0_raw < 0 || e0_raw <= s0_raw || e0_raw > (int64_t)UINT32_MAX) continue;
        uint32_t s0 = (uint32_t)s0_raw;
        uint32_t e0 = (uint32_t)e0_raw;
        int32_t cid = contig_set_add(&ref_cs, f[0], strlen(f[0]), 0, "");
        char pid_buf[256];
        if (nf >= 4 && f[3][0] != '\0' && f[3][0] != '.') {
            size_t pl = strlen(f[3]);
            while (pl > 0 && (f[3][pl - 1] == '\n' || f[3][pl - 1] == '\r')) f[3][--pl] = '\0';
            if (pl > 0 && strcmp(f[3], ".") != 0) snprintf(pid_buf, sizeof(pid_buf), "%s", f[3]);
            else snprintf(pid_buf, sizeof(pid_buf), "peak_%zu", npk + 1);
        } else {
            snprintf(pid_buf, sizeof(pid_buf), "peak_%zu", npk + 1);
        }
        if (npk == cap_pk) {
            cap_pk = safe_grow_cap(cap_pk, npk + 1, sizeof(ConsensusPeak));
            pks = (ConsensusPeak *)xrealloc(pks, cap_pk * sizeof(ConsensusPeak));
        }
        pks[npk].cid = cid;
        pks[npk].start0 = s0;
        pks[npk].end0 = e0;
        pks[npk].peak_id = strdup(pid_buf);
        if (!pks[npk].peak_id) exit(2);
        npk++;
    }
    free(line);
    fclose(fp);

    /* Index peaks per contig, sort explicitly by (start0, end0), and compute prefix-maximum max_end0 */
    size_t n_ref_ctg = ref_cs.count;
    ContigPeakEntry **ctg_pk = (ContigPeakEntry **)xcalloc(n_ref_ctg ? n_ref_ctg : 1, sizeof(ContigPeakEntry *));
    size_t *ctg_pk_cnt = (size_t *)xcalloc(n_ref_ctg ? n_ref_ctg : 1, sizeof(size_t));
    for (size_t k = 0; k < npk; k++) ctg_pk_cnt[pks[k].cid]++;
    for (size_t c = 0; c < n_ref_ctg; c++) {
        if (ctg_pk_cnt[c] > 0) ctg_pk[c] = (ContigPeakEntry *)xmalloc(ctg_pk_cnt[c] * sizeof(ContigPeakEntry));
        ctg_pk_cnt[c] = 0;
    }
    for (size_t k = 0; k < npk; k++) {
        int32_t c = pks[k].cid;
        size_t idx = ctg_pk_cnt[c]++;
        ctg_pk[c][idx].start0 = pks[k].start0;
        ctg_pk[c][idx].end0 = pks[k].end0;
        ctg_pk[c][idx].max_end0 = pks[k].end0;
        ctg_pk[c][idx].pk_row = k;
    }
    for (size_t c = 0; c < n_ref_ctg; c++) {
        size_t m = ctg_pk_cnt[c];
        if (m > 1) qsort(ctg_pk[c], m, sizeof(ContigPeakEntry), cmp_contig_peak_entry);
        uint32_t cur_mx = 0;
        for (size_t j = 0; j < m; j++) {
            if (ctg_pk[c][j].end0 > cur_mx) cur_mx = ctg_pk[c][j].end0;
            ctg_pk[c][j].max_end0 = cur_mx;
        }
    }

    size_t mat_cells = safe_grow_cap(1, (npk ? npk : 1) * (size_t)nc, sizeof(uint64_t));
    (void)mat_cells;
    uint64_t *mat_disc = (uint64_t *)xcalloc((npk ? npk : 1) * (size_t)nc, sizeof(uint64_t));
    uint64_t *mat_hold = (uint64_t *)xcalloc((npk ? npk : 1) * (size_t)nc, sizeof(uint64_t));
    uint64_t *samp_total = (uint64_t *)xcalloc((size_t)nc, sizeof(uint64_t));
    uint64_t *samp_in_pk = (uint64_t *)xcalloc((size_t)nc, sizeof(uint64_t));
    int excl_hold = (holdout_mod > 1) ? 1 : 0;

    /* Process one sample .cfrag at a time (bounded RAM) and parallelize across contigs within each sample */
    for (int s = 0; s < nc; s++) {
        ContigSet scs;
        contig_set_init(&scs);
        SampleStats sst;
        memset(&sst, 0, sizeof(sst));
        load_cfrag_into(cfrags[s], &scs, &sst, NULL, NULL, NULL, NULL, "");
        samp_total[s] = excl_hold ? sst.discovery_spans : sst.emitted_spans;
        int cfrag_has_hold = (sst.holdout_spans > 0 || sst.discovery_spans > 0) && (sst.holdout_spans > 0);

        uint64_t in_pk_s = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(+:in_pk_s)
#endif
        for (size_t ci = 0; ci < scs.count; ci++) {
            const ChromContig *sctg = &scs.items[ci];
            if (sctg->is_mt || sctg->is_spike || sctg->n_spans == 0) continue;
            int32_t rcid = contig_set_find(&ref_cs, sctg->name, strlen(sctg->name));
            if (rcid < 0 || ctg_pk_cnt[rcid] == 0) continue;
            const ContigPeakEntry *entries = ctg_pk[rcid];
            size_t m = ctg_pk_cnt[rcid];
            uint64_t ctg_h = fnv1a64(sctg->name, strlen(sctg->name));

            for (size_t j = 0; j < sctg->n_spans; j++) {
                uint32_t fs = sctg->spans[j].start0;
                uint32_t fe = sctg->spans[j].end0;
                uint32_t meta = sctg->spans[j].meta;
                int is_cont = (j > 0 && (meta & SPAN_PAIR_CONT) != 0);
                uint32_t prev_fs = is_cont ? sctg->spans[j - 1].start0 : 0u;
                uint32_t prev_fe = is_cont ? sctg->spans[j - 1].end0 : 0u;

                int is_hold = 0;
                if (excl_hold) {
                    if (cfrag_has_hold || (meta & SPAN_HOLDOUT)) {
                        is_hold = (meta & SPAN_HOLDOUT) ? 1 : 0;
                    } else {
                        /* Fallback deterministic molecule hash if cfrag was built with --holdout-mod 0 */
                        uint32_t key_s = is_cont ? prev_fs : fs;
                        uint32_t key_e = fe;
                        uint64_t h = splitmix64(ctg_h ^ ((uint64_t)key_s << 21) ^ (uint64_t)key_e ^ 0x9e3779b97f4a7c15ULL);
                        is_hold = ((h % (uint64_t)holdout_mod) == 0ULL) ? 1 : 0;
                    }
                }

                /* Binary search first peak entry with prefix-maximum max_end0 > fs */
                size_t lo = 0, hi = m;
                while (lo < hi) {
                    size_t mid = lo + (hi - lo) / 2;
                    if (entries[mid].max_end0 <= fs) lo = mid + 1;
                    else hi = mid;
                }
                int hit_any = 0;
                for (size_t u = lo; u < m && entries[u].start0 < fe; u++) {
                    if (entries[u].end0 > fs) {
                        hit_any = 1;
                        /* Do not double-count the same wide paired molecule if its first cutsite already hit peak u */
                        if (is_cont && entries[u].start0 < prev_fe && entries[u].end0 > prev_fs) {
                            continue;
                        }
                        size_t pk_row = entries[u].pk_row;
                        if (is_hold) mat_hold[pk_row * (size_t)nc + (size_t)s]++;
                        else mat_disc[pk_row * (size_t)nc + (size_t)s]++;
                    }
                }
                if (hit_any && (!excl_hold || !is_hold)) in_pk_s++;
            }
        }
        samp_in_pk[s] = in_pk_s;
        contig_set_free(&scs);
    }

    /* Emit strictly the discovery partition to --out-counts so primary DE & peak selection never touch holdout */
    FILE *fc = xopen(out_counts, "w");
    fprintf(fc, "peak_id\tchrom\tstart\tend");
    for (int s = 0; s < nc; s++) fprintf(fc, "\t%s", sids[s]);
    fprintf(fc, "\n");
    for (size_t k = 0; k < npk; k++) {
        fprintf(fc, "%s\t%s\t%u\t%u", pks[k].peak_id, ref_cs.items[pks[k].cid].name, pks[k].start0, pks[k].end0);
        for (int s = 0; s < nc; s++) {
            fprintf(fc, "\t%" PRIu64, mat_disc[k * (size_t)nc + (size_t)s]);
        }
        fprintf(fc, "\n");
    }
    xclose(fc, out_counts);

    if (out_holdout[0]) {
        FILE *fh = xopen(out_holdout, "w");
        fprintf(fh, "peak_id\tpartition");
        for (int s = 0; s < nc; s++) fprintf(fh, "\t%s", sids[s]);
        fprintf(fh, "\n");
        for (size_t k = 0; k < npk; k++) {
            fprintf(fh, "%s\tdiscovery", pks[k].peak_id);
            for (int s = 0; s < nc; s++) fprintf(fh, "\t%" PRIu64, mat_disc[k * (size_t)nc + (size_t)s]);
            fprintf(fh, "\n");
            fprintf(fh, "%s\tholdout", pks[k].peak_id);
            for (int s = 0; s < nc; s++) fprintf(fh, "\t%" PRIu64, mat_hold[k * (size_t)nc + (size_t)s]);
            fprintf(fh, "\n");
        }
        xclose(fh, out_holdout);
    }

    if (out_frip[0]) {
        FILE *ff = xopen(out_frip, "w");
        fprintf(ff, "sample_id\temitted_spans\tspans_in_consensus_peaks\tconsensus_frip\n");
        for (int s = 0; s < nc; s++) {
            double fr = samp_total[s] > 0 ? ((double)samp_in_pk[s] / (double)samp_total[s]) : 0.0;
            fprintf(ff, "%s\t%" PRIu64 "\t%" PRIu64 "\t%.6f\n", sids[s], samp_total[s], samp_in_pk[s], fr);
        }
        xclose(ff, out_frip);
    }

    for (size_t c = 0; c < n_ref_ctg; c++) free(ctg_pk[c]);
    free(ctg_pk);
    free(ctg_pk_cnt);
    for (size_t k = 0; k < npk; k++) free(pks[k].peak_id);
    free(pks);
    free(mat_disc);
    free(mat_hold);
    free(samp_total);
    free(samp_in_pk);
    contig_set_free(&ref_cs);
    free(cfrags);
    free(sids);
    return 0;
}

/* Accumulate WIG/bedGraph interval [s0, e0) onto a bounded contig tile [tile_b0, tile_b1) using 64-bit bin math */
static void add_wig_interval_tiled(
    double *tile_bins,
    size_t tile_b0,
    size_t tile_b1,
    uint32_t clen,
    uint32_t bin_sz,
    int64_t s0,
    int64_t e0,
    double val_scaled
) {
    if (tile_b1 <= tile_b0 || val_scaled == 0.0) return;
    if (s0 < 0) s0 = 0;
    if (e0 > (int64_t)clen) e0 = (int64_t)clen;
    if (e0 <= s0) return;

    uint64_t b0 = (uint64_t)s0 / (uint64_t)bin_sz;
    uint64_t b1 = (uint64_t)(e0 - 1) / (uint64_t)bin_sz;
    if (b1 < (uint64_t)tile_b0 || b0 >= (uint64_t)tile_b1) return;
    size_t lo = (b0 > (uint64_t)tile_b0) ? (size_t)b0 : tile_b0;
    size_t hi = (b1 < (uint64_t)(tile_b1 - 1)) ? (size_t)b1 : (tile_b1 - 1);

    for (size_t b = lo; b <= hi; b++) {
        uint64_t bs64 = (uint64_t)b * (uint64_t)bin_sz;
        uint64_t be64 = bs64 + (uint64_t)bin_sz;
        if (be64 > (uint64_t)clen) be64 = (uint64_t)clen;
        uint64_t ov_s = ((uint64_t)s0 > bs64) ? (uint64_t)s0 : bs64;
        uint64_t ov_e = ((uint64_t)e0 < be64) ? (uint64_t)e0 : be64;
        if (ov_e > ov_s && be64 > bs64) {
            tile_bins[b - tile_b0] += val_scaled * ((double)(ov_e - ov_s) / (double)(be64 - bs64));
        }
    }
}

static const char *parse_wig_kv(const char *line, const char *key, size_t *out_len) {
    size_t klen = strlen(key);
    const char *p = strstr(line, key);
    if (!p) return NULL;
    p += klen;
    const char *e = p;
    while (*e && *e != ' ' && *e != '\t' && *e != '\n' && *e != '\r') e++;
    *out_len = (size_t)(e - p);
    return p;
}

typedef struct {
    int32_t cid;
    size_t tile_b0;
    size_t tile_b1;
    size_t buf_off;
} AvgWigSlice;

/* Stream and average replicate WIG/bedGraph files into a binned bedGraph within <=128 MB RAM */
static int cmd_avg_wig(int argc, char **argv) {
    const char *cs_path = "";
    const char *out_bg = "";
    uint32_t bin_sz = 50;
    const char **wigs = (const char **)xmalloc((size_t)argc * sizeof(char *));
    int nw = 0;
    int in_wigs = 0;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--wigs") == 0) { in_wigs = 1; continue; }
        if (strncmp(argv[i], "--", 2) == 0) in_wigs = 0;
        if (strcmp(argv[i], "--chrom-sizes") == 0 && i + 1 < argc) cs_path = argv[++i];
        else if (strcmp(argv[i], "--bin-size") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            bin_sz = (v >= 1) ? (uint32_t)v : 50u;
        }
        else if (strcmp(argv[i], "--out-bedgraph") == 0 && i + 1 < argc) out_bg = argv[++i];
        else if (in_wigs) wigs[nw++] = argv[i];
    }
    if (!cs_path[0] || nw == 0 || !out_bg[0]) {
        fprintf(stderr, "chrom_core avg-wig: require --chrom-sizes <tsv> --wigs <w1...> --out-bedgraph <bdg>\n");
        free(wigs);
        return 2;
    }

    ContigSet cs;
    contig_set_init(&cs);
    FILE *fcs = xopen(cs_path, "r");
    char *line = NULL;
    size_t cap = 0;
    while (getline(&line, &cap, fcs) > 0) {
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
        char *tab = strchr(line, '\t');
        if (!tab) continue;
        int64_t ln = strtoll(tab + 1, NULL, 10);
        if (ln > 0 && ln <= (int64_t)UINT32_MAX) {
            contig_set_add(&cs, line, (size_t)(tab - line), (uint32_t)ln, "");
        }
    }
    fclose(fcs);

    size_t n_ctg = cs.count;
    ContigNameIdx *ord = (ContigNameIdx *)xmalloc((n_ctg ? n_ctg : 1) * sizeof(ContigNameIdx));
    for (size_t i = 0; i < n_ctg; i++) {
        ord[i].idx = i;
        ord[i].name = cs.items[i].name;
    }
    if (n_ctg > 1) qsort(ord, n_ctg, sizeof(ContigNameIdx), cmp_contig_name_idx);

    /* Partition sorted contigs into <=16M-bin (128 MB) batches so even bin_sz=1 on 3.2 Gb uses <=128 MB */
    const size_t max_batch_bins = 16777216u;
    AvgWigSlice *slices = NULL;
    size_t n_slices = 0, cap_slices = 0;
    for (size_t oi = 0; oi < n_ctg; oi++) {
        size_t c = ord[oi].idx;
        uint32_t clen = cs.items[c].length;
        if (clen == 0) continue;
        size_t tot_b = (size_t)(((uint64_t)clen + (uint64_t)bin_sz - 1ULL) / (uint64_t)bin_sz);
        size_t tb0 = 0;
        while (tb0 < tot_b) {
            size_t tb1 = tb0 + max_batch_bins;
            if (tb1 > tot_b) tb1 = tot_b;
            if (n_slices == cap_slices) {
                cap_slices = safe_grow_cap(cap_slices, n_slices + 1, sizeof(AvgWigSlice));
                slices = (AvgWigSlice *)xrealloc(slices, cap_slices * sizeof(AvgWigSlice));
            }
            slices[n_slices].cid = (int32_t)c;
            slices[n_slices].tile_b0 = tb0;
            slices[n_slices].tile_b1 = tb1;
            slices[n_slices].buf_off = 0;
            n_slices++;
            tb0 = tb1;
        }
    }

    FILE *fo = xopen(out_bg, "w");
    static char obuf[1 << 20];
    setvbuf(fo, obuf, _IOFBF, sizeof(obuf));

    int32_t *cid_first_sl = (int32_t *)xmalloc((n_ctg ? n_ctg : 1) * sizeof(int32_t));
    int32_t *cid_last_sl = (int32_t *)xmalloc((n_ctg ? n_ctg : 1) * sizeof(int32_t));
    double inv_nw = 1.0 / (double)nw;
    static char wbuf[1 << 20];

    size_t s_idx = 0;
    while (s_idx < n_slices) {
        size_t s_end = s_idx;
        size_t batch_bins = 0;
        while (s_end < n_slices) {
            size_t sl_bins = slices[s_end].tile_b1 - slices[s_end].tile_b0;
            if (s_end > s_idx && batch_bins + sl_bins > max_batch_bins) break;
            slices[s_end].buf_off = batch_bins;
            batch_bins += sl_bins;
            s_end++;
        }

        for (size_t c = 0; c < n_ctg; c++) { cid_first_sl[c] = -1; cid_last_sl[c] = -1; }
        for (size_t u = s_idx; u < s_end; u++) {
            int32_t c = slices[u].cid;
            if (cid_first_sl[c] < 0) cid_first_sl[c] = (int32_t)u;
            cid_last_sl[c] = (int32_t)u;
        }

        double *batch_buf = (double *)xcalloc(batch_bins ? batch_bins : 1, sizeof(double));

        for (int w = 0; w < nw; w++) {
            FILE *fw = xopen(wigs[w], "r");
            setvbuf(fw, wbuf, _IOFBF, sizeof(wbuf));
            int32_t cur_cid = -1;
            int wig_mode = 0;
            int64_t cur_pos0 = 0;
            int64_t cur_step = 1;
            int64_t cur_span = 1;

            while (getline(&line, &cap, fw) > 0) {
                char c0 = line[0];
                if (c0 == '#' || c0 == '\n' || c0 == '\r') continue;
                if (c0 == 'f' && strncmp(line, "fixedStep", 9) == 0) {
                    size_t cl = 0, sl = 0, stl = 0, spl = 0;
                    const char *cp = parse_wig_kv(line, "chrom=", &cl);
                    const char *sp = parse_wig_kv(line, "start=", &sl);
                    const char *stp = parse_wig_kv(line, "step=", &stl);
                    const char *spp = parse_wig_kv(line, "span=", &spl);
                    cur_cid = (cp && cl > 0) ? contig_set_find(&cs, cp, cl) : -1;
                    cur_pos0 = sp ? (strtoll(sp, NULL, 10) - 1) : 0;
                    cur_step = stp ? strtoll(stp, NULL, 10) : 1;
                    cur_span = spp ? strtoll(spp, NULL, 10) : cur_step;
                    if (cur_span < 1) cur_span = 1;
                    wig_mode = 1;
                    continue;
                }
                if (c0 == 'v' && strncmp(line, "variableStep", 12) == 0) {
                    size_t cl = 0, spl = 0;
                    const char *cp = parse_wig_kv(line, "chrom=", &cl);
                    const char *spp = parse_wig_kv(line, "span=", &spl);
                    cur_cid = (cp && cl > 0) ? contig_set_find(&cs, cp, cl) : -1;
                    cur_span = spp ? strtoll(spp, NULL, 10) : 1;
                    if (cur_span < 1) cur_span = 1;
                    wig_mode = 2;
                    continue;
                }
                if ((c0 == 't' && strncmp(line, "track", 5) == 0) || (c0 == 'b' && strncmp(line, "browser", 7) == 0)) {
                    continue;
                }

                char *t1 = strchr(line, '\t');
                if (t1) {
                    char *t2 = strchr(t1 + 1, '\t');
                    if (t2) {
                        char *t3 = strchr(t2 + 1, '\t');
                        if (t3) {
                            wig_mode = 0;
                            int32_t cid = contig_set_find(&cs, line, (size_t)(t1 - line));
                            if (cid >= 0 && cid_first_sl[cid] >= 0) {
                                int64_t s0 = strtoll(t1 + 1, NULL, 10);
                                int64_t e0 = strtoll(t2 + 1, NULL, 10);
                                double val = strtod(t3 + 1, NULL) * inv_nw;
                                for (int32_t u = cid_first_sl[cid]; u <= cid_last_sl[cid]; u++) {
                                    add_wig_interval_tiled(
                                        batch_buf + slices[u].buf_off,
                                        slices[u].tile_b0,
                                        slices[u].tile_b1,
                                        cs.items[cid].length,
                                        bin_sz,
                                        s0,
                                        e0,
                                        val
                                    );
                                }
                            }
                            continue;
                        }
                    }
                    if (wig_mode == 2 && cur_cid >= 0 && cid_first_sl[cur_cid] >= 0) {
                        int64_t p0 = strtoll(line, NULL, 10) - 1;
                        double val = strtod(t1 + 1, NULL) * inv_nw;
                        for (int32_t u = cid_first_sl[cur_cid]; u <= cid_last_sl[cur_cid]; u++) {
                            add_wig_interval_tiled(
                                batch_buf + slices[u].buf_off,
                                slices[u].tile_b0,
                                slices[u].tile_b1,
                                cs.items[cur_cid].length,
                                bin_sz,
                                p0,
                                p0 + cur_span,
                                val
                            );
                        }
                    }
                } else if (wig_mode == 1 && cur_cid >= 0) {
                    if (cid_first_sl[cur_cid] >= 0) {
                        double val = strtod(line, NULL) * inv_nw;
                        for (int32_t u = cid_first_sl[cur_cid]; u <= cid_last_sl[cur_cid]; u++) {
                            add_wig_interval_tiled(
                                batch_buf + slices[u].buf_off,
                                slices[u].tile_b0,
                                slices[u].tile_b1,
                                cs.items[cur_cid].length,
                                bin_sz,
                                cur_pos0,
                                cur_pos0 + cur_span,
                                val
                            );
                        }
                    }
                    cur_pos0 += cur_step;
                }
            }
            fclose(fw);
        }

        for (size_t u = s_idx; u < s_end; u++) {
            int32_t c = slices[u].cid;
            const double *arr = batch_buf + slices[u].buf_off;
            size_t m = slices[u].tile_b1 - slices[u].tile_b0;
            size_t b0_off = slices[u].tile_b0;
            uint32_t clen = cs.items[c].length;
            const char *cname = cs.items[c].name;
            size_t b = 0;
            while (b < m) {
                double v = arr[b];
                if (fabs(v) <= 1e-9) { b++; continue; }
                size_t b_end = b + 1;
                while (b_end < m && fabs(arr[b_end] - v) <= 1e-9) b_end++;
                uint64_t s0_64 = (uint64_t)(b0_off + b) * (uint64_t)bin_sz;
                uint64_t e0_64 = (uint64_t)(b0_off + b_end) * (uint64_t)bin_sz;
                if (e0_64 > (uint64_t)clen) e0_64 = (uint64_t)clen;
                if (e0_64 > s0_64) {
                    if (fprintf(fo, "%s\t%u\t%u\t%.6g\n", cname, (uint32_t)s0_64, (uint32_t)e0_64, v) < 0) exit(2);
                }
                b = b_end;
            }
        }

        free(batch_buf);
        s_idx = s_end;
    }

    xclose(fo, out_bg);
    free(line);
    free(cid_first_sl);
    free(cid_last_sl);
    free(slices);
    free(ord);
    contig_set_free(&cs);
    free(wigs);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2 || strcmp(argv[1], "--help") == 0 || strcmp(argv[1], "-h") == 0) {
        fprintf(stderr,
            "Usage: chrom_core <subcommand> [options]\n"
            "  stream        Stream unsorted or coordinate-sorted SAM -> PCR dedup, shift, bedGraph, peaks, .cfrag\n"
            "  merge-cfrags  Pool multiple .cfrag snapshots into a single combined .cfrag\n"
            "  callpeaks     Pool replicate .cfrag files -> pooled narrowPeak/broadPeak & normalized bedGraph\n"
            "  consensus     Merge replicate narrowPeak/broadPeak files with >= min-reps support\n"
            "  matrix        Accumulate sample x consensus-peak count matrix + 10%% holdout split + FRiP\n"
            "  avg-wig       Stream and average replicate WIG/bedGraph files into binned bedGraph\n"
        );
        return (argc < 2) ? 2 : 0;
    }
    if (strcmp(argv[1], "stream") == 0) return cmd_stream(argc, argv);
    if (strcmp(argv[1], "merge-cfrags") == 0) return cmd_merge_cfrags(argc, argv);
    if (strcmp(argv[1], "callpeaks") == 0) return cmd_callpeaks(argc, argv);
    if (strcmp(argv[1], "consensus") == 0) return cmd_consensus(argc, argv);
    if (strcmp(argv[1], "matrix") == 0) return cmd_matrix(argc, argv);
    if (strcmp(argv[1], "avg-wig") == 0) return cmd_avg_wig(argc, argv);
    fprintf(stderr, "chrom_core: unknown subcommand '%s'\n", argv[1]);
    return 2;
}
