#ifndef FOCALOOP_META_CORE_H
#define FOCALOOP_META_CORE_H

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <errno.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Modality codes */
#define META_MODALITY_AMPLICON 0
#define META_MODALITY_SHOTGUN  1
#define META_MODALITY_MAG      2

/* Chemistry codes */
#define META_CHEM_ILLUMINA   0
#define META_CHEM_HIFI       1
#define META_CHEM_ONT_HQ     2
#define META_CHEM_ONT_LEGACY 3
#define META_CHEM_FASTA      4

typedef struct {
    uint32_t max_reads;
    uint32_t seed;
    const uint64_t *host_syncmers;
    size_t n_host_syncmers;
} MetaSensorConfig;

typedef struct {
    int32_t modality;
    int32_t chemistry;
    uint64_t reads_sampled;
    uint64_t bases_sampled;
    double mean_len;
    double median_len;
    double iqr_len;
    uint32_t max_len;
    double mean_phred;
    double entropy_5p;
    double entropy_mid;
    double primer_match_frac;
    int32_t top_primer_id;
    double unique_syncmer_ratio;
    double hll_cardinality;
    double pe_overlap_frac;
    double rrna_hit_frac;
    double host_hit_frac;
} MetaSensorReport;

typedef struct {
    int32_t trim_left_f;
    int32_t trim_left_r;
    int32_t trunc_len_f;
    int32_t trunc_len_r;
    int32_t min_len;
    int32_t max_n;
    double max_ee_f;
    double max_ee_r;
    int32_t trunc_q;
    int32_t min_overlap;
    double max_mismatch_frac;
    const char *fwd_primer;
    const char *rev_primer;
} MetaFilterConfig;

typedef struct {
    uint64_t input_reads;
    uint64_t primer_matched;
    uint64_t filtered_reads;
    uint64_t merged_reads;
} MetaFilterStats;

typedef struct {
    double omega_a;
    uint32_t min_abundance;
    uint32_t max_candidates;
    int32_t band_size;
    int32_t run_chimera;
    double min_fold_parent;
    int32_t threads;
} MetaDenoiseConfig;

typedef struct {
    uint64_t total_reads;
    uint64_t host_reads;
    uint64_t retained_reads;
    uint64_t total_bases;
    uint64_t retained_bases;
    uint32_t max_len;
    uint32_t n50_len;
    double mean_len;
    double mean_phred;
} MetaHostStats;

typedef struct {
    uint64_t total_alignments;
    uint64_t accepted_alignments;
    uint64_t unmapped_alignments;
    uint32_t n_contigs;
} MetaDepthStats;

/* Inline SplitMix64 hash */
static inline uint64_t meta_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

/* 2-bit DNA encoding: A=0, C=1, G=2, T/U=3, invalid=-1 */
static inline int meta_base2bit(unsigned char c) {
    switch (c) {
        case 'A': case 'a': return 0;
        case 'C': case 'c': return 1;
        case 'G': case 'g': return 2;
        case 'T': case 't': case 'U': case 'u': return 3;
        default: return -1;
    }
}

static inline char meta_comp_char(char c) {
    switch (c) {
        case 'A': return 'T'; case 'a': return 't';
        case 'C': return 'G'; case 'c': return 'g';
        case 'G': return 'C'; case 'g': return 'c';
        case 'T': case 'U': return 'A'; case 't': case 'u': return 'a';
        default: return 'N';
    }
}

/* IUPAC 4-bit mask: bit0=A, bit1=C, bit2=G, bit3=T */
static inline uint8_t meta_iupac_mask(unsigned char c) {
    switch (c) {
        case 'A': case 'a': return 0x1;
        case 'C': case 'c': return 0x2;
        case 'G': case 'g': return 0x4;
        case 'T': case 't': case 'U': case 'u': return 0x8;
        case 'R': case 'r': return 0x5;
        case 'Y': case 'y': return 0xA;
        case 'S': case 's': return 0x6;
        case 'W': case 'w': return 0x9;
        case 'K': case 'k': return 0xC;
        case 'M': case 'm': return 0x3;
        case 'B': case 'b': return 0xE;
        case 'D': case 'd': return 0xD;
        case 'H': case 'h': return 0xB;
        case 'V': case 'v': return 0x7;
        case 'N': case 'n': return 0xF;
        default: return 0x0;
    }
}

/* Extract canonical open syncmers (k <= 31, s <= k, offset t = (k - s) / 2) */
static inline size_t meta_extract_open_syncmers(
    const char *seq,
    size_t len,
    int k,
    int s,
    uint64_t *out_buf,
    size_t max_out
) {
    if (!seq || !out_buf || max_out == 0 || len < (size_t)k || k <= 0 || k > 31 || s <= 0 || s > k) {
        return 0;
    }
    const int n_sub = k - s + 1;
    const int target_idx = (k - s) / 2;
    const uint64_t kmask = (k == 32) ? ~0ULL : ((1ULL << (2 * k)) - 1ULL);
    const uint64_t smask = (s == 32) ? ~0ULL : ((1ULL << (2 * s)) - 1ULL);
    const int kshift = 2 * (k - 1);
    const int sshift = 2 * (s - 1);

    uint64_t sub_hashes[32];
    uint64_t fwd_k = 0, rev_k = 0;
    uint64_t fwd_s = 0, rev_s = 0;
    int valid_run = 0;
    int sub_head = 0;
    size_t n_out = 0;

    for (size_t i = 0; i < len; ++i) {
        int b = meta_base2bit((unsigned char)seq[i]);
        if (b < 0) {
            valid_run = 0;
            fwd_k = rev_k = fwd_s = rev_s = 0;
            sub_head = 0;
            continue;
        }
        uint64_t ub = (uint64_t)b;
        uint64_t rcb = (uint64_t)(3 - b);
        fwd_k = ((fwd_k << 2) | ub) & kmask;
        rev_k = (rev_k >> 2) | (rcb << kshift);
        fwd_s = ((fwd_s << 2) | ub) & smask;
        rev_s = (rev_s >> 2) | (rcb << sshift);
        valid_run++;

        if (valid_run >= s) {
            uint64_t can_s = (fwd_s < rev_s) ? fwd_s : rev_s;
            sub_hashes[sub_head % 32] = meta_splitmix64(can_s);
            sub_head++;
        }
        if (valid_run >= k) {
            int start_slot = sub_head - n_sub;
            uint64_t min_h = ~0ULL;
            int min_pos = 0;
            for (int j = 0; j < n_sub; ++j) {
                uint64_t h = sub_hashes[(start_slot + j) % 32];
                if (h < min_h) {
                    min_h = h;
                    min_pos = j;
                }
            }
            if (min_pos == target_idx) {
                uint64_t can_k = (fwd_k < rev_k) ? fwd_k : rev_k;
                if (n_out < max_out) {
                    out_buf[n_out] = can_k;
                }
                n_out++;
            }
        }
    }
    return (n_out < max_out) ? n_out : max_out;
}

#define META_MSYNC2_MAGIC 0x4D53594E43303032ULL /* "MSYNC002" blocked Bloom host sketch */

static inline int meta_host_sketch_is_bloom(const uint64_t *sk, size_t n) {
    if (!sk || n < 12 || sk[0] != META_MSYNC2_MAGIC) return 0;
    uint64_t n_blocks = sk[1];
    if (n_blocks == 0 || n_blocks > (1ULL << 25)) return 0;
    return (n == (size_t)(4ULL + n_blocks * 8ULL)) ? 1 : 0;
}

static inline void meta_bloom_insert_key(uint64_t *blocks, uint64_t n_blocks, uint64_t key) {
    uint64_t h1 = meta_splitmix64(key ^ 0x243F6A8885A308D3ULL);
    uint64_t h2 = meta_splitmix64(key ^ 0x13198A2E03707344ULL);
    size_t blk_idx = (size_t)(h1 % n_blocks);
    uint64_t *blk = blocks + (blk_idx << 3);
    uint32_t b0 = (uint32_t)(h2 & 511ULL);
    uint32_t b1 = (uint32_t)((h2 >> 9) & 511ULL);
    uint32_t b2 = (uint32_t)((h2 >> 18) & 511ULL);
    uint32_t b3 = (uint32_t)((h2 >> 27) & 511ULL);
    blk[b0 >> 6] |= (1ULL << (b0 & 63U));
    blk[b1 >> 6] |= (1ULL << (b1 & 63U));
    blk[b2 >> 6] |= (1ULL << (b2 & 63U));
    blk[b3 >> 6] |= (1ULL << (b3 & 63U));
}

static inline int meta_bloom_query_key(const uint64_t *blocks, uint64_t n_blocks, uint64_t key) {
    uint64_t h1 = meta_splitmix64(key ^ 0x243F6A8885A308D3ULL);
    uint64_t h2 = meta_splitmix64(key ^ 0x13198A2E03707344ULL);
    size_t blk_idx = (size_t)(h1 % n_blocks);
    const uint64_t *blk = blocks + (blk_idx << 3);
    uint32_t b0 = (uint32_t)(h2 & 511ULL);
    if ((blk[b0 >> 6] & (1ULL << (b0 & 63U))) == 0) return 0;
    uint32_t b1 = (uint32_t)((h2 >> 9) & 511ULL);
    if ((blk[b1 >> 6] & (1ULL << (b1 & 63U))) == 0) return 0;
    uint32_t b2 = (uint32_t)((h2 >> 18) & 511ULL);
    if ((blk[b2 >> 6] & (1ULL << (b2 & 63U))) == 0) return 0;
    uint32_t b3 = (uint32_t)((h2 >> 27) & 511ULL);
    if ((blk[b3 >> 6] & (1ULL << (b3 & 63U))) == 0) return 0;
    return 1;
}

/* Extract strand-symmetric canonical (k=31, w) minimizers across ACGTU runs in O(1) amortized time per base */
static inline size_t meta_extract_minimizers_k31(
    const char *seq,
    size_t len,
    int w,
    uint64_t *out_buf,
    size_t max_out
) {
    if (!seq || !out_buf || max_out == 0 || len < 31) return 0;
    if (w < 1) w = 1;
    if (w > 128) w = 128;

    const uint64_t kmask = (1ULL << 62) - 1ULL;
    const int kshift = 60;
    uint64_t win_h[128];
    uint64_t win_k[128];
    uint64_t fwd_k = 0, rev_k = 0;
    int valid_bases = 0;
    int run_kmers = 0;
    int head = 0;
    int emitted_in_run = 0;
    int cur_min_pos = -1000;
    uint64_t cur_min_h = ~0ULL;
    uint64_t cur_min_k = 0;
    size_t n_out = 0;

    for (size_t i = 0; i < len; ++i) {
        int b = meta_base2bit((unsigned char)seq[i]);
        if (b < 0) {
            if (!emitted_in_run && run_kmers > 0) {
                if (n_out == 0 || out_buf[(n_out < max_out ? n_out : max_out) - 1] != cur_min_k) {
                    if (n_out < max_out) out_buf[n_out] = cur_min_k;
                    n_out++;
                }
            }
            valid_bases = 0;
            run_kmers = 0;
            head = 0;
            emitted_in_run = 0;
            cur_min_pos = -1000;
            cur_min_h = ~0ULL;
            cur_min_k = 0;
            fwd_k = rev_k = 0;
            continue;
        }
        uint64_t ub = (uint64_t)b;
        uint64_t rcb = (uint64_t)(3 - b);
        fwd_k = ((fwd_k << 2) | ub) & kmask;
        rev_k = (rev_k >> 2) | (rcb << kshift);
        valid_bases++;

        if (valid_bases >= 31) {
            uint64_t can_k = (fwd_k < rev_k) ? fwd_k : rev_k;
            uint64_t h = meta_splitmix64(can_k);
            int pos = head;
            int slot = pos & 127;
            win_k[slot] = can_k;
            win_h[slot] = h;
            head++;
            run_kmers++;

            if (run_kmers < w) {
                if (h < cur_min_h) {
                    cur_min_h = h;
                    cur_min_k = can_k;
                    cur_min_pos = pos;
                }
            } else {
                int win_start = head - w;
                if (cur_min_pos >= win_start) {
                    if (h < cur_min_h) {
                        cur_min_h = h;
                        cur_min_k = can_k;
                        cur_min_pos = pos;
                    }
                } else {
                    cur_min_h = ~0ULL;
                    cur_min_k = 0;
                    cur_min_pos = win_start;
                    for (int j = 0; j < w; ++j) {
                        int p_idx = win_start + j;
                        int s_idx = p_idx & 127;
                        if (win_h[s_idx] < cur_min_h) {
                            cur_min_h = win_h[s_idx];
                            cur_min_k = win_k[s_idx];
                            cur_min_pos = p_idx;
                        }
                    }
                }
                emitted_in_run = 1;
                if (n_out == 0 || out_buf[(n_out < max_out ? n_out : max_out) - 1] != cur_min_k) {
                    if (n_out < max_out) out_buf[n_out] = cur_min_k;
                    n_out++;
                }
            }
        }
    }

    if (!emitted_in_run && run_kmers > 0) {
        if (n_out == 0 || out_buf[(n_out < max_out ? n_out : max_out) - 1] != cur_min_k) {
            if (n_out < max_out) out_buf[n_out] = cur_min_k;
            n_out++;
        }
    }
    return (n_out < max_out) ? n_out : max_out;
}

/* Safe single-quote shell path formatter for popen gzip streams (zero zlib header dependency) */
static inline size_t meta_qname_stem_len(const char *name) {
    if (!name) return 0;
    size_t n = strlen(name);
    if (n >= 4 && (name[n - 3] == '_' || name[n - 3] == '.' || name[n - 3] == '-') &&
        (name[n - 2] == 'R' || name[n - 2] == 'r') &&
        (name[n - 1] == '1' || name[n - 1] == '2')) {
        return n - 3;
    }
    if (n >= 3 && (name[n - 2] == '/' || name[n - 2] == '.' || name[n - 2] == '_' || name[n - 2] == '-') &&
        (name[n - 1] == '0' || name[n - 1] == '1' || name[n - 1] == '2')) {
        return n - 2;
    }
    return n;
}

static inline int meta_qnames_match(const char *n1, const char *n2) {
    if (!n1 || !n2) return 0;
    size_t l1 = meta_qname_stem_len(n1);
    size_t l2 = meta_qname_stem_len(n2);
    if (l1 == 0 || l1 != l2) return 0;
    return (memcmp(n1, n2, l1) == 0) ? 1 : 0;
}

static inline int meta_shell_quote(const char *src, char *dst, size_t dst_cap) {
    size_t j = 0;
    if (!src || !dst || dst_cap < 4) return -1;
    dst[j++] = '\'';
    for (size_t i = 0; src[i] != '\0'; ++i) {
        if (src[i] == '\'') {
            if (j + 5 >= dst_cap) return -1;
            dst[j++] = '\'';
            dst[j++] = '\\';
            dst[j++] = '\'';
            dst[j++] = '\'';
        } else {
            if (j + 2 >= dst_cap) return -1;
            dst[j++] = src[i];
        }
    }
    dst[j++] = '\'';
    dst[j] = '\0';
    return 0;
}

typedef struct {
    FILE *fp;
    int is_pipe;
    int write_err;
} MetaOutStream;

static inline int meta_out_open(MetaOutStream *os, const char *path, int append) {
    if (!os || !path) return -1;
    memset(os, 0, sizeof(*os));
    size_t plen = strlen(path);
    int want_gz = (plen >= 3 && strcmp(path + plen - 3, ".gz") == 0) ? 1 : 0;
    if (want_gz) {
        char qpath[4096];
        char cmd[4200];
        if (meta_shell_quote(path, qpath, sizeof(qpath)) != 0) return -1;
        snprintf(cmd, sizeof(cmd), "gzip -1c %s %s", append ? ">>" : ">", qpath);
        os->fp = popen(cmd, "w");
        if (!os->fp) return -1;
        os->is_pipe = 1;
        return 0;
    }
    os->fp = fopen(path, append ? "ab" : "wb");
    if (!os->fp) return -1;
    setvbuf(os->fp, NULL, _IOFBF, 1 << 18);
    os->is_pipe = 0;
    return 0;
}

static inline int meta_out_write_fastq(
    MetaOutStream *os,
    const char *name,
    const char *seq,
    const char *qual
) {
    if (!os || !os->fp) return 0;
    if (fprintf(os->fp, "@%s\n%s\n+\n%s\n", name, seq, qual) < 0 || ferror(os->fp)) {
        os->write_err = 1;
        return -1;
    }
    return 0;
}

static inline int meta_out_close(MetaOutStream *os) {
    if (!os || !os->fp) return 0;
    int ferr = os->write_err || ferror(os->fp);
    if (fflush(os->fp) != 0) ferr = 1;
    int rc = os->is_pipe ? pclose(os->fp) : fclose(os->fp);
    os->fp = NULL;
    os->is_pipe = 0;
    os->write_err = 0;
    return (ferr || rc != 0) ? -1 : 0;
}

/* Streaming FASTQ / FASTA reader supporting plain, .gz, .bz2, and .zst magic bytes */
typedef struct {
    FILE *fp;
    int is_pipe;
    int io_err;
    char *line_buf;
    size_t line_cap;
    int has_lookahead;
    int is_fasta;
    char *name;
    size_t name_cap;
    char *seq;
    size_t seq_cap;
    size_t seq_len;
    char *qual;
    size_t qual_cap;
} MetaFastxReader;

static inline ssize_t meta_fp_getline(FILE *fp, char **buf, size_t *cap) {
    if (!fp || !buf || !cap) return -1;
    if (*buf == NULL || *cap == 0) {
        *cap = 4096;
        *buf = (char *)malloc(*cap);
        if (!*buf) {
            *cap = 0;
            return -1;
        }
    }
    size_t pos = 0;
    while (1) {
        if (pos + 2 >= *cap) {
            if (*cap > (SIZE_MAX / 2)) return -1;
            size_t ncap = (*cap) * 2;
            char *nb = (char *)realloc(*buf, ncap);
            if (!nb) return -1;
            *buf = nb;
            *cap = ncap;
        }
        size_t avail = *cap - pos;
        int chunk = (avail > (size_t)INT_MAX) ? INT_MAX : (int)avail;
        if (fgets((*buf) + pos, chunk, fp) == NULL) {
            if (pos == 0) return -1;
            break;
        }
        size_t got = strlen((*buf) + pos);
        pos += got;
        if (pos > 0 && ((*buf)[pos - 1] == '\n' || feof(fp))) {
            break;
        }
    }
    while (pos > 0 && ((*buf)[pos - 1] == '\n' || (*buf)[pos - 1] == '\r')) {
        (*buf)[--pos] = '\0';
    }
    return (ssize_t)pos;
}

static inline int meta_fastx_open(MetaFastxReader *r, const char *path) {
    if (!r || !path) return -1;
    memset(r, 0, sizeof(*r));
    FILE *probe = fopen(path, "rb");
    if (!probe) return -1;
    unsigned char magic[4] = { 0, 0, 0, 0 };
    size_t mg = fread(magic, 1, 4, probe);
    fclose(probe);

    if (mg >= 2 && magic[0] == 0x1f && magic[1] == 0x8b) {
        char qpath[4096], cmd[4200];
        if (meta_shell_quote(path, qpath, sizeof(qpath)) != 0) return -1;
        snprintf(cmd, sizeof(cmd), "gzip -dc -- %s 2>/dev/null", qpath);
        r->fp = popen(cmd, "r");
        r->is_pipe = 1;
    } else if (mg >= 3 && magic[0] == 'B' && magic[1] == 'Z' && magic[2] == 'h') {
        char qpath[4096], cmd[4200];
        if (meta_shell_quote(path, qpath, sizeof(qpath)) != 0) return -1;
        snprintf(cmd, sizeof(cmd), "bzip2 -dc -- %s 2>/dev/null", qpath);
        r->fp = popen(cmd, "r");
        r->is_pipe = 1;
    } else if (mg >= 4 && magic[0] == 0x28 && magic[1] == 0xb5 && magic[2] == 0x2f && magic[3] == 0xfd) {
        char qpath[4096], cmd[4200];
        if (meta_shell_quote(path, qpath, sizeof(qpath)) != 0) return -1;
        snprintf(cmd, sizeof(cmd), "zstd -dc -- %s 2>/dev/null", qpath);
        r->fp = popen(cmd, "r");
        r->is_pipe = 1;
    } else {
        r->fp = fopen(path, "rb");
        r->is_pipe = 0;
    }
    if (!r->fp) return -1;
    if (!r->is_pipe) setvbuf(r->fp, NULL, _IOFBF, 1 << 18);

    r->name_cap = 256;
    r->seq_cap = 4096;
    r->qual_cap = 4096;
    r->name = (char *)calloc(r->name_cap, 1);
    r->seq = (char *)calloc(r->seq_cap, 1);
    r->qual = (char *)calloc(r->qual_cap, 1);
    if (!r->name || !r->seq || !r->qual) {
        if (r->is_pipe) pclose(r->fp); else fclose(r->fp);
        free(r->name);
        free(r->seq);
        free(r->qual);
        memset(r, 0, sizeof(*r));
        return -1;
    }
    return 0;
}

static inline void meta_fastx_close(MetaFastxReader *r) {
    if (!r) return;
    if (r->fp) {
        if (r->is_pipe) pclose(r->fp);
        else fclose(r->fp);
    }
    free(r->line_buf);
    free(r->name);
    free(r->seq);
    free(r->qual);
    memset(r, 0, sizeof(*r));
}

static inline int meta_fastx_next(MetaFastxReader *r) {
    if (!r || !r->fp || r->io_err) return 0;
    ssize_t ll = 0;
    while (1) {
        if (r->has_lookahead) {
            r->has_lookahead = 0;
            ll = (ssize_t)strlen(r->line_buf);
        } else {
            ll = meta_fp_getline(r->fp, &r->line_buf, &r->line_cap);
            if (ll < 0) return 0;
        }
        if (ll > 0 && (r->line_buf[0] == '@' || r->line_buf[0] == '>')) {
            break;
        }
    }
    char hdr_ch = r->line_buf[0];
    r->is_fasta = (hdr_ch == '>') ? 1 : 0;

    size_t nlen = 0;
    while (r->line_buf[1 + nlen] && r->line_buf[1 + nlen] != ' ' && r->line_buf[1 + nlen] != '\t') {
        nlen++;
    }
    if (nlen + 1 > r->name_cap) {
        size_t ncap = nlen + 64;
        char *nb = (char *)realloc(r->name, ncap);
        if (!nb) { r->io_err = 1; return 0; }
        r->name = nb;
        r->name_cap = ncap;
    }
    memcpy(r->name, r->line_buf + 1, nlen);
    r->name[nlen] = '\0';

    if (r->is_fasta) {
        r->seq_len = 0;
        while (1) {
            ll = meta_fp_getline(r->fp, &r->line_buf, &r->line_cap);
            if (ll < 0) break;
            if (ll == 0) continue;
            if (r->line_buf[0] == '>') {
                r->has_lookahead = 1;
                break;
            }
            if (r->seq_len + (size_t)ll + 2 > r->seq_cap) {
                size_t ncap = r->seq_cap;
                while (r->seq_len + (size_t)ll + 2 > ncap) {
                    if (ncap > SIZE_MAX / 2) { r->io_err = 1; return 0; }
                    ncap *= 2;
                }
                char *ns = (char *)realloc(r->seq, ncap);
                if (!ns) { r->io_err = 1; return 0; }
                r->seq = ns;
                r->seq_cap = ncap;
                char *nq = (char *)realloc(r->qual, ncap);
                if (!nq) { r->io_err = 1; return 0; }
                r->qual = nq;
                r->qual_cap = ncap;
            }
            memcpy(r->seq + r->seq_len, r->line_buf, (size_t)ll);
            r->seq_len += (size_t)ll;
        }
        r->seq[r->seq_len] = '\0';
        memset(r->qual, 'I', r->seq_len);
        r->qual[r->seq_len] = '\0';
        return 1;
    }

    /* FASTQ line 2: sequence */
    ll = meta_fp_getline(r->fp, &r->line_buf, &r->line_cap);
    if (ll < 0) { r->io_err = 1; return 0; }
    if ((size_t)ll + 2 > r->seq_cap) {
        size_t ncap = (size_t)ll + 128;
        char *ns = (char *)realloc(r->seq, ncap);
        if (!ns) { r->io_err = 1; return 0; }
        r->seq = ns;
        r->seq_cap = ncap;
    }
    memcpy(r->seq, r->line_buf, (size_t)ll + 1);
    r->seq_len = (size_t)ll;

    /* FASTQ line 3: '+' separator */
    ll = meta_fp_getline(r->fp, &r->line_buf, &r->line_cap);
    if (ll < 1 || r->line_buf[0] != '+') {
        r->io_err = 1;
        return 0;
    }

    /* FASTQ line 4: quality string (must match sequence length) */
    ll = meta_fp_getline(r->fp, &r->line_buf, &r->line_cap);
    if (ll < 0 || (size_t)ll != r->seq_len) {
        r->io_err = 1;
        return 0;
    }
    if ((size_t)ll + 2 > r->qual_cap) {
        size_t ncap = (size_t)ll + 128;
        char *nq = (char *)realloc(r->qual, ncap);
        if (!nq) { r->io_err = 1; return 0; }
        r->qual = nq;
        r->qual_cap = ncap;
    }
    memcpy(r->qual, r->line_buf, (size_t)ll + 1);
    return 1;
}

/* Wave-0 Sensor + EMP Barcode Demultiplexer (meta_sensor_core.c) */
int meta_sense_fastq(
    const char *r1_path,
    const char *r2_path,
    const MetaSensorConfig *cfg,
    MetaSensorReport *out_report
);

int meta_demux_emp(
    const char *barcodes_fq,
    const char *r1_fq,
    const char *r2_fq,
    const char **barcode_seqs,
    const char **sample_ids,
    int32_t n_samples,
    int32_t revcomp_mode,
    int32_t max_mismatches,
    const char *out_dir,
    uint64_t *out_sample_counts,
    uint64_t *out_total_reads,
    int32_t *out_used_revcomp
);

/* Amplicon Primer/EE Filter, PE Merger, Exact ASV Denoiser, Chimera, 8-mer NB (meta_asv_core.c) */
int meta_filter_se(
    const char *in_fq,
    const char *out_fq,
    const MetaFilterConfig *cfg,
    MetaFilterStats *stats
);

int meta_filter_and_merge_pe(
    const char *r1_fq,
    const char *r2_fq,
    const char *out_merged_fq,
    const MetaFilterConfig *cfg,
    MetaFilterStats *stats
);

int meta_denoise_fastq(
    const char *filtered_fq,
    const MetaDenoiseConfig *cfg,
    const char *out_asv_tsv,
    uint64_t *out_denoised_reads,
    uint64_t *out_nonchim_reads,
    uint32_t *out_n_asvs
);

int meta_classify_8mer_nb(
    const char **query_seqs,
    int32_t n_queries,
    const char **ref_seqs,
    int32_t n_refs,
    int32_t n_bootstraps,
    int32_t seed,
    int32_t threads,
    int32_t *out_best_ref,
    int32_t *out_boot_hits,
    const int32_t *ref_taxon_ranks,
    int32_t n_ranks,
    int32_t *out_rank_conf
);

/* Host Syncmer Sketch, Streaming Depleter & Pre-Discovery Holdout Splitter (meta_host_core.c) */
int meta_build_syncmer_sketch(
    const char *fasta_path,
    uint64_t **out_syncmers,
    size_t *out_count
);

int meta_build_host_bloom_sketch(
    const char * const *fasta_paths,
    int32_t n_fastas,
    uint64_t n_blocks,
    int32_t w_minimizer,
    const char *out_sketch_path,
    uint64_t *out_inserted
);

void meta_free_buffer(void *ptr);

int meta_save_syncmer_sketch(
    const char *sketch_path,
    const uint64_t *syncmers,
    size_t count
);

int meta_load_syncmer_sketch(
    const char *sketch_path,
    uint64_t **out_syncmers,
    size_t *out_count
);

int meta_deplete_host_fastq(
    const char *r1_in,
    const char *r2_in,
    const char *r1_out,
    const char *r2_out,
    const uint64_t *host_syncmers,
    size_t n_host_syncmers,
    int32_t min_syncmer_hits,
    int32_t min_len,
    double min_mean_q,
    MetaHostStats *out_stats
);

int meta_split_fastq_holdout(
    const char *r1_in,
    const char *r2_in,
    const char *disc_r1_out,
    const char *disc_r2_out,
    const char *hold_r1_out,
    const char *hold_r2_out,
    int32_t holdout_per_mille,
    uint32_t seed,
    uint64_t *out_disc_reads,
    uint64_t *out_hold_reads
);

/* Colored AMR/VF Read Baiting & Strain-Sharing Pileup (meta_amr_strain_core.c) */
int meta_scan_amr_baits(
    const char *amr_ref_fasta,
    const char *r1_fq,
    const char *r2_fq,
    int32_t kmer_size,
    int32_t min_read_kmer_hits,
    const char *out_tsv_path
);

int meta_pileup_strain_sam(
    const char *marker_fasta,
    const char *sam_path,
    double min_ident,
    int32_t min_alen,
    int32_t min_bq,
    int32_t min_mapq,
    const char *out_npz_tsv_path
);

/* Zero-BAM Contig Depth + Variance + 136-dim TNF (meta_depth_core.c) */
int meta_compute_contig_tnf(
    const char *contig_fasta,
    int32_t min_contig_len,
    double *out_tnf_matrix,
    uint32_t *out_contig_lens,
    uint32_t max_contigs
);

int meta_depth_from_sam(
    const char *contig_fasta,
    const char *sam_path,
    double min_ident,
    int32_t edge_trim_bp,
    int32_t min_mapq,
    const char *out_depth_tsv,
    MetaDepthStats *out_stats
);

#ifdef __cplusplus
}
#endif

#endif /* FOCALOOP_META_CORE_H */
