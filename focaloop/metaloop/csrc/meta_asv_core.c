#include "meta_core.h"
#include <ctype.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static char *meta_c_strdup(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s) + 1;
    char *p = (char *)malloc(n);
    if (p) memcpy(p, s, n);
    return p;
}

static char iupac_comp_char(char c) {
    switch (toupper((unsigned char)c)) {
        case 'A': return 'T';
        case 'C': return 'G';
        case 'G': return 'C';
        case 'T': case 'U': return 'A';
        case 'R': return 'Y';
        case 'Y': return 'R';
        case 'S': return 'S';
        case 'W': return 'W';
        case 'K': return 'M';
        case 'M': return 'K';
        case 'B': return 'V';
        case 'V': return 'B';
        case 'D': return 'H';
        case 'H': return 'D';
        default: return 'N';
    }
}

static void revcomp_iupac(const char *src, char *dst, size_t cap) {
    if (!src || !src[0] || cap < 2) {
        if (dst && cap > 0) dst[0] = '\0';
        return;
    }
    size_t len = strlen(src);
    if (len + 1 > cap) len = cap - 1;
    for (size_t i = 0; i < len; ++i) {
        dst[i] = iupac_comp_char(src[len - 1 - i]);
    }
    dst[len] = '\0';
}

static size_t clip_5p_primer(const char *seq, size_t len, const char *primer, int *matched) {
    *matched = 0;
    if (!primer || !primer[0]) return 0;
    size_t plen = strlen(primer);
    int max_mm = (int)(plen / 7);
    if (max_mm < 1) max_mm = 1;
    for (size_t off = 0; off <= 4 && off + plen <= len; ++off) {
        int mm = 0;
        for (size_t i = 0; i < plen; ++i) {
            uint8_t ms = meta_iupac_mask((unsigned char)seq[off + i]);
            uint8_t mp = meta_iupac_mask((unsigned char)primer[i]);
            if ((ms & mp) == 0) {
                if (++mm > max_mm) break;
            }
        }
        if (mm <= max_mm) {
            *matched = 1;
            return off + plen;
        }
    }
    return 0;
}

/* Clip 3' reverse-complement read-through primer if present anywhere past start + 20 */
static size_t clip_3p_readthrough_primer(const char *seq, size_t start, size_t end, const char *primer3_rc) {
    if (!primer3_rc || !primer3_rc[0] || end <= start + 24) return end;
    size_t plen = strlen(primer3_rc);
    if (plen < 10) return end;
    size_t probe = (plen < 16) ? plen : 16;
    int max_mm = (int)(probe / 8);
    if (max_mm < 1) max_mm = 1;
    for (size_t pos = start + 20; pos + probe <= end; ++pos) {
        int mm = 0;
        for (size_t k = 0; k < probe; ++k) {
            uint8_t ms = meta_iupac_mask((unsigned char)seq[pos + k]);
            uint8_t mp = meta_iupac_mask((unsigned char)primer3_rc[k]);
            if ((ms & mp) == 0) {
                if (++mm > max_mm) break;
            }
        }
        if (mm <= max_mm) {
            return pos;
        }
    }
    return end;
}

static int filter_single_read(
    const char *seq,
    const char *qual,
    size_t len,
    const char *primer5,
    const char *primer3_rc,
    int32_t trim_left,
    int32_t trunc_len,
    int32_t min_len,
    int32_t max_n,
    double max_ee,
    int32_t trunc_q,
    char *out_seq,
    char *out_qual,
    size_t *out_len,
    int *primer_hit
) {
    size_t start = clip_5p_primer(seq, len, primer5, primer_hit);
    if (trim_left > 0) start += (size_t)trim_left;
    if (start >= len) return 0;

    size_t end = clip_3p_readthrough_primer(seq, start, len, primer3_rc);
    if (trunc_q > 0) {
        for (size_t i = start; i < end; ++i) {
            int q = (int)((unsigned char)qual[i]) - 33;
            if (q <= trunc_q) {
                end = i;
                break;
            }
        }
    }
    if (trunc_len > 0) {
        if (end - start < (size_t)trunc_len) return 0;
        end = start + (size_t)trunc_len;
    }
    size_t flen = (end > start) ? (end - start) : 0;
    if ((int32_t)flen < min_len) return 0;

    int n_cnt = 0;
    double ee = 0.0;
    double q_sum = 0.0;
    for (size_t i = 0; i < flen; ++i) {
        char c = (char)toupper((unsigned char)seq[start + i]);
        if (meta_base2bit((unsigned char)c) < 0) {
            if (++n_cnt > max_n) return 0;
            c = 'N';
        }
        int q = (int)((unsigned char)qual[start + i]) - 33;
        if (q < 0) q = 0;
        if (q > 60) q = 60;
        q_sum += (double)q;
        ee += pow(10.0, -0.1 * (double)q);
        out_seq[i] = c;
        out_qual[i] = qual[start + i];
    }
    double mean_q = (flen > 0) ? (q_sum / (double)flen) : 40.0;
    double eff_max_ee = max_ee;
    if (eff_max_ee < 0.0) {
        eff_max_ee = (-eff_max_ee) * (double)flen;
    } else if (flen >= 600 && mean_q < 22.0 && eff_max_ee > 0.0 && eff_max_ee < 0.12 * (double)flen) {
        /* ONT long-read amplicon relaxation (0.12 * len supports Q10-Q21 full-length 16S/ITS) */
        eff_max_ee = 0.12 * (double)flen;
    } else if (flen > 300 && eff_max_ee > 0.0 && eff_max_ee < 0.015 * (double)flen) {
        eff_max_ee = 0.015 * (double)flen;
    }
    if (eff_max_ee > 0.0 && ee > eff_max_ee) return 0;
    out_seq[flen] = '\0';
    out_qual[flen] = '\0';
    *out_len = flen;
    return 1;
}

static inline void merge_overlap_base(
    char b1,
    int q1,
    char b2,
    int q2,
    int prefer_r2_tie,
    char *out_b,
    char *out_q
) {
    if (q1 < 2) q1 = 2;
    if (q1 > 42) q1 = 42;
    if (q2 < 2) q2 = 2;
    if (q2 > 42) q2 = 42;
    double e1 = pow(10.0, -0.1 * (double)q1);
    double e2 = pow(10.0, -0.1 * (double)q2);

    if (b1 == b2) {
        double p_match = (1.0 - e1) * (1.0 - e2);
        double p_err = (e1 * e2) / 3.0;
        double post_e = p_err / (p_match + p_err);
        int qc = (post_e <= 1e-6) ? 60 : (int)floor(-10.0 * log10(post_e) + 0.5);
        if (qc < 2) qc = 2;
        if (qc > 60) qc = 60;
        *out_b = b1;
        *out_q = (char)(qc + 33);
        return;
    }

    char win_b = b1;
    double ew = e1, el = e2;
    if (q1 > q2) {
        win_b = b1;
        ew = e1;
        el = e2;
    } else if (q2 > q1) {
        win_b = b2;
        ew = e2;
        el = e1;
    } else if (prefer_r2_tie) {
        win_b = b2;
        ew = e2;
        el = e1;
    }
    double p_win_true = (1.0 - ew) * (el / 3.0);
    double p_lose_true = (1.0 - el) * (ew / 3.0);
    double p_other_true = 2.0 * (ew / 3.0) * (el / 3.0);
    double denom = p_win_true + p_lose_true + p_other_true;
    double post_e = (denom > 0.0) ? ((p_lose_true + p_other_true) / denom) : 0.5;
    int qc = (post_e >= 0.63) ? 2 : (int)floor(-10.0 * log10(post_e) + 0.5);
    if (qc < 2) qc = 2;
    if (qc > 42) qc = 42;
    *out_b = win_b;
    *out_q = (char)(qc + 33);
}

int meta_filter_se(
    const char *in_fq,
    const char *out_fq,
    const MetaFilterConfig *cfg,
    MetaFilterStats *stats
) {
    if (!in_fq || !out_fq || !cfg) return -1;
    MetaFilterStats st;
    memset(&st, 0, sizeof(st));

    char rev_rc[256];
    revcomp_iupac(cfg->rev_primer, rev_rc, sizeof(rev_rc));

    MetaFastxReader r;
    if (meta_fastx_open(&r, in_fq) != 0) return -1;
    MetaOutStream go;
    if (meta_out_open(&go, out_fq, 0) != 0) {
        meta_fastx_close(&r);
        return -1;
    }

    size_t cap = 16384;
    char *sbuf = (char *)malloc(cap);
    char *qbuf = (char *)malloc(cap);
    if (!sbuf || !qbuf) {
        free(sbuf);
        free(qbuf);
        meta_out_close(&go);
        meta_fastx_close(&r);
        return -1;
    }

    int err = 0;
    while (meta_fastx_next(&r)) {
        st.input_reads++;
        if (r.seq_len + 16 > cap) {
            size_t ncap = r.seq_len * 2 + 64;
            char *ns = (char *)realloc(sbuf, ncap);
            char *nq = (char *)realloc(qbuf, ncap);
            if (!ns || !nq) {
                free(ns ? ns : sbuf);
                free(nq ? nq : qbuf);
                sbuf = NULL;
                qbuf = NULL;
                err = 1;
                break;
            }
            sbuf = ns;
            qbuf = nq;
            cap = ncap;
        }
        size_t flen = 0;
        int phit = 0;
        int ok = filter_single_read(
            r.seq, r.qual, r.seq_len, cfg->fwd_primer, rev_rc,
            cfg->trim_left_f, cfg->trunc_len_f,
            cfg->min_len > 0 ? cfg->min_len : 20,
            cfg->max_n >= 0 ? cfg->max_n : 0,
            cfg->max_ee_f, cfg->trunc_q,
            sbuf, qbuf, &flen, &phit
        );
        if (phit) st.primer_matched++;
        if (ok) {
            st.filtered_reads++;
            st.merged_reads++;
            if (meta_out_write_fastq(&go, r.name, sbuf, qbuf) != 0) { err = 1; break; }
        }
    }

    free(sbuf);
    free(qbuf);
    if (meta_out_close(&go) != 0) err = 1;
    if (r.io_err) err = 1;
    meta_fastx_close(&r);
    if (err) return -1;
    if (stats) *stats = st;
    return 0;
}

int meta_filter_and_merge_pe(
    const char *r1_fq,
    const char *r2_fq,
    const char *out_merged_fq,
    const MetaFilterConfig *cfg,
    MetaFilterStats *stats
) {
    if (!r1_fq || !r2_fq || !out_merged_fq || !cfg) return -1;
    MetaFilterStats st;
    memset(&st, 0, sizeof(st));

    char rev_rc[256], fwd_rc[256];
    revcomp_iupac(cfg->rev_primer, rev_rc, sizeof(rev_rc));
    revcomp_iupac(cfg->fwd_primer, fwd_rc, sizeof(fwd_rc));

    MetaFastxReader r1, r2;
    if (meta_fastx_open(&r1, r1_fq) != 0) return -1;
    if (meta_fastx_open(&r2, r2_fq) != 0) {
        meta_fastx_close(&r1);
        return -1;
    }
    MetaOutStream go;
    if (meta_out_open(&go, out_merged_fq, 0) != 0) {
        meta_fastx_close(&r1);
        meta_fastx_close(&r2);
        return -1;
    }

    size_t cap = 16384;
    char *s1 = (char *)malloc(cap), *q1 = (char *)malloc(cap);
    char *s2 = (char *)malloc(cap), *q2 = (char *)malloc(cap);
    char *rc_s2 = (char *)malloc(cap), *rc_q2 = (char *)malloc(cap);
    char *ms = (char *)malloc(cap * 2), *mq = (char *)malloc(cap * 2);
    if (!s1 || !q1 || !s2 || !q2 || !rc_s2 || !rc_q2 || !ms || !mq) {
        free(s1); free(q1); free(s2); free(q2);
        free(rc_s2); free(rc_q2); free(ms); free(mq);
        meta_out_close(&go);
        meta_fastx_close(&r1);
        meta_fastx_close(&r2);
        return -1;
    }

    int32_t min_ov = (cfg->min_overlap > 0) ? cfg->min_overlap : 12;
    double max_mm_frac = (cfg->max_mismatch_frac >= 0.0) ? cfg->max_mismatch_frac : 0.0;
    int err = 0;

    while (1) {
        int got1 = meta_fastx_next(&r1);
        int got2 = meta_fastx_next(&r2);
        if (got1 != got2) {
            err = 1;
            break;
        }
        if (!got1) break;
        if (!meta_qnames_match(r1.name, r2.name)) {
            err = 1;
            break;
        }
        st.input_reads++;
        size_t max_in = (r1.seq_len > r2.seq_len) ? r1.seq_len : r2.seq_len;
        if (max_in + 16 > cap) {
            size_t ncap = max_in * 2 + 64;
            char *ns1 = (char *)realloc(s1, ncap), *nq1 = (char *)realloc(q1, ncap);
            char *ns2 = (char *)realloc(s2, ncap), *nq2 = (char *)realloc(q2, ncap);
            char *nrcs = (char *)realloc(rc_s2, ncap), *nrcq = (char *)realloc(rc_q2, ncap);
            char *nms = (char *)realloc(ms, ncap * 2), *nmq = (char *)realloc(mq, ncap * 2);
            if (!ns1 || !nq1 || !ns2 || !nq2 || !nrcs || !nrcq || !nms || !nmq) {
                s1 = ns1 ? ns1 : s1; q1 = nq1 ? nq1 : q1;
                s2 = ns2 ? ns2 : s2; q2 = nq2 ? nq2 : q2;
                rc_s2 = nrcs ? nrcs : rc_s2; rc_q2 = nrcq ? nrcq : rc_q2;
                ms = nms ? nms : ms; mq = nmq ? nmq : mq;
                err = 1;
                break;
            }
            s1 = ns1; q1 = nq1; s2 = ns2; q2 = nq2;
            rc_s2 = nrcs; rc_q2 = nrcq; ms = nms; mq = nmq;
            cap = ncap;
        }
        size_t l1 = 0, l2 = 0;
        int ph1 = 0, ph2 = 0;
        int ok1 = filter_single_read(
            r1.seq, r1.qual, r1.seq_len, cfg->fwd_primer, rev_rc,
            cfg->trim_left_f, cfg->trunc_len_f,
            cfg->min_len > 0 ? cfg->min_len : 20,
            cfg->max_n >= 0 ? cfg->max_n : 0,
            cfg->max_ee_f, cfg->trunc_q, s1, q1, &l1, &ph1
        );
        int ok2 = filter_single_read(
            r2.seq, r2.qual, r2.seq_len, cfg->rev_primer, fwd_rc,
            cfg->trim_left_r, cfg->trunc_len_r,
            cfg->min_len > 0 ? cfg->min_len : 20,
            cfg->max_n >= 0 ? cfg->max_n : 0,
            cfg->max_ee_r, cfg->trunc_q, s2, q2, &l2, &ph2
        );
        if (ph1 || ph2) st.primer_matched++;
        if (!ok1 || !ok2) continue;
        st.filtered_reads++;

        /* Reverse-complement R2 */
        for (size_t i = 0; i < l2; ++i) {
            rc_s2[i] = meta_comp_char(s2[l2 - 1 - i]);
            rc_q2[i] = q2[l2 - 1 - i];
        }
        rc_s2[l2] = '\0';
        rc_q2[l2] = '\0';

        /* Search both standard (offset >= 0) AND dovetail adapter-read-through (offset < 0) alignments
         * where offset is the 0-based position of rc_s2[0] relative to s1[0]. */
        ssize_t min_off = -((ssize_t)l2 - (ssize_t)min_ov);
        ssize_t max_off = (ssize_t)l1 - (ssize_t)min_ov;
        int found_best = 0;
        ssize_t best_off = 0;
        size_t best_ov = 0;
        int best_mm = 999999;
        ssize_t best_sc = -999999999;

        for (ssize_t off = min_off; off <= max_off; ++off) {
            size_t i1_start = (off >= 0) ? (size_t)off : 0;
            size_t i2_start = (off >= 0) ? 0 : (size_t)(-off);
            size_t rem1 = l1 - i1_start;
            size_t rem2 = l2 - i2_start;
            size_t ov = (rem1 < rem2) ? rem1 : rem2;
            if ((int32_t)ov < min_ov) continue;

            int max_allow = (int)floor(max_mm_frac * (double)ov);
            if (max_mm_frac >= 0.05 && ov >= 15 && max_allow < 1) max_allow = 1;
            int mm = 0;
            for (size_t k = 0; k < ov; ++k) {
                if (s1[i1_start + k] != rc_s2[i2_start + k]) {
                    if (++mm > max_allow) break;
                }
            }
            if (mm <= max_allow) {
                ssize_t sc = (ssize_t)ov - 4 * (ssize_t)mm;
                if (!found_best ||
                    sc > best_sc ||
                    (sc == best_sc && mm < best_mm) ||
                    (sc == best_sc && mm == best_mm && ov > best_ov)) {
                    found_best = 1;
                    best_off = off;
                    best_ov = ov;
                    best_mm = mm;
                    best_sc = sc;
                }
            }
        }
        if (!found_best) continue;

        size_t mlen = 0;
        if (best_off >= 0) {
            size_t pre1 = (size_t)best_off;
            memcpy(ms, s1, pre1);
            memcpy(mq, q1, pre1);
            mlen = pre1;
            for (size_t k = 0; k < best_ov; ++k) {
                char b1c = s1[pre1 + k];
                char b2c = rc_s2[k];
                int qv1 = (int)((unsigned char)q1[pre1 + k]) - 33;
                int qv2 = (int)((unsigned char)rc_q2[k]) - 33;
                merge_overlap_base(b1c, qv1, b2c, qv2, (k >= best_ov / 2) ? 1 : 0, &ms[mlen], &mq[mlen]);
                mlen++;
            }
            /* Only append 3' of rc_s2 if s1 ended before rc_s2 (non-dovetail normal insert) */
            if (pre1 + best_ov == l1 && best_ov < l2) {
                size_t tail2 = l2 - best_ov;
                memcpy(ms + mlen, rc_s2 + best_ov, tail2);
                memcpy(mq + mlen, rc_q2 + best_ov, tail2);
                mlen += tail2;
            }
        } else {
            /* Dovetail insert: true amplicon is strictly the overlap, trimming 3' adapter overhangs on both mates! */
            size_t i2_start = (size_t)(-best_off);
            for (size_t k = 0; k < best_ov; ++k) {
                char b1c = s1[k];
                char b2c = rc_s2[i2_start + k];
                int qv1 = (int)((unsigned char)q1[k]) - 33;
                int qv2 = (int)((unsigned char)rc_q2[i2_start + k]) - 33;
                merge_overlap_base(b1c, qv1, b2c, qv2, (k >= best_ov / 2) ? 1 : 0, &ms[mlen], &mq[mlen]);
                mlen++;
            }
        }
        if ((int32_t)mlen < (cfg->min_len > 0 ? cfg->min_len : 20)) continue;
        ms[mlen] = '\0';
        mq[mlen] = '\0';

        st.merged_reads++;
        if (meta_out_write_fastq(&go, r1.name, ms, mq) != 0) { err = 1; break; }
    }

    free(s1); free(q1); free(s2); free(q2);
    free(rc_s2); free(rc_q2); free(ms); free(mq);
    if (meta_out_close(&go) != 0) err = 1;
    if (r1.io_err || r2.io_err) err = 1;
    meta_fastx_close(&r1);
    meta_fastx_close(&r2);
    if (err) return -1;
    if (stats) *stats = st;
    return 0;
}

/* --- Exact ASV Dereplication, PAVA Error Model, Poisson Partitioning, Uchime3 Chimera --- */

typedef struct {
    uint64_t hash;
    char *seq;
    uint32_t *qsum;
    uint32_t len;
    uint64_t count;
    int32_t cluster_id;
    int32_t is_chimera;
    uint64_t assigned_reads;
} DerepEntry;

static uint64_t hash_dna_str(const char *s, size_t len) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)(unsigned char)s[i];
        h *= 0x100000001b3ULL;
    }
    return meta_splitmix64(h);
}

static int cmp_derep_desc(const void *a, const void *b) {
    const DerepEntry *ea = (const DerepEntry *)a;
    const DerepEntry *eb = (const DerepEntry *)b;
    if (ea->count != eb->count) return (eb->count > ea->count) ? 1 : -1;
    return strcmp(ea->seq, eb->seq);
}

static int banded_align_lambda(
    const DerepEntry *center,
    const DerepEntry *query,
    const double err_prob[16][41],
    int band,
    double *out_lambda,
    int *out_subs,
    int *out_indels
) {
    int n = (int)center->len;
    int m = (int)query->len;
    if (abs(n - m) > band) return -1;

    if (n == m) {
        int mm = 0;
        double log_lam = 0.0;
        for (int i = 0; i < n; ++i) {
            int bc = meta_base2bit((unsigned char)center->seq[i]);
            int bq = meta_base2bit((unsigned char)query->seq[i]);
            if (bc < 0 || bq < 0) return -1;
            int qavg = (int)(query->qsum[i] / (query->count > 0 ? query->count : 1));
            if (qavg < 0) qavg = 0;
            if (qavg > 40) qavg = 40;
            double p = err_prob[bc * 4 + bq][qavg];
            if (bc != bq) mm++;
            log_lam += log(p);
        }
        int fast_mm_cap = (n / 35 > 8) ? (n / 35) : 8;
        if (mm <= fast_mm_cap) {
            *out_lambda = exp(log_lam);
            *out_subs = mm;
            *out_indels = 0;
            return mm;
        }
    }

    int width = 2 * band + 3;
    int *dp = (int *)malloc((size_t)(n + 1) * (size_t)width * sizeof(int));
    uint8_t *bt = (uint8_t *)calloc((size_t)(n + 1) * (size_t)width, 1);
    if (!dp || !bt) {
        free(dp); free(bt);
        return -1;
    }
    const int INF = 1000000;
    for (int i = 0; i <= n; ++i) {
        for (int k = 0; k < width; ++k) dp[i * width + k] = INF;
    }
    dp[0 * width + band] = 0;
    for (int k = 1; k <= band && k <= m; ++k) {
        dp[0 * width + (band + k)] = k * 2;
        bt[0 * width + (band + k)] = 2;
    }
    for (int i = 1; i <= n; ++i) {
        int j_min = i - band;
        int j_max = i + band;
        if (j_min < 0) j_min = 0;
        if (j_max > m) j_max = m;
        for (int j = j_min; j <= j_max; ++j) {
            int k = j - i + band;
            int best = INF;
            uint8_t op = 0;
            if (j > 0 && i > 0) {
                int sub_cost = (center->seq[i - 1] == query->seq[j - 1]) ? 0 : 1;
                int v = dp[(i - 1) * width + k] + sub_cost;
                best = v;
                op = 0;
            }
            if (k + 1 < width && dp[(i - 1) * width + (k + 1)] + 2 < best) {
                best = dp[(i - 1) * width + (k + 1)] + 2;
                op = 1;
            }
            if (j > 0 && k - 1 >= 0 && dp[i * width + (k - 1)] + 2 < best) {
                best = dp[i * width + (k - 1)] + 2;
                op = 2;
            }
            dp[i * width + k] = best;
            bt[i * width + k] = op;
        }
    }

    int kf = m - n + band;
    if (kf < 0 || kf >= width || dp[n * width + kf] >= INF / 2) {
        free(dp); free(bt);
        return -1;
    }

    int ci = n, cj = m;
    int subs = 0, indels = 0;
    double log_lam = 0.0;
    int prev_indel = 0;
    while (ci > 0 || cj > 0) {
        int k = cj - ci + band;
        uint8_t op = bt[ci * width + k];
        if (op == 0) {
            int bc = meta_base2bit((unsigned char)center->seq[ci - 1]);
            int bq = meta_base2bit((unsigned char)query->seq[cj - 1]);
            if (bc >= 0 && bq >= 0) {
                int qavg = (int)(query->qsum[cj - 1] / (query->count > 0 ? query->count : 1));
                if (qavg < 0) qavg = 0;
                if (qavg > 40) qavg = 40;
                log_lam += log(err_prob[bc * 4 + bq][qavg]);
                if (bc != bq) subs++;
            }
            ci--; cj--;
            prev_indel = 0;
        } else if (op == 1) {
            indels++;
            log_lam += prev_indel ? log(0.002) : log(0.0002);
            ci--;
            prev_indel = 1;
        } else {
            indels++;
            log_lam += prev_indel ? log(0.002) : log(0.0002);
            cj--;
            prev_indel = 1;
        }
    }

    free(dp);
    free(bt);
    *out_lambda = exp(log_lam);
    *out_subs = subs;
    *out_indels = indels;
    return subs + indels;
}

/* Exact upper-tail Poisson abundance p-value without fixed 128-term truncation:
 * Uses exact log-space ratio series P(X >= n_query | mu) = P(X == n_query) * sum_{j>=0} prod_{m=1..j} (mu / (n_query + m))
 * for n_query > mu (converges monotonically to machine precision in O(sqrt(mu)) terms!), and erfc normal-deviate
 * continuity-corrected upper tail when mu > 1e6 and |n_query - mu| < 8 * sqrt(mu). */
static double abundance_pvalue(uint64_t n_center, double lambda_ij, uint64_t n_query) {
    double mu = (double)n_center * lambda_ij;
    if (mu <= 0.0) return 0.0;
    if (n_query <= 1ULL || (double)n_query <= mu) return 1.0;

    double p_upper = 0.0;
    if (mu > 1e6 && ((double)n_query - mu) < 12.0 * sqrt(mu)) {
        /* Anscombe / Peizer-Pratt Poisson upper tail accurate to <1e-7 for large mu */
        double x = (double)n_query - 0.5;
        double z = sqrt(2.0 * (x * log(x / mu) + mu - x));
        p_upper = 0.5 * erfc(z / 1.4142135623730951);
    } else {
        double log_p0 = -mu + (double)n_query * log(mu) - lgamma((double)n_query + 1.0);
        if (log_p0 < -740.0) return 0.0;
        double rel_term = 1.0;
        double rel_sum = 1.0;
        for (uint64_t m = 1; m <= 200000ULL; ++m) {
            rel_term *= mu / ((double)n_query + (double)m);
            rel_sum += rel_term;
            if (rel_term <= rel_sum * 1e-15) break;
        }
        p_upper = exp(log_p0 + log(rel_sum));
    }

    double denom = (mu < 1e-5) ? mu : (1.0 - exp(-mu));
    double pa = p_upper / denom;
    if (pa > 1.0) pa = 1.0;
    if (pa < 0.0) pa = 0.0;
    return pa;
}

static void pava_nonincreasing(double *y, const double *w, int n) {
    double val[64], wt[64];
    int len[64];
    int nb = 0;
    for (int i = 0; i < n; ++i) {
        val[nb] = y[i];
        wt[nb] = (w[i] > 1.0) ? w[i] : 1.0;
        len[nb] = 1;
        nb++;
        while (nb >= 2 && val[nb - 2] < val[nb - 1]) {
            double tot_w = wt[nb - 2] + wt[nb - 1];
            val[nb - 2] = (val[nb - 2] * wt[nb - 2] + val[nb - 1] * wt[nb - 1]) / tot_w;
            wt[nb - 2] = tot_w;
            len[nb - 2] += len[nb - 1];
            nb--;
        }
    }
    int pos = 0;
    for (int b = 0; b < nb; ++b) {
        for (int k = 0; k < len[b]; ++k) y[pos++] = val[b];
    }
}

/* Two-parent prefix/suffix bimera check supporting exact bimeras at min_fold_parent AND
 * high-abundance-skew (>=8x parent) 1-2 mismatch PCR bimeras with >=4 chimera votes per side. */
static int is_exact_bimera(
    const DerepEntry *cand,
    const DerepEntry *asvs,
    int n_parents,
    double min_fold_parent
) {
    uint64_t min_parent_cnt = (uint64_t)ceil((double)cand->count * min_fold_parent);
    size_t clen = cand->len;
    if (clen < 40) return 0;

    int eligible_idx[512];
    int ne = 0;
    for (int i = 0; i < n_parents && ne < 512; ++i) {
        if (asvs[i].count >= min_parent_cnt && !asvs[i].is_chimera && asvs[i].len >= 32) {
            eligible_idx[ne++] = i;
        }
    }
    if (ne < 2) return 0;

    for (int a = 0; a < ne; ++a) {
        const DerepEntry *pa_e = &asvs[eligible_idx[a]];
        const char *pa = pa_e->seq;
        size_t pa_len = pa_e->len;
        size_t max_p = (clen < pa_len) ? clen : pa_len;
        size_t lpref = 0;
        while (lpref < max_p && pa[lpref] == cand->seq[lpref]) lpref++;
        if (lpref < 16 || lpref == clen) continue;

        for (int b = 0; b < ne; ++b) {
            if (a == b) continue;
            const DerepEntry *pb_e = &asvs[eligible_idx[b]];
            const char *pb = pb_e->seq;
            size_t pb_len = pb_e->len;
            size_t max_s = (clen < pb_len) ? clen : pb_len;
            size_t lsuf = 0;
            while (lsuf < max_s && pb[pb_len - 1 - lsuf] == cand->seq[clen - 1 - lsuf]) lsuf++;
            if (lsuf >= 16 && lsuf < clen && lpref + lsuf >= clen) {
                int eq_a = (pa_len == clen && memcmp(pa, cand->seq, clen) == 0);
                int eq_b = (pb_len == clen && memcmp(pb, cand->seq, clen) == 0);
                if (!eq_a && !eq_b) {
                    return 1;
                }
            }
        }
    }

    /* UCHIME-style near-exact bimera pass (<=2 PCR/primer mismatches, >=8x parent abundance, >=4 votes vs each single parent) */
    if (clen >= 120 && clen <= 2048) {
        uint64_t skew8_cnt = cand->count * 8ULL;
        int skew_idx[256];
        int ns = 0;
        for (int i = 0; i < ne && ns < 256; ++i) {
            const DerepEntry *pe = &asvs[eligible_idx[i]];
            if (pe->count >= skew8_cnt && pe->len >= 80) {
                skew_idx[ns++] = eligible_idx[i];
            }
        }
        if (ns >= 2) {
            uint16_t pref_mm[2049];
            uint16_t suf_mm[2049];
            for (int a = 0; a < ns; ++a) {
                const DerepEntry *pa_e = &asvs[skew_idx[a]];
                size_t pa_len = pa_e->len;
                size_t lim_p = (clen < pa_len) ? clen : pa_len;
                if (lim_p < 48) continue;
                pref_mm[0] = 0;
                for (size_t k = 0; k < lim_p; ++k) {
                    pref_mm[k + 1] = (uint16_t)(pref_mm[k] + (pa_e->seq[k] != cand->seq[k] ? 1 : 0));
                }
                /* Find furthest prefix split s where pref_mm[s] <= 2 */
                size_t max_s_a = 0;
                for (size_t s = 24; s <= lim_p; ++s) {
                    if (pref_mm[s] <= 2) max_s_a = s;
                }
                if (max_s_a < 24) continue;
                int tot_mm_a = (int)pref_mm[lim_p] + (int)((clen > pa_len) ? (clen - pa_len) : (pa_len - clen));
                if (tot_mm_a < 6) continue;

                for (int b = 0; b < ns; ++b) {
                    if (a == b) continue;
                    const DerepEntry *pb_e = &asvs[skew_idx[b]];
                    size_t pb_len = pb_e->len;
                    size_t lim_s = (clen < pb_len) ? clen : pb_len;
                    if (lim_s < 48 || max_s_a + lim_s < clen) continue;
                    suf_mm[0] = 0;
                    for (size_t k = 0; k < lim_s; ++k) {
                        suf_mm[k + 1] = (uint16_t)(suf_mm[k] + (pb_e->seq[pb_len - 1 - k] != cand->seq[clen - 1 - k] ? 1 : 0));
                    }
                    int tot_mm_b = (int)suf_mm[lim_s] + (int)((clen > pb_len) ? (clen - pb_len) : (pb_len - clen));
                    if (tot_mm_b < 6) continue;

                    size_t s_lo = (clen > lim_s) ? (clen - lim_s) : 24;
                    if (s_lo < 24) s_lo = 24;
                    size_t s_hi = (max_s_a < clen - 24) ? max_s_a : (clen - 24);
                    for (size_t s = s_lo; s <= s_hi; ++s) {
                        int b_mm = (int)pref_mm[s] + (int)suf_mm[clen - s];
                        if (b_mm <= 2 && tot_mm_a >= b_mm + 4 && tot_mm_b >= b_mm + 4) {
                            return 1;
                        }
                    }
                }
            }
        }
    }
    return 0;
}

static void free_derep_ht(DerepEntry *ht, size_t cap) {
    if (!ht) return;
    for (size_t i = 0; i < cap; ++i) {
        if (ht[i].seq) {
            free(ht[i].seq);
            free(ht[i].qsum);
        }
    }
    free(ht);
}

int meta_denoise_fastq(
    const char *filtered_fq,
    const MetaDenoiseConfig *cfg,
    const char *out_asv_tsv,
    uint64_t *out_denoised_reads,
    uint64_t *out_nonchim_reads,
    uint32_t *out_n_asvs
) {
    if (!filtered_fq || !out_asv_tsv) return -1;
    MetaFastxReader r;
    if (meta_fastx_open(&r, filtered_fq) != 0) return -1;

    size_t ht_cap = 16384;
    DerepEntry *ht = (DerepEntry *)calloc(ht_cap, sizeof(DerepEntry));
    if (!ht) {
        meta_fastx_close(&r);
        return -1;
    }
    size_t n_uniq = 0;

    while (meta_fastx_next(&r)) {
        if (r.seq_len == 0) continue;
        if ((n_uniq + 1) * 2 >= ht_cap) {
            size_t ncap = ht_cap * 2;
            DerepEntry *nht = (DerepEntry *)calloc(ncap, sizeof(DerepEntry));
            if (!nht) {
                free_derep_ht(ht, ht_cap);
                meta_fastx_close(&r);
                return -1;
            }
            for (size_t i = 0; i < ht_cap; ++i) {
                if (ht[i].seq) {
                    size_t slot = (size_t)(ht[i].hash & (ncap - 1));
                    while (nht[slot].seq) slot = (slot + 1) & (ncap - 1);
                    nht[slot] = ht[i];
                }
            }
            free(ht);
            ht = nht;
            ht_cap = ncap;
        }
        uint64_t h = hash_dna_str(r.seq, r.seq_len);
        size_t slot = (size_t)(h & (ht_cap - 1));
        while (ht[slot].seq) {
            if (ht[slot].hash == h && ht[slot].len == (uint32_t)r.seq_len && strcmp(ht[slot].seq, r.seq) == 0) {
                ht[slot].count++;
                for (size_t k = 0; k < r.seq_len; ++k) {
                    int q = (int)((unsigned char)r.qual[k]) - 33;
                    if (q < 0) q = 0;
                    if (q > 40) q = 40;
                    ht[slot].qsum[k] += (uint32_t)q;
                }
                goto next_read;
            }
            slot = (slot + 1) & (ht_cap - 1);
        }
        ht[slot].hash = h;
        ht[slot].len = (uint32_t)r.seq_len;
        ht[slot].seq = meta_c_strdup(r.seq);
        ht[slot].qsum = (uint32_t *)calloc(r.seq_len, sizeof(uint32_t));
        if (!ht[slot].seq || !ht[slot].qsum) {
            free(ht[slot].seq);
            free(ht[slot].qsum);
            ht[slot].seq = NULL;
            ht[slot].qsum = NULL;
            free_derep_ht(ht, ht_cap);
            meta_fastx_close(&r);
            return -1;
        }
        ht[slot].count = 1;
        ht[slot].cluster_id = -1;
        for (size_t k = 0; k < r.seq_len; ++k) {
            int q = (int)((unsigned char)r.qual[k]) - 33;
            if (q < 0) q = 0;
            if (q > 40) q = 40;
            ht[slot].qsum[k] = (uint32_t)q;
        }
        n_uniq++;
next_read:;
    }
    int r_err = r.io_err;
    meta_fastx_close(&r);
    if (r_err) {
        free_derep_ht(ht, ht_cap);
        return -1;
    }

    if (n_uniq == 0) {
        free(ht);
        FILE *fo = fopen(out_asv_tsv, "w");
        if (!fo) return -1;
        fprintf(fo, "sequence\tabundance\tis_chimera\n");
        if (fclose(fo) != 0) return -1;
        if (out_denoised_reads) *out_denoised_reads = 0;
        if (out_nonchim_reads) *out_nonchim_reads = 0;
        if (out_n_asvs) *out_n_asvs = 0;
        return 0;
    }

    DerepEntry *uniq = (DerepEntry *)malloc(n_uniq * sizeof(DerepEntry));
    if (!uniq) {
        free_derep_ht(ht, ht_cap);
        return -1;
    }
    size_t upos = 0;
    for (size_t i = 0; i < ht_cap; ++i) {
        if (ht[i].seq) uniq[upos++] = ht[i];
    }
    free(ht);
    qsort(uniq, n_uniq, sizeof(DerepEntry), cmp_derep_desc);

    double err_prob[16][41];
    for (int q = 0; q <= 40; ++q) {
        double e = pow(10.0, -0.1 * (double)(q < 2 ? 2 : q));
        if (e > 0.25) e = 0.25;
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 4; ++b) {
                err_prob[a * 4 + b][q] = (a == b) ? (1.0 - e) : (e / 3.0);
            }
        }
    }

    double trans_cnt[16][41];
    double base_tot[4][41];
    memset(trans_cnt, 0, sizeof(trans_cnt));
    memset(base_tot, 0, sizeof(base_tot));

    size_t n_learn_centers = (n_uniq < 32) ? n_uniq : 32;
    size_t n_learn_queries = (n_uniq < 2000) ? n_uniq : 2000;
    for (size_t j = 1; j < n_learn_queries; ++j) {
        for (size_t c = 0; c < n_learn_centers && c < j; ++c) {
            if (uniq[c].len == uniq[j].len && uniq[c].count >= uniq[j].count * 4) {
                int mm = 0;
                for (uint32_t k = 0; k < uniq[j].len; ++k) {
                    if (uniq[c].seq[k] != uniq[j].seq[k] && ++mm > 3) break;
                }
                if (mm > 0 && mm <= 3) {
                    for (uint32_t k = 0; k < uniq[j].len; ++k) {
                        int bc = meta_base2bit((unsigned char)uniq[c].seq[k]);
                        int bq = meta_base2bit((unsigned char)uniq[j].seq[k]);
                        if (bc >= 0 && bq >= 0) {
                            int qv = (int)(uniq[j].qsum[k] / uniq[j].count);
                            if (qv < 0) qv = 0;
                            if (qv > 40) qv = 40;
                            trans_cnt[bc * 4 + bq][qv] += (double)uniq[j].count;
                            base_tot[bc][qv] += (double)uniq[j].count;
                        }
                    }
                    break;
                }
            }
        }
    }
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            if (a == b) continue;
            double rate_q[41], wt_q[41];
            for (int q = 0; q <= 40; ++q) {
                double prior_e = pow(10.0, -0.1 * (double)(q < 2 ? 2 : q)) / 3.0;
                rate_q[q] = (trans_cnt[a * 4 + b][q] + 10.0 * prior_e) / (base_tot[a][q] + 10.0);
                if (rate_q[q] < 1e-7) rate_q[q] = 1e-7;
                if (rate_q[q] > 0.10) rate_q[q] = 0.10;
                wt_q[q] = base_tot[a][q] + 10.0;
            }
            pava_nonincreasing(rate_q, wt_q, 41);
            for (int q = 0; q <= 40; ++q) {
                err_prob[a * 4 + b][q] = rate_q[q];
            }
        }
        for (int q = 0; q <= 40; ++q) {
            double s_err = 0.0;
            for (int b = 0; b < 4; ++b) {
                if (b != a) s_err += err_prob[a * 4 + b][q];
            }
            err_prob[a * 4 + a][q] = (s_err < 0.95) ? (1.0 - s_err) : 0.05;
        }
    }

    double omega_a = (cfg && cfg->omega_a > 0.0) ? cfg->omega_a : 1e-40;
    uint32_t min_abund = (cfg && cfg->min_abundance > 0) ? cfg->min_abundance : 2U;
    int band = (cfg && cfg->band_size > 0) ? cfg->band_size : 16;
    uint32_t max_cands = (cfg && cfg->max_candidates > 0) ? cfg->max_candidates : 8192U;

    size_t *centers = (size_t *)malloc(n_uniq * sizeof(size_t));
    if (!centers) {
        for (size_t i = 0; i < n_uniq; ++i) { free(uniq[i].seq); free(uniq[i].qsum); }
        free(uniq);
        return -1;
    }
    size_t n_centers = 0;

    size_t limit_u = (n_uniq < (size_t)max_cands) ? n_uniq : (size_t)max_cands;
    for (size_t j = 0; j < n_uniq; ++j) {
        if (j >= limit_u && uniq[j].count < min_abund) {
            int best_c = -1;
            double best_lik = 0.0;
            for (size_t c = 0; c < n_centers && c < 256; ++c) {
                size_t ci = centers[c];
                int max_err_ed = (int)(0.025 * (double)uniq[ci].len);
                if (max_err_ed < 6) max_err_ed = 6;
                double lam = 0.0;
                int subs = 0, ind = 0;
                if (banded_align_lambda(&uniq[ci], &uniq[j], err_prob, band, &lam, &subs, &ind) >= 0) {
                    double expected = (double)uniq[ci].count * lam;
                    if (expected > best_lik && subs + ind <= max_err_ed) {
                        best_lik = expected;
                        best_c = (int)c;
                    }
                }
            }
            if (best_c >= 0) {
                uniq[j].cluster_id = best_c;
                uniq[centers[best_c]].assigned_reads += uniq[j].count;
            }
            continue;
        }

        int absorbed_by = -1;
        double best_pa = 0.0;
        double best_lam = -1.0;
        for (size_t c = 0; c < n_centers; ++c) {
            size_t ci = centers[c];
            int max_err_ed = (int)(0.025 * (double)uniq[ci].len);
            if (max_err_ed < 6) max_err_ed = 6;
            double lam = 0.0;
            int subs = 0, ind = 0;
            int ed = banded_align_lambda(&uniq[ci], &uniq[j], err_prob, band, &lam, &subs, &ind);
            if (ed < 0 || ed > max_err_ed) continue;
            double pa = abundance_pvalue(uniq[ci].assigned_reads, lam, uniq[j].count);
            if (pa >= omega_a || uniq[j].count < min_abund) {
                if (pa > best_pa || (pa == best_pa && lam > best_lam)) {
                    best_pa = pa;
                    best_lam = lam;
                    absorbed_by = (int)c;
                }
            }
        }

        if (absorbed_by >= 0) {
            uniq[j].cluster_id = absorbed_by;
            uniq[centers[absorbed_by]].assigned_reads += uniq[j].count;
        } else if (uniq[j].count >= min_abund || n_centers == 0) {
            uniq[j].cluster_id = (int32_t)n_centers;
            uniq[j].assigned_reads = uniq[j].count;
            centers[n_centers++] = j;
        }
    }

    DerepEntry *asvs = (DerepEntry *)malloc((n_centers > 0 ? n_centers : 1) * sizeof(DerepEntry));
    if (!asvs) {
        free(centers);
        for (size_t i = 0; i < n_uniq; ++i) { free(uniq[i].seq); free(uniq[i].qsum); }
        free(uniq);
        return -1;
    }
    for (size_t c = 0; c < n_centers; ++c) {
        asvs[c] = uniq[centers[c]];
        asvs[c].count = asvs[c].assigned_reads;
        asvs[c].is_chimera = 0;
    }
    if (n_centers > 1) qsort(asvs, n_centers, sizeof(DerepEntry), cmp_derep_desc);

    int run_chim = (!cfg || cfg->run_chimera != 0) ? 1 : 0;
    double min_fold = (cfg && cfg->min_fold_parent > 0.0) ? cfg->min_fold_parent : 1.5;
    if (run_chim && n_centers >= 3) {
        for (size_t c = 2; c < n_centers; ++c) {
            if (is_exact_bimera(&asvs[c], asvs, (int)c, min_fold)) {
                asvs[c].is_chimera = 1;
            }
        }
    }

    FILE *fo = fopen(out_asv_tsv, "w");
    if (!fo) {
        free(asvs); free(centers);
        for (size_t i = 0; i < n_uniq; ++i) { free(uniq[i].seq); free(uniq[i].qsum); }
        free(uniq);
        return -1;
    }
    fprintf(fo, "sequence\tabundance\tis_chimera\n");
    uint64_t denoised_sum = 0, nonchim_sum = 0;
    uint32_t nonchim_asvs = 0;
    for (size_t c = 0; c < n_centers; ++c) {
        denoised_sum += asvs[c].count;
        if (!asvs[c].is_chimera) {
            nonchim_sum += asvs[c].count;
            nonchim_asvs++;
        }
        fprintf(fo, "%s\t%llu\t%d\n", asvs[c].seq, (unsigned long long)asvs[c].count, (int)asvs[c].is_chimera);
    }
    int ferr = ferror(fo);
    if (fclose(fo) != 0) ferr = 1;

    if (out_denoised_reads) *out_denoised_reads = denoised_sum;
    if (out_nonchim_reads) *out_nonchim_reads = nonchim_sum;
    if (out_n_asvs) *out_n_asvs = nonchim_asvs;

    free(asvs);
    free(centers);
    for (size_t i = 0; i < n_uniq; ++i) {
        free(uniq[i].seq);
        free(uniq[i].qsum);
    }
    free(uniq);
    return ferr ? -1 : 0;
}

static float extract_best_homologous_window_8mers(
    const char *ref_seq,
    size_t win_bp,
    const uint64_t *q_seen_bits,
    const float *word_delta,
    uint16_t *out_win_words,
    size_t max_win_words,
    size_t *out_n_words
) {
    size_t rlen = strlen(ref_seq);
    *out_n_words = 0;
    if (rlen < 8) return 0.0f;
    if (rlen > 4096) rlen = 4096;
    if (win_bp >= rlen) win_bp = rlen;

    float pos_wt[4096];
    memset(pos_wt, 0, rlen * sizeof(float));
    uint32_t kmer = 0;
    int valid = 0;
    for (size_t i = 0; i < rlen; ++i) {
        int b = meta_base2bit((unsigned char)ref_seq[i]);
        if (b < 0) { valid = 0; kmer = 0; continue; }
        kmer = ((kmer << 2) | (uint32_t)b) & 0xFFFFU;
        if (++valid >= 8) {
            if ((q_seen_bits[kmer >> 6] & (1ULL << (kmer & 63U))) != 0) {
                pos_wt[i] = word_delta[kmer];
            }
        }
    }

    float cur_sum = 0.0f;
    for (size_t i = 0; i < win_bp; ++i) cur_sum += pos_wt[i];
    float best_sum = cur_sum;
    size_t best_end = win_bp;
    for (size_t i = win_bp; i < rlen; ++i) {
        cur_sum += pos_wt[i] - pos_wt[i - win_bp];
        if (cur_sum > best_sum) {
            best_sum = cur_sum;
            best_end = i + 1U;
        }
    }

    size_t w_start = (best_end > win_bp) ? (best_end - win_bp) : 0U;
    uint64_t seen_w[1024];
    memset(seen_w, 0, sizeof(seen_w));
    kmer = 0;
    valid = 0;
    float distinct_score = 0.0f;
    size_t nw_out = 0;
    for (size_t i = w_start; i < best_end; ++i) {
        int b = meta_base2bit((unsigned char)ref_seq[i]);
        if (b < 0) { valid = 0; kmer = 0; continue; }
        kmer = ((kmer << 2) | (uint32_t)b) & 0xFFFFU;
        if (++valid >= 8) {
            uint64_t mask = 1ULL << (kmer & 63U);
            size_t word = kmer >> 6;
            if ((seen_w[word] & mask) == 0) {
                seen_w[word] |= mask;
                if (nw_out < max_win_words) out_win_words[nw_out++] = (uint16_t)kmer;
                if ((q_seen_bits[word] & mask) != 0) distinct_score += word_delta[kmer];
            }
        }
    }
    *out_n_words = nw_out;
    return distinct_score;
}

static size_t extract_distinct_8mers(const char *seq, uint16_t *out_8mers, size_t max_out) {
    size_t len = strlen(seq);
    if (len < 8) return 0;
    uint64_t seen[1024];
    memset(seen, 0, sizeof(seen));
    uint32_t kmer = 0;
    int valid = 0;
    size_t n = 0;
    for (size_t i = 0; i < len; ++i) {
        int b = meta_base2bit((unsigned char)seq[i]);
        if (b < 0) { valid = 0; kmer = 0; continue; }
        kmer = ((kmer << 2) | (uint32_t)b) & 0xFFFFU;
        if (++valid >= 8) {
            uint64_t mask = 1ULL << (kmer & 63U);
            size_t word = kmer >> 6;
            if ((seen[word] & mask) == 0) {
                seen[word] |= mask;
                if (n < max_out) out_8mers[n++] = (uint16_t)kmer;
            }
        }
    }
    return n;
}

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
) {
    if (!query_seqs || n_queries <= 0 || !ref_seqs || n_refs <= 0 || !out_best_ref) return -1;
    (void)threads;
    if (n_bootstraps <= 0) n_bootstraps = 100;

    uint32_t *bucket_counts = (uint32_t *)calloc(65536, sizeof(uint32_t));
    uint16_t **ref_words = (uint16_t **)calloc((size_t)n_refs, sizeof(uint16_t *));
    uint16_t *ref_nwords = (uint16_t *)calloc((size_t)n_refs, sizeof(uint16_t));
    if (!bucket_counts || !ref_words || !ref_nwords) {
        free(bucket_counts); free(ref_words); free(ref_nwords);
        return -1;
    }

    uint16_t tmp_w[8192];
    for (int32_t r = 0; r < n_refs; ++r) {
        size_t nw = extract_distinct_8mers(ref_seqs[r], tmp_w, 8192);
        ref_nwords[r] = (uint16_t)nw;
        ref_words[r] = (uint16_t *)malloc((nw > 0 ? nw : 1) * sizeof(uint16_t));
        if (!ref_words[r]) {
            for (int32_t k = 0; k < r; ++k) free(ref_words[k]);
            free(ref_words); free(ref_nwords); free(bucket_counts);
            return -1;
        }
        if (nw > 0) memcpy(ref_words[r], tmp_w, nw * sizeof(uint16_t));
        for (size_t i = 0; i < nw; ++i) {
            bucket_counts[tmp_w[i]]++;
        }
    }

    uint32_t *bucket_offs = (uint32_t *)malloc(65537 * sizeof(uint32_t));
    if (!bucket_offs) {
        for (int32_t k = 0; k < n_refs; ++k) free(ref_words[k]);
        free(ref_words); free(ref_nwords); free(bucket_counts);
        return -1;
    }
    bucket_offs[0] = 0;
    for (int w = 0; w < 65536; ++w) {
        bucket_offs[w + 1] = bucket_offs[w] + bucket_counts[w];
    }
    uint32_t *postings = (uint32_t *)malloc(((size_t)bucket_offs[65536] + 1) * sizeof(uint32_t));
    uint32_t *cur = (uint32_t *)calloc(65536, sizeof(uint32_t));
    float *word_delta = (float *)malloc(65536 * sizeof(float));
    if (!postings || !cur || !word_delta) {
        for (int32_t k = 0; k < n_refs; ++k) free(ref_words[k]);
        free(ref_words); free(ref_nwords); free(bucket_counts);
        free(bucket_offs); free(postings); free(cur); free(word_delta);
        return -1;
    }
    for (int32_t r = 0; r < n_refs; ++r) {
        uint16_t nw = ref_nwords[r];
        for (uint16_t i = 0; i < nw; ++i) {
            uint16_t w = ref_words[r][i];
            postings[bucket_offs[w] + cur[w]++] = (uint32_t)r;
        }
        free(ref_words[r]);
    }
    free(ref_words);
    free(ref_nwords);
    free(cur);

    for (int w = 0; w < 65536; ++w) {
        double pw = ((double)bucket_counts[w] + 0.5) / ((double)n_refs + 1.0);
        word_delta[w] = (float)log((1.0 + pw) / pw);
    }

    int omp_err = 0;
#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
#pragma omp parallel reduction(|:omp_err)
#endif
    {
        float *scores = (float *)malloc((size_t)n_refs * sizeof(float));
        uint16_t qwords[8192];
        int32_t *boot_winners = (int32_t *)malloc((size_t)n_bootstraps * sizeof(int32_t));
        if (!scores || !boot_winners) {
            omp_err = 1;
        }

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
        for (int32_t q = 0; q < n_queries; ++q) {
            if (omp_err) continue;
            size_t qlen = strlen(query_seqs[q]);
            char *rc_q = (char *)malloc(qlen + 1);
            if (!rc_q) { omp_err = 1; continue; }
            for (size_t i = 0; i < qlen; ++i) rc_q[i] = meta_comp_char(query_seqs[q][qlen - 1 - i]);
            rc_q[qlen] = '\0';

            uint16_t qw_fwd[8192], qw_rc[8192];
            size_t nw_f = extract_distinct_8mers(query_seqs[q], qw_fwd, 8192);
            size_t nw_r = extract_distinct_8mers(rc_q, qw_rc, 8192);
            free(rc_q);

            memset(scores, 0, (size_t)n_refs * sizeof(float));
            for (size_t i = 0; i < nw_f; ++i) {
                uint16_t w = qw_fwd[i];
                float d = word_delta[w];
                uint32_t s = bucket_offs[w], e = bucket_offs[w + 1];
                for (uint32_t p = s; p < e; ++p) scores[postings[p]] += d;
            }
            int32_t best_f = 0;
            float max_f = scores[0];
            for (int32_t r = 1; r < n_refs; ++r) {
                if (scores[r] > max_f) { max_f = scores[r]; best_f = r; }
            }

            memset(scores, 0, (size_t)n_refs * sizeof(float));
            for (size_t i = 0; i < nw_r; ++i) {
                uint16_t w = qw_rc[i];
                float d = word_delta[w];
                uint32_t s = bucket_offs[w], e = bucket_offs[w + 1];
                for (uint32_t p = s; p < e; ++p) scores[postings[p]] += d;
            }
            int32_t best_r = 0;
            float max_r = scores[0];
            for (int32_t r = 1; r < n_refs; ++r) {
                if (scores[r] > max_r) { max_r = scores[r]; best_r = r; }
            }

            size_t nw = nw_f;
            int32_t map_best = best_f;
            if (max_r > max_f) {
                memcpy(qwords, qw_rc, nw_r * sizeof(uint16_t));
                nw = nw_r;
                map_best = best_r;
                /* Recompute scores[] on chosen reverse-complement orientation */
            } else {
                memcpy(qwords, qw_fwd, nw_f * sizeof(uint16_t));
                memset(scores, 0, (size_t)n_refs * sizeof(float));
                for (size_t i = 0; i < nw_f; ++i) {
                    uint16_t w = qw_fwd[i];
                    float d = word_delta[w];
                    uint32_t s = bucket_offs[w], e = bucket_offs[w + 1];
                    for (uint32_t p = s; p < e; ++p) scores[postings[p]] += d;
                }
            }

            if (nw == 0) {
                out_best_ref[q] = map_best;
                if (out_boot_hits) out_boot_hits[q] = 0;
                if (out_rank_conf && n_ranks > 0) {
                    for (int k = 0; k < n_ranks; ++k) out_rank_conf[q * n_ranks + k] = 0;
                }
                continue;
            }

            /* Localize partial-amplicon scoring (e.g. V4 / V3-V4 vs full-length 16S) across top-48 candidates
             * so random flanking 8-mer collisions outside the amplified window never override in-window matches. */
            uint64_t q_bits[1024];
            memset(q_bits, 0, sizeof(q_bits));
            for (size_t i = 0; i < nw; ++i) {
                q_bits[qwords[i] >> 6] |= (1ULL << (qwords[i] & 63U));
            }
            int32_t top_idx[48];
            float top_sc[48];
            int n_top = 0;
            for (int32_t r = 0; r < n_refs; ++r) {
                float sc = scores[r];
                if (n_top < 48) {
                    int ins = n_top++;
                    while (ins > 0 && sc > top_sc[ins - 1]) {
                        top_sc[ins] = top_sc[ins - 1];
                        top_idx[ins] = top_idx[ins - 1];
                        ins--;
                    }
                    top_sc[ins] = sc;
                    top_idx[ins] = r;
                } else if (sc > top_sc[47]) {
                    int ins = 47;
                    while (ins > 0 && sc > top_sc[ins - 1]) {
                        top_sc[ins] = top_sc[ins - 1];
                        top_idx[ins] = top_idx[ins - 1];
                        ins--;
                    }
                    top_sc[ins] = sc;
                    top_idx[ins] = r;
                }
            }

            size_t win_bp = qlen + 48;
            uint16_t (*top_words)[1200] = NULL;
            size_t top_nw[48];
            if (qlen < 1050 && n_top > 0) {
                top_words = (uint16_t (*)[1200])malloc((size_t)n_top * sizeof(*top_words));
                if (!top_words) { omp_err = 1; continue; }
                float best_w = -1.0f;
                for (int t = 0; t < n_top; ++t) {
                    int32_t r = top_idx[t];
                    float wsc = extract_best_homologous_window_8mers(
                        ref_seqs[r], win_bp, q_bits, word_delta, top_words[t], 1200, &top_nw[t]
                    );
                    top_sc[t] = wsc;
                    if (wsc > best_w) {
                        best_w = wsc;
                        map_best = r;
                    }
                }
            }

            size_t sub_m = nw / 8;
            if (sub_m < 12) sub_m = (nw < 12) ? nw : 12;
            uint64_t rng = meta_splitmix64((uint64_t)seed ^ ((uint64_t)q * 0x9e3779b97f4a7c15ULL));
            int32_t exact_ref_hits = 0;
            uint8_t *draw_mult = (qlen < 1050 && top_words != NULL) ? (uint8_t *)calloc(65536, 1) : NULL;

            for (int32_t b = 0; b < n_bootstraps; ++b) {
                int32_t bw = 0;
                float bmax = -1.0f;
                uint32_t n_ties = 0;
                if (draw_mult != NULL && top_words != NULL) {
                    uint16_t drawn_list[1024];
                    size_t n_drawn_u = 0;
                    for (size_t m = 0; m < sub_m; ++m) {
                        rng = meta_splitmix64(rng);
                        uint16_t w = qwords[rng % nw];
                        if (draw_mult[w] == 0 && n_drawn_u < 1024) drawn_list[n_drawn_u++] = w;
                        if (draw_mult[w] < 255) draw_mult[w]++;
                    }
                    for (int t = 0; t < n_top; ++t) {
                        int32_t r = top_idx[t];
                        float wsc = 0.0f;
                        const uint16_t *tw = top_words[t];
                        size_t tnw = top_nw[t];
                        for (size_t z = 0; z < tnw; ++z) {
                            uint16_t kw = tw[z];
                            uint8_t mu = draw_mult[kw];
                            if (mu > 0) wsc += (float)mu * word_delta[kw];
                        }
                        if (wsc > bmax + 1e-4f) {
                            bmax = wsc;
                            bw = r;
                            n_ties = 1;
                        } else if (fabsf(wsc - bmax) <= 1e-4f) {
                            n_ties++;
                            rng = meta_splitmix64(rng);
                            if ((rng % n_ties) == 0) bw = r;
                        }
                    }
                    for (size_t z = 0; z < n_drawn_u; ++z) draw_mult[drawn_list[z]] = 0;
                } else {
                    memset(scores, 0, (size_t)n_refs * sizeof(float));
                    for (size_t m = 0; m < sub_m; ++m) {
                        rng = meta_splitmix64(rng);
                        uint16_t w = qwords[rng % nw];
                        float d = word_delta[w];
                        uint32_t s = bucket_offs[w], e = bucket_offs[w + 1];
                        for (uint32_t p = s; p < e; ++p) scores[postings[p]] += d;
                    }
                    for (int32_t r = 0; r < n_refs; ++r) {
                        float sc = scores[r];
                        if (sc > bmax + 1e-4f) {
                            bmax = sc;
                            bw = r;
                            n_ties = 1;
                        } else if (fabsf(sc - bmax) <= 1e-4f) {
                            n_ties++;
                            rng = meta_splitmix64(rng);
                            if ((rng % n_ties) == 0) bw = r;
                        }
                    }
                }
                boot_winners[b] = bw;
                if (bw == map_best) exact_ref_hits++;
            }

            if (out_rank_conf && ref_taxon_ranks && n_ranks > 0) {
                /* Plurality lineage across bootstrap winners with hierarchical parent consistency */
                int32_t chosen_lineage[16];
                int max_rk = (n_ranks <= 16) ? n_ranks : 16;
                for (int k = 0; k < max_rk; ++k) {
                    int32_t best_tax = 0;
                    int32_t best_cnt = 0;
                    for (int32_t b = 0; b < n_bootstraps; ++b) {
                        int32_t r_b = boot_winners[b];
                        if (k > 0 && ref_taxon_ranks[r_b * n_ranks + (k - 1)] != chosen_lineage[k - 1]) continue;
                        int32_t cand_tax = ref_taxon_ranks[r_b * n_ranks + k];
                        if (cand_tax == 0) continue;
                        int32_t c_cnt = 0;
                        for (int32_t b2 = 0; b2 < n_bootstraps; ++b2) {
                            int32_t r_b2 = boot_winners[b2];
                            if (k > 0 && ref_taxon_ranks[r_b2 * n_ranks + (k - 1)] != chosen_lineage[k - 1]) continue;
                            if (ref_taxon_ranks[r_b2 * n_ranks + k] == cand_tax) c_cnt++;
                        }
                        if (c_cnt > best_cnt) {
                            best_cnt = c_cnt;
                            best_tax = cand_tax;
                        }
                    }
                    chosen_lineage[k] = best_tax;
                    out_rank_conf[q * n_ranks + k] = best_cnt;
                }
                /* Pick representative reference matching the deepest plurality rank */
                int32_t best_rep = map_best;
                int best_match_depth = -1;
                float best_rep_sc = -1.0f;
                for (int t = 0; t < n_top; ++t) {
                    int32_t r = top_idx[t];
                    int md = 0;
                    for (int k = 0; k < max_rk; ++k) {
                        if (chosen_lineage[k] != 0 && ref_taxon_ranks[r * n_ranks + k] == chosen_lineage[k]) md = k + 1;
                        else break;
                    }
                    if (md > best_match_depth || (md == best_match_depth && top_sc[t] > best_rep_sc)) {
                        best_match_depth = md;
                        best_rep_sc = top_sc[t];
                        best_rep = r;
                    }
                }
                map_best = best_rep;
            }
            out_best_ref[q] = map_best;
            if (out_boot_hits) out_boot_hits[q] = exact_ref_hits;
            free(draw_mult);
            free(top_words);
        }

        free(scores);
        free(boot_winners);
    }

    free(word_delta);
    free(postings);
    free(bucket_offs);
    free(bucket_counts);
    return omp_err ? -1 : 0;
}
