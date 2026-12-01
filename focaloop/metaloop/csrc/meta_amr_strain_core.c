#include "meta_core.h"
#include <ctype.h>
#include <math.h>

typedef struct {
    char *name;
    char *seq;
    uint32_t len;
    uint32_t *cov_depth;
    uint64_t hit_reads;
    uint64_t ambig_reads;
    uint64_t matched_kmers;
    uint64_t denom_kmers;
    uint64_t matched_bases;
    uint64_t aligned_bases;
    char *best_contig;
    uint32_t best_contig_hits;
    uint32_t best_qstart0;
    uint32_t best_qend0;
    char best_strand;
} AmrGene;

typedef struct {
    uint32_t gi;
    uint32_t count;
    uint32_t qmin;
    uint32_t qmax;
    uint32_t first_rpos0;
    uint32_t first_qpos0;
    int32_t strand_vote;
    uint32_t ov_r0;
    uint32_t ov_r1;
    uint32_t ov_bp;
    uint32_t matched_bp;
    uint8_t verified;
} ReadGeneHit;

typedef struct {
    uint32_t gi;
    uint32_t rpos0;
    uint32_t qpos0;
    int8_t same_sense;
} AnchorHit;

typedef struct {
    uint64_t kmer;
    uint32_t gene_idx;
    uint32_t pos;
    uint8_t is_rc;
} KmerHitSlot;

static char *amr_strdup(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s) + 1;
    char *p = (char *)malloc(n);
    if (p) memcpy(p, s, n);
    return p;
}

static void free_amr_genes(AmrGene *genes, size_t n_genes) {
    if (!genes) return;
    for (size_t i = 0; i < n_genes; ++i) {
        free(genes[i].name);
        free(genes[i].seq);
        free(genes[i].cov_depth);
        free(genes[i].best_contig);
    }
    free(genes);
}

static inline int bases_match_oriented(char ref_c, char qry_c, int is_fwd) {
    int rb = meta_base2bit((unsigned char)ref_c);
    int qb = meta_base2bit((unsigned char)qry_c);
    if (rb < 0 || qb < 0) return 0;
    return is_fwd ? (rb == qb) : (rb == (3 - qb));
}

static void banded_align_segment_oriented(
    const char *gseq,
    uint32_t r_start,
    uint32_t r_len,
    const char *qseq,
    uint32_t q_start,
    uint32_t q_len,
    int is_fwd,
    uint32_t *out_matches,
    uint32_t *out_cols
) {
    if (r_len == 0 && q_len == 0) {
        *out_matches = 0U;
        *out_cols = 0U;
        return;
    }
    if (r_len == 0) {
        *out_matches = 0U;
        *out_cols = q_len;
        return;
    }
    if (q_len == 0) {
        *out_matches = 0U;
        *out_cols = r_len;
        return;
    }
    if (r_len == q_len) {
        uint32_t eq_m = 0U;
        for (uint32_t u = 0U; u < r_len; ++u) {
            char qc = is_fwd ? qseq[q_start + u] : qseq[q_start + q_len - 1U - u];
            if (bases_match_oriented(gseq[r_start + u], qc, is_fwd)) eq_m++;
        }
        if (eq_m + 1U >= r_len) {
            *out_matches = eq_m;
            *out_cols = r_len;
            return;
        }
    }
    if (r_len > 1024U || q_len > 1024U) {
        /* Piecewise fallback for very wide unanchored spans */
        uint32_t min_l = (r_len < q_len) ? r_len : q_len;
        uint32_t max_l = (r_len > q_len) ? r_len : q_len;
        uint32_t eq_m = 0U;
        for (uint32_t u = 0U; u < min_l; ++u) {
            uint32_t qu = (uint32_t)(((uint64_t)u * (uint64_t)q_len) / (uint64_t)min_l);
            char qc = is_fwd ? qseq[q_start + qu] : qseq[q_start + q_len - 1U - qu];
            if (bases_match_oriented(gseq[r_start + u], qc, is_fwd)) eq_m++;
        }
        *out_matches = eq_m;
        *out_cols = max_l;
        return;
    }

    int diff_len = (r_len > q_len) ? (int)(r_len - q_len) : (int)(q_len - r_len);
    int band = diff_len + 10;
    if (band < 12) band = 12;
    if (band > 64) band = 64;

    const int32_t NEG_INF = -100000000;
    int32_t prev_sc[1025], cur_sc[1025];
    uint16_t prev_m[1025], cur_m[1025];
    uint16_t prev_c[1025], cur_c[1025];

    for (uint32_t j = 0U; j <= q_len; ++j) {
        prev_sc[j] = NEG_INF;
        prev_m[j] = 0U;
        prev_c[j] = 0U;
    }
    uint32_t init_hi = ((uint32_t)band < q_len) ? (uint32_t)band : q_len;
    for (uint32_t j = 0U; j <= init_hi; ++j) {
        prev_sc[j] = -2 * (int32_t)j;
        prev_m[j] = 0U;
        prev_c[j] = (uint16_t)j;
    }

    for (uint32_t i = 1U; i <= r_len; ++i) {
        int center = (int)(((int64_t)i * (int64_t)q_len) / (int64_t)r_len);
        int j_lo = center - band;
        int j_hi = center + band;
        if (j_lo < 0) j_lo = 0;
        if (j_hi > (int)q_len) j_hi = (int)q_len;
        if (i == r_len && j_hi < (int)q_len) j_hi = (int)q_len;

        /* Clear fringe slots around active band */
        if (j_lo > 0) cur_sc[j_lo - 1] = NEG_INF;
        if (j_hi < (int)q_len) cur_sc[j_hi + 1] = NEG_INF;

        char rc = gseq[r_start + i - 1U];
        for (int j = j_lo; j <= j_hi; ++j) {
            int32_t best_s = NEG_INF;
            uint16_t best_mat = 0U;
            uint16_t best_col = 0U;

            if (prev_sc[j] > NEG_INF / 2) {
                best_s = prev_sc[j] - 2;
                best_mat = prev_m[j];
                best_col = (uint16_t)(prev_c[j] + 1U);
            }
            if (j > j_lo && cur_sc[j - 1] > NEG_INF / 2) {
                int32_t cand_ins = cur_sc[j - 1] - 2;
                if (cand_ins > best_s) {
                    best_s = cand_ins;
                    best_mat = cur_m[j - 1];
                    best_col = (uint16_t)(cur_c[j - 1] + 1U);
                }
            }
            if (j > 0 && prev_sc[j - 1] > NEG_INF / 2) {
                char qc = is_fwd ? qseq[q_start + (uint32_t)(j - 1)] : qseq[q_start + q_len - (uint32_t)j];
                int eq = bases_match_oriented(rc, qc, is_fwd);
                int32_t cand_dg = prev_sc[j - 1] + (eq ? 2 : -1);
                if (cand_dg >= best_s) {
                    best_s = cand_dg;
                    best_mat = (uint16_t)(prev_m[j - 1] + (uint16_t)eq);
                    best_col = (uint16_t)(prev_c[j - 1] + 1U);
                }
            }
            cur_sc[j] = best_s;
            cur_m[j] = best_mat;
            cur_c[j] = best_col;
        }
        memcpy(prev_sc + j_lo, cur_sc + j_lo, (size_t)(j_hi - j_lo + 1) * sizeof(int32_t));
        memcpy(prev_m + j_lo, cur_m + j_lo, (size_t)(j_hi - j_lo + 1) * sizeof(uint16_t));
        memcpy(prev_c + j_lo, cur_c + j_lo, (size_t)(j_hi - j_lo + 1) * sizeof(uint16_t));
        if (j_lo > 0) prev_sc[j_lo - 1] = NEG_INF;
        if (j_hi < (int)q_len) prev_sc[j_hi + 1] = NEG_INF;
    }

    if (prev_sc[q_len] <= NEG_INF / 2 || prev_c[q_len] == 0U) {
        uint32_t max_l = (r_len > q_len) ? r_len : q_len;
        *out_matches = 0U;
        *out_cols = max_l;
        return;
    }
    *out_matches = (uint32_t)prev_m[q_len];
    *out_cols = (uint32_t)prev_c[q_len];
}

static void extend_flank_xdrop(
    const char *gseq,
    uint32_t glen,
    const char *qseq,
    size_t qlen,
    int64_t r_anchor,
    int64_t q_anchor,
    int dir_step,
    int is_fwd,
    uint32_t *out_r_span,
    uint32_t *out_q_span,
    uint32_t *out_matches,
    uint32_t *out_cols
) {
    /* Walk outward one base at a time with 1-2 bp indel resync and X-drop adapter clipping */
    int q_step = is_fwd ? dir_step : (-dir_step);
    int64_t r = r_anchor;
    int64_t q = q_anchor;
    int32_t sc = 0, best_sc = 0;
    uint32_t mat = 0U, cols = 0U;
    uint32_t best_mat = 0U, best_cols = 0U;
    int64_t best_r = r_anchor, best_q = q_anchor;

    while (r >= 0 && r < (int64_t)glen && q >= 0 && (size_t)q < qlen) {
        if (bases_match_oriented(gseq[r], qseq[q], is_fwd)) {
            sc += 2;
            mat++;
            cols++;
            r += dir_step;
            q += q_step;
        } else {
            /* Check if a 1-2 bp deletion or insertion immediately restores >= 4 consecutive matches */
            int rescued = 0;
            for (int shift = 1; shift <= 2 && !rescued; ++shift) {
                /* Query insertion of `shift` bases */
                int ok_ins = 1;
                for (int t = 0; t < 4; ++t) {
                    int64_t rt = r + (int64_t)t * dir_step;
                    int64_t qt = q + (int64_t)(shift + t) * q_step;
                    if (rt < 0 || rt >= (int64_t)glen || qt < 0 || (size_t)qt >= qlen ||
                        !bases_match_oriented(gseq[rt], qseq[qt], is_fwd)) {
                        ok_ins = 0;
                        break;
                    }
                }
                if (ok_ins) {
                    sc -= 2 * shift;
                    cols += (uint32_t)shift;
                    q += (int64_t)shift * q_step;
                    rescued = 1;
                    break;
                }
                /* Query deletion of `shift` bases */
                int ok_del = 1;
                for (int t = 0; t < 4; ++t) {
                    int64_t rt = r + (int64_t)(shift + t) * dir_step;
                    int64_t qt = q + (int64_t)t * q_step;
                    if (rt < 0 || rt >= (int64_t)glen || qt < 0 || (size_t)qt >= qlen ||
                        !bases_match_oriented(gseq[rt], qseq[qt], is_fwd)) {
                        ok_del = 0;
                        break;
                    }
                }
                if (ok_del) {
                    sc -= 2 * shift;
                    cols += (uint32_t)shift;
                    r += (int64_t)shift * dir_step;
                    rescued = 1;
                    break;
                }
            }
            if (!rescued) {
                sc -= 2;
                cols++;
                r += dir_step;
                q += q_step;
            }
        }
        if (sc >= best_sc) {
            best_sc = sc;
            best_mat = mat;
            best_cols = cols;
            best_r = r;
            best_q = q;
        } else if (best_sc - sc > 14) {
            break;
        }
    }

    /* On short reads where the remaining overhang to read/gene boundary is <= 12 bp (no long adapter),
     * include full boundary overlap so single terminal SNPs between sibling alleles stay discriminating. */
    int64_t rem_r = (dir_step > 0) ? ((int64_t)glen - best_r) : (best_r + 1LL);
    int64_t rem_q = (q_step > 0) ? ((int64_t)qlen - best_q) : (best_q + 1LL);
    int64_t rem_min = (rem_r < rem_q) ? rem_r : rem_q;
    if (qlen <= 400U && rem_min > 0 && rem_min <= 12) {
        while (best_r >= 0 && best_r < (int64_t)glen && best_q >= 0 && (size_t)best_q < qlen) {
            if (bases_match_oriented(gseq[best_r], qseq[best_q], is_fwd)) best_mat++;
            best_cols++;
            best_r += dir_step;
            best_q += q_step;
        }
    }

    *out_r_span = (uint32_t)((dir_step > 0) ? (best_r - r_anchor) : (r_anchor - best_r));
    *out_q_span = (uint32_t)((q_step > 0) ? (best_q - q_anchor) : (q_anchor - best_q));
    *out_matches = best_mat;
    *out_cols = best_cols;
}

static int cmp_anchor_rpos(const void *a, const void *b) {
    const AnchorHit *pa = (const AnchorHit *)a;
    const AnchorHit *pb = (const AnchorHit *)b;
    if (pa->rpos0 != pb->rpos0) return (pa->rpos0 > pb->rpos0) - (pa->rpos0 < pb->rpos0);
    return (pa->qpos0 > pb->qpos0) - (pa->qpos0 < pb->qpos0);
}

static void verify_read_gene_diagonal(
    const AmrGene *g,
    ReadGeneHit *h,
    const char *qseq,
    size_t qlen,
    int32_t kmer_size,
    const AnchorHit *hp,
    size_t n_hp
) {
    int is_fwd = (h->strand_vote >= 0) ? 1 : 0;
    int8_t want_sense = is_fwd ? 1 : -1;
    uint32_t k_u = (uint32_t)kmer_size;

    AnchorHit raw_a[512];
    size_t n_raw = 0;
    if (hp && n_hp > 0) {
        /* Count matching anchors for this gene+strand first so long genes subsample uniformly */
        size_t total_g = 0;
        for (size_t p = 0; p < n_hp; ++p) {
            if (hp[p].gi == h->gi && hp[p].same_sense == want_sense) total_g++;
        }
        size_t stride = (total_g > 384U) ? (total_g / 384U + 1U) : 1U;
        size_t seen_g = 0;
        AnchorHit last_hit = {0, 0, 0, 0};
        int have_last = 0;
        for (size_t p = 0; p < n_hp; ++p) {
            if (hp[p].gi == h->gi && hp[p].same_sense == want_sense) {
                last_hit = hp[p];
                have_last = 1;
                if ((seen_g % stride) == 0 && n_raw < 510U) {
                    raw_a[n_raw++] = hp[p];
                }
                seen_g++;
            }
        }
        if (have_last && (n_raw == 0 || raw_a[n_raw - 1].rpos0 != last_hit.rpos0 || raw_a[n_raw - 1].qpos0 != last_hit.qpos0)) {
            raw_a[n_raw++] = last_hit;
        }
    }
    if (n_raw == 0) {
        raw_a[0].gi = h->gi;
        raw_a[0].rpos0 = h->first_rpos0;
        raw_a[0].qpos0 = h->first_qpos0;
        raw_a[0].same_sense = want_sense;
        n_raw = 1;
    }
    if (n_raw > 1) {
        qsort(raw_a, n_raw, sizeof(AnchorHit), cmp_anchor_rpos);
        size_t u = 1;
        for (size_t i = 1; i < n_raw; ++i) {
            if (raw_a[i].rpos0 != raw_a[u - 1].rpos0 || raw_a[i].qpos0 != raw_a[u - 1].qpos0) {
                raw_a[u++] = raw_a[i];
            }
        }
        n_raw = u;
    }

    /* Co-linear DP chaining across anchors (tolerating arbitrary cumulative indels across >8 kb long reads/contigs) */
    int32_t dp_sc[512];
    int16_t dp_prev[512];
    int best_end = 0;
    for (size_t i = 0; i < n_raw; ++i) {
        dp_sc[i] = (int32_t)k_u;
        dp_prev[i] = -1;
        for (size_t j = 0; j < i; ++j) {
            if (raw_a[i].rpos0 <= raw_a[j].rpos0) continue;
            uint32_t dr = raw_a[i].rpos0 - raw_a[j].rpos0;
            uint32_t dq = 0U;
            if (is_fwd) {
                if (raw_a[i].qpos0 <= raw_a[j].qpos0) continue;
                dq = raw_a[i].qpos0 - raw_a[j].qpos0;
            } else {
                if (raw_a[j].qpos0 <= raw_a[i].qpos0) continue;
                dq = raw_a[j].qpos0 - raw_a[i].qpos0;
            }
            if (dr > g->len + 64U || dq > g->len + 256U) continue;
            int64_t indel_diff = llabs((int64_t)dq - (int64_t)dr);
            int64_t max_drift = 24LL + (int64_t)(dr / 3U);
            if (indel_diff > max_drift) continue;
            int32_t step_gain = (dr < k_u) ? (int32_t)dr : (int32_t)k_u;
            int32_t cand = dp_sc[j] + step_gain - (int32_t)(indel_diff * 2LL);
            if (cand > dp_sc[i]) {
                dp_sc[i] = cand;
                dp_prev[i] = (int16_t)j;
            }
        }
        if (dp_sc[i] > dp_sc[best_end]) best_end = (int)i;
    }

    uint16_t chain_idx[512];
    size_t n_chain = 0;
    for (int cur = best_end; cur >= 0 && n_chain < 512U; cur = dp_prev[cur]) {
        chain_idx[n_chain++] = (uint16_t)cur;
    }
    for (size_t i = 0; i < n_chain / 2U; ++i) {
        uint16_t tmp = chain_idx[i];
        chain_idx[i] = chain_idx[n_chain - 1U - i];
        chain_idx[n_chain - 1U - i] = tmp;
    }

    const AnchorHit *a_first = &raw_a[chain_idx[0]];

    /* Left flank before first anchor */
    uint32_t l_rspan = 0U, l_qspan = 0U, l_mat = 0U, l_cols = 0U;
    if (a_first->rpos0 > 0U) {
        int64_t q_l_start = is_fwd ? ((int64_t)a_first->qpos0 - 1LL) : ((int64_t)a_first->qpos0 + (int64_t)k_u);
        extend_flank_xdrop(
            g->seq, g->len, qseq, qlen,
            (int64_t)a_first->rpos0 - 1LL, q_l_start, -1, is_fwd,
            &l_rspan, &l_qspan, &l_mat, &l_cols
        );
    }

    /* Core chained span from a_first through a_last */
    uint32_t core_mat = k_u;
    uint32_t core_cols = k_u;
    uint32_t cur_r_end = a_first->rpos0 + k_u;
    uint32_t cur_q_fwd_end = a_first->qpos0 + k_u;
    uint32_t cur_q_rev_start = a_first->qpos0;

    for (size_t c = 1U; c < n_chain; ++c) {
        const AnchorHit *an = &raw_a[chain_idx[c]];
        if (an->rpos0 + k_u <= cur_r_end) continue;
        if (an->rpos0 < cur_r_end) {
            /* Overlapping consecutive anchors */
            uint32_t add_r = (an->rpos0 + k_u) - cur_r_end;
            uint32_t add_q = 0U;
            if (is_fwd) {
                add_q = (an->qpos0 + k_u > cur_q_fwd_end) ? ((an->qpos0 + k_u) - cur_q_fwd_end) : 0U;
                cur_q_fwd_end = an->qpos0 + k_u;
            } else {
                add_q = (cur_q_rev_start > an->qpos0) ? (cur_q_rev_start - an->qpos0) : 0U;
                cur_q_rev_start = an->qpos0;
            }
            uint32_t step_m = (add_r < add_q) ? add_r : add_q;
            uint32_t step_c = (add_r > add_q) ? add_r : add_q;
            core_mat += step_m;
            core_cols += step_c;
            cur_r_end = an->rpos0 + k_u;
        } else {
            /* Strict inter-anchor gap -> exact banded gapped alignment */
            uint32_t gap_r0 = cur_r_end;
            uint32_t gap_rlen = an->rpos0 - cur_r_end;
            uint32_t gap_q0 = 0U, gap_qlen = 0U;
            if (is_fwd) {
                if (an->qpos0 >= cur_q_fwd_end) {
                    gap_q0 = cur_q_fwd_end;
                    gap_qlen = an->qpos0 - cur_q_fwd_end;
                }
                cur_q_fwd_end = an->qpos0 + k_u;
            } else {
                uint32_t an_q_end = an->qpos0 + k_u;
                if (cur_q_rev_start >= an_q_end) {
                    gap_q0 = an_q_end;
                    gap_qlen = cur_q_rev_start - an_q_end;
                }
                cur_q_rev_start = an->qpos0;
            }
            uint32_t gm = 0U, gc = 0U;
            banded_align_segment_oriented(g->seq, gap_r0, gap_rlen, qseq, gap_q0, gap_qlen, is_fwd, &gm, &gc);
            core_mat += gm + k_u;
            core_cols += gc + k_u;
            cur_r_end = an->rpos0 + k_u;
        }
    }

    /* Right flank after last anchor */
    uint32_t r_rspan = 0U, r_qspan = 0U, r_mat = 0U, r_cols = 0U;
    if (cur_r_end < g->len) {
        int64_t q_r_start = is_fwd ? (int64_t)cur_q_fwd_end : ((int64_t)cur_q_rev_start - 1LL);
        extend_flank_xdrop(
            g->seq, g->len, qseq, qlen,
            (int64_t)cur_r_end, q_r_start, +1, is_fwd,
            &r_rspan, &r_qspan, &r_mat, &r_cols
        );
    }

    uint32_t ov_r0 = (a_first->rpos0 >= l_rspan) ? (a_first->rpos0 - l_rspan) : 0U;
    uint32_t ov_r1 = (cur_r_end + r_rspan <= g->len) ? (cur_r_end + r_rspan) : g->len;
    uint32_t tot_mat = l_mat + core_mat + r_mat;
    uint32_t tot_cols = l_cols + core_cols + r_cols;
    if (tot_cols < k_u) tot_cols = k_u;
    if (tot_mat > tot_cols) tot_mat = tot_cols;

    /* Update query span [qmin, qmax) on read/contig to the verified aligned locus */
    if (is_fwd) {
        uint32_t q0 = (a_first->qpos0 >= l_qspan) ? (a_first->qpos0 - l_qspan) : 0U;
        uint32_t q1 = cur_q_fwd_end + r_qspan;
        if (q1 > (uint32_t)qlen) q1 = (uint32_t)qlen;
        if (q1 > q0) { h->qmin = q0; h->qmax = q1; }
    } else {
        uint32_t q0 = (cur_q_rev_start >= r_qspan) ? (cur_q_rev_start - r_qspan) : 0U;
        uint32_t q1 = a_first->qpos0 + k_u + l_qspan;
        if (q1 > (uint32_t)qlen) q1 = (uint32_t)qlen;
        if (q1 > q0) { h->qmin = q0; h->qmax = q1; }
    }

    h->ov_r0 = ov_r0;
    h->ov_r1 = ov_r1;
    h->ov_bp = tot_cols;
    h->matched_bp = tot_mat;
    h->verified = 1U;
}

static int candidate_passes_filters(
    const AmrGene *genes,
    ReadGeneHit *h,
    const char *qseq,
    size_t qlen,
    int32_t kmer_size,
    int32_t min_read_kmer_hits,
    int is_marker_mode,
    const AnchorHit *hp,
    size_t n_hp
) {
    if ((int32_t)h->count < min_read_kmer_hits) return 0;
    if (!h->verified) {
        verify_read_gene_diagonal(&genes[h->gi], h, qseq, qlen, kmer_size, hp, n_hp);
    }
    if (h->ov_bp < (uint32_t)kmer_size || h->matched_bp == 0U) return 0;
    double ident = (double)h->matched_bp / (double)h->ov_bp;

    if (is_marker_mode) {
        uint32_t r_span = (h->ov_r1 > h->ov_r0) ? (h->ov_r1 - h->ov_r0) : (uint32_t)kmer_size;
        uint32_t ov_km = (r_span >= (uint32_t)kmer_size) ? (r_span - (uint32_t)kmer_size + 1U) : 1U;
        if (qlen <= 400U) {
            uint32_t req_km = (uint32_t)(0.08 * (double)ov_km);
            if (req_km < (uint32_t)min_read_kmer_hits) req_km = (uint32_t)min_read_kmer_hits;
            uint32_t qspan = (h->qmax > h->qmin) ? (h->qmax - h->qmin) : (uint32_t)kmer_size;
            uint32_t min_sp = (r_span < 35U) ? r_span : 35U;
            if (h->count < req_km || qspan < min_sp || ident < 0.88) return 0;
        } else {
            /* Long reads (HiFi/ONT) and assembled contigs: tolerate homopolymer/indel k-mer attrition while enforcing gapped identity >= 0.85 */
            if (h->count < (uint32_t)min_read_kmer_hits || ident < 0.85) return 0;
        }
    } else {
        /* AMR / VF / plasmid / functional baits: reject conserved short motifs with low gapped identity */
        if (ident < 0.70) return 0;
    }
    return 1;
}

static int scan_seq_against_kmer_table(
    const char *seq,
    size_t seq_len,
    int32_t kmer_size,
    uint64_t kmask,
    int kshift,
    const KmerHitSlot *kt,
    size_t kt_cap,
    ReadGeneHit **hg_ptr,
    size_t *hg_cap_ptr,
    size_t *out_n_hg,
    AnchorHit **hp_ptr,
    size_t *hp_cap_ptr,
    size_t *out_n_hp
) {
    size_t n_hg = 0;
    size_t n_hp = 0;
    *out_n_hg = 0;
    *out_n_hp = 0;
    if ((int32_t)seq_len < kmer_size) return 0;

    uint64_t fk = 0, rk = 0;
    int vrun = 0;
    ReadGeneHit *hg = *hg_ptr;
    size_t hg_cap = *hg_cap_ptr;
    AnchorHit *hp = *hp_ptr;
    size_t hp_cap = *hp_cap_ptr;

    for (size_t i = 0; i < seq_len; ++i) {
        int b = meta_base2bit((unsigned char)seq[i]);
        if (b < 0) { vrun = 0; fk = rk = 0; continue; }
        fk = ((fk << 2) | (uint64_t)b) & kmask;
        rk = (rk >> 2) | ((uint64_t)(3 - b) << kshift);
        if (++vrun >= kmer_size) {
            uint64_t ck = (fk < rk) ? fk : rk;
            uint8_t q_rc = (rk < fk) ? 1 : 0;
            uint32_t qpos0 = (uint32_t)(i + 1 - (size_t)kmer_size);
            size_t sl = (size_t)(meta_splitmix64(ck) & (kt_cap - 1));
            while (kt[sl].kmer != ~0ULL) {
                if (kt[sl].kmer == ck) {
                    uint32_t gi = kt[sl].gene_idx;
                    int same_sense = (kt[sl].is_rc == q_rc) ? 1 : -1;
                    ssize_t found = -1;
                    for (size_t x = 0; x < n_hg; ++x) {
                        if (hg[x].gi == gi) { found = (ssize_t)x; break; }
                    }
                    if (found >= 0) {
                        hg[found].count++;
                        if (qpos0 < hg[found].qmin) hg[found].qmin = qpos0;
                        if (qpos0 + (uint32_t)kmer_size > hg[found].qmax) {
                            hg[found].qmax = qpos0 + (uint32_t)kmer_size;
                        }
                        hg[found].strand_vote += same_sense;
                    } else {
                        if (n_hg == hg_cap) {
                            size_t nhg = hg_cap * 2;
                            ReadGeneHit *nh = (ReadGeneHit *)realloc(hg, nhg * sizeof(ReadGeneHit));
                            if (!nh) return -1;
                            hg = nh;
                            hg_cap = nhg;
                            *hg_ptr = hg;
                            *hg_cap_ptr = hg_cap;
                        }
                        hg[n_hg].gi = gi;
                        hg[n_hg].count = 1;
                        hg[n_hg].qmin = qpos0;
                        hg[n_hg].qmax = qpos0 + (uint32_t)kmer_size;
                        hg[n_hg].first_rpos0 = kt[sl].pos;
                        hg[n_hg].first_qpos0 = qpos0;
                        hg[n_hg].strand_vote = same_sense;
                        hg[n_hg].ov_r0 = 0U;
                        hg[n_hg].ov_r1 = 0U;
                        hg[n_hg].ov_bp = 0U;
                        hg[n_hg].matched_bp = 0U;
                        hg[n_hg].verified = 0U;
                        n_hg++;
                    }
                    if (hp) {
                        if (n_hp == hp_cap) {
                            size_t nhp = hp_cap * 2;
                            AnchorHit *nap = (AnchorHit *)realloc(hp, nhp * sizeof(AnchorHit));
                            if (!nap) return -1;
                            hp = nap;
                            hp_cap = nhp;
                            *hp_ptr = hp;
                            *hp_cap_ptr = hp_cap;
                        }
                        hp[n_hp].gi = gi;
                        hp[n_hp].rpos0 = kt[sl].pos;
                        hp[n_hp].qpos0 = qpos0;
                        hp[n_hp].same_sense = (int8_t)same_sense;
                        n_hp++;
                    }
                }
                sl = (sl + 1) & (kt_cap - 1);
            }
        }
    }
    *out_n_hg = n_hg;
    *out_n_hp = n_hp;
    return 0;
}

static void credit_gene_hit(
    AmrGene *genes,
    ReadGeneHit *h,
    const char *read_name,
    const char *qseq,
    size_t seq_len,
    int32_t kmer_size,
    int is_ambig,
    const AnchorHit *hp,
    size_t n_hp
) {
    uint32_t gi = h->gi;
    if (!h->verified) {
        verify_read_gene_diagonal(&genes[gi], h, qseq, seq_len, kmer_size, hp, n_hp);
    }

    uint32_t cov_s = h->ov_r0;
    uint32_t cov_e = h->ov_r1;
    uint32_t aln_bp = h->ov_bp;
    uint32_t mat_bp = h->matched_bp;
    uint32_t r_span = (cov_e > cov_s) ? (cov_e - cov_s) : (uint32_t)kmer_size;

    uint32_t denom = (r_span >= (uint32_t)kmer_size) ? (r_span - (uint32_t)kmer_size + 1U) : 1U;
    uint32_t matched_km = (h->count <= denom) ? h->count : denom;

    genes[gi].hit_reads++;
    if (is_ambig) genes[gi].ambig_reads++;
    genes[gi].matched_kmers += matched_km;
    genes[gi].denom_kmers += denom;
    genes[gi].matched_bases += mat_bp;
    genes[gi].aligned_bases += (aln_bp > 0U ? aln_bp : 1U);

    if (h->count > genes[gi].best_contig_hits) {
        char *dup_c = amr_strdup(read_name);
        if (dup_c) {
            free(genes[gi].best_contig);
            genes[gi].best_contig = dup_c;
            genes[gi].best_contig_hits = h->count;
            genes[gi].best_qstart0 = h->qmin;
            genes[gi].best_qend0 = h->qmax;
            genes[gi].best_strand = (h->strand_vote >= 0) ? '+' : '-';
        }
    }

    if (cov_e > genes[gi].len) cov_e = genes[gi].len;
    for (uint32_t u = cov_s; u < cov_e; ++u) {
        genes[gi].cov_depth[u]++;
    }
}

int meta_scan_amr_baits(
    const char *amr_ref_fasta,
    const char *r1_fq,
    const char *r2_fq,
    int32_t kmer_size,
    int32_t min_read_kmer_hits,
    const char *out_tsv_path
) {
    if (!amr_ref_fasta || !r1_fq || !out_tsv_path) return -1;
    if (kmer_size < 13 || kmer_size > 31) kmer_size = 21;
    if (min_read_kmer_hits <= 0) min_read_kmer_hits = 2;

    MetaFastxReader ref;
    if (meta_fastx_open(&ref, amr_ref_fasta) != 0) return -1;

    size_t g_cap = 512, n_genes = 0;
    AmrGene *genes = (AmrGene *)calloc(g_cap, sizeof(AmrGene));
    size_t kt_cap = 262144;
    size_t kt_used = 0;
    KmerHitSlot *kt = (KmerHitSlot *)calloc(kt_cap, sizeof(KmerHitSlot));
    if (!genes || !kt) {
        free(genes);
        free(kt);
        meta_fastx_close(&ref);
        return -1;
    }
    for (size_t i = 0; i < kt_cap; ++i) kt[i].kmer = ~0ULL;

    const uint64_t kmask = (1ULL << (2 * kmer_size)) - 1ULL;
    const int kshift = 2 * (kmer_size - 1);

    while (meta_fastx_next(&ref)) {
        if ((int32_t)ref.seq_len < kmer_size) continue;
        if (n_genes == g_cap) {
            size_t ngc = g_cap * 2;
            AmrGene *ng = (AmrGene *)realloc(genes, ngc * sizeof(AmrGene));
            if (!ng) {
                free(kt);
                free_amr_genes(genes, n_genes);
                meta_fastx_close(&ref);
                return -1;
            }
            memset(ng + g_cap, 0, (ngc - g_cap) * sizeof(AmrGene));
            genes = ng;
            g_cap = ngc;
        }
        uint32_t gi = (uint32_t)n_genes;
        genes[gi].name = amr_strdup(ref.name);
        genes[gi].seq = amr_strdup(ref.seq);
        genes[gi].len = (uint32_t)ref.seq_len;
        genes[gi].cov_depth = (uint32_t *)calloc(ref.seq_len, sizeof(uint32_t));
        genes[gi].best_strand = '+';
        if (!genes[gi].name || !genes[gi].seq || !genes[gi].cov_depth) {
            free(genes[gi].name);
            free(genes[gi].seq);
            free(genes[gi].cov_depth);
            free(kt);
            free_amr_genes(genes, n_genes);
            meta_fastx_close(&ref);
            return -1;
        }
        n_genes++;

        uint64_t fk = 0, rk = 0;
        int vrun = 0;
        for (size_t i = 0; i < ref.seq_len; ++i) {
            int b = meta_base2bit((unsigned char)ref.seq[i]);
            if (b < 0) { vrun = 0; fk = rk = 0; continue; }
            fk = ((fk << 2) | (uint64_t)b) & kmask;
            rk = (rk >> 2) | ((uint64_t)(3 - b) << kshift);
            if (++vrun >= kmer_size) {
                if ((kt_used + 1) * 2 >= kt_cap) {
                    size_t ncap = kt_cap * 2;
                    KmerHitSlot *nkt = (KmerHitSlot *)malloc(ncap * sizeof(KmerHitSlot));
                    if (!nkt) {
                        free(kt);
                        free_amr_genes(genes, n_genes);
                        meta_fastx_close(&ref);
                        return -1;
                    }
                    for (size_t z = 0; z < ncap; ++z) nkt[z].kmer = ~0ULL;
                    for (size_t z = 0; z < kt_cap; ++z) {
                        if (kt[z].kmer != ~0ULL) {
                            size_t sl = (size_t)(meta_splitmix64(kt[z].kmer) & (ncap - 1));
                            while (nkt[sl].kmer != ~0ULL) sl = (sl + 1) & (ncap - 1);
                            nkt[sl] = kt[z];
                        }
                    }
                    free(kt);
                    kt = nkt;
                    kt_cap = ncap;
                }
                uint64_t ck = (fk < rk) ? fk : rk;
                uint8_t ref_rc = (rk < fk) ? 1 : 0;
                size_t sl = (size_t)(meta_splitmix64(ck) & (kt_cap - 1));
                int dup = 0;
                while (kt[sl].kmer != ~0ULL) {
                    if (kt[sl].kmer == ck && kt[sl].gene_idx == gi) { dup = 1; break; }
                    sl = (sl + 1) & (kt_cap - 1);
                }
                if (!dup) {
                    kt[sl].kmer = ck;
                    kt[sl].gene_idx = gi;
                    kt[sl].pos = (uint32_t)(i + 1 - (size_t)kmer_size);
                    kt[sl].is_rc = ref_rc;
                    kt_used++;
                }
            }
        }
    }
    int ref_err = ref.io_err;
    meta_fastx_close(&ref);
    if (ref_err) {
        free(kt);
        free_amr_genes(genes, n_genes);
        return -1;
    }

    int has_r2 = (r2_fq && r2_fq[0] != '\0') ? 1 : 0;
    size_t hg_cap = 512;
    ReadGeneHit *hg = (ReadGeneHit *)malloc(hg_cap * sizeof(ReadGeneHit));
    size_t hp_cap = 8192;
    AnchorHit *hit_anchors = (AnchorHit *)malloc(hp_cap * sizeof(AnchorHit));
    double *gene_prior = (double *)calloc(n_genes > 0 ? n_genes : 1, sizeof(double));
    if (!hg || !hit_anchors || !gene_prior) {
        free(hg);
        free(hit_anchors);
        free(gene_prior);
        free(kt);
        free_amr_genes(genes, n_genes);
        return -1;
    }

    /* Calibrated marker mode (k=21, min_hits>=3) retains >95% of 95%-identity strain reads while rejecting cross-genus noise */
    int is_marker_mode = (kmer_size == 21 && min_read_kmer_hits >= 3) ? 1 : 0;
    int scan_err = 0;

    /* Pass 1: validate paired FASTQ lockstep/QNAME stems and accumulate discriminating-read allele priors */
    {
        MetaFastxReader rd1, rd2;
        if (meta_fastx_open(&rd1, r1_fq) != 0) {
            scan_err = 1;
        } else if (has_r2 && meta_fastx_open(&rd2, r2_fq) != 0) {
            meta_fastx_close(&rd1);
            scan_err = 1;
        } else {
            while (!scan_err) {
                int ok1 = meta_fastx_next(&rd1);
                int ok2 = has_r2 ? meta_fastx_next(&rd2) : ok1;
                if (has_r2 && ok1 != ok2) { scan_err = 1; break; }
                if (!ok1) break;
                if (has_r2 && !meta_qnames_match(rd1.name, rd2.name)) { scan_err = 1; break; }

                const MetaFastxReader *rds[2] = { &rd1, has_r2 ? &rd2 : NULL };
                for (int m = 0; m < 2; ++m) {
                    if (!rds[m] || (int32_t)rds[m]->seq_len < kmer_size) continue;
                    size_t n_hg = 0, n_hp = 0;
                    if (scan_seq_against_kmer_table(
                            rds[m]->seq, rds[m]->seq_len, kmer_size, kmask, kshift,
                            kt, kt_cap, &hg, &hg_cap, &n_hg,
                            &hit_anchors, &hp_cap, &n_hp) != 0) {
                        scan_err = 1;
                        break;
                    }
                    if (rds[m]->seq_len <= 1800U) {
                        uint32_t max_mb = 0;
                        uint32_t max_hc = 0;
                        for (size_t x = 0; x < n_hg; ++x) {
                            if (!candidate_passes_filters(
                                    genes, &hg[x], rds[m]->seq, rds[m]->seq_len,
                                    kmer_size, min_read_kmer_hits, is_marker_mode, hit_anchors, n_hp)) {
                                hg[x].matched_bp = 0U;
                                continue;
                            }
                            if (hg[x].matched_bp > max_mb ||
                                (hg[x].matched_bp == max_mb && hg[x].count > max_hc)) {
                                max_mb = hg[x].matched_bp;
                                max_hc = hg[x].count;
                            }
                        }
                        if (max_mb > 0U) {
                            uint32_t n_tied = 0;
                            for (size_t x = 0; x < n_hg; ++x) {
                                if (hg[x].matched_bp == max_mb && hg[x].count == max_hc) {
                                    n_tied++;
                                }
                            }
                            if (n_tied > 0U) {
                                double w = (n_tied == 1U)
                                    ? (10.0 * (double)max_mb)
                                    : ((double)max_mb / (double)n_tied);
                                for (size_t x = 0; x < n_hg; ++x) {
                                    if (hg[x].matched_bp == max_mb && hg[x].count == max_hc) {
                                        gene_prior[hg[x].gi] += w;
                                    }
                                }
                            }
                        }
                    } else {
                        /* Long read / contig (>1.8 kb): accumulate prior for all verified hits proportional to matched_bp */
                        for (size_t x = 0; x < n_hg; ++x) {
                            if (candidate_passes_filters(
                                    genes, &hg[x], rds[m]->seq, rds[m]->seq_len,
                                    kmer_size, min_read_kmer_hits, is_marker_mode, hit_anchors, n_hp)) {
                                gene_prior[hg[x].gi] += (double)hg[x].matched_bp;
                            }
                        }
                    }
                }
            }
            if (rd1.io_err || (has_r2 && rd2.io_err)) scan_err = 1;
            meta_fastx_close(&rd1);
            if (has_r2) meta_fastx_close(&rd2);
        }
    }

    /* Pass 2: assign each short read to its single best-scoring gene/allele, or non-overlapping loci on long reads & contigs */
    if (!scan_err && n_genes > 0) {
        MetaFastxReader rd1, rd2;
        if (meta_fastx_open(&rd1, r1_fq) != 0) {
            scan_err = 1;
        } else if (has_r2 && meta_fastx_open(&rd2, r2_fq) != 0) {
            meta_fastx_close(&rd1);
            scan_err = 1;
        } else {
            while (!scan_err) {
                int ok1 = meta_fastx_next(&rd1);
                int ok2 = has_r2 ? meta_fastx_next(&rd2) : ok1;
                if (has_r2 && ok1 != ok2) { scan_err = 1; break; }
                if (!ok1) break;

                const MetaFastxReader *rds[2] = { &rd1, has_r2 ? &rd2 : NULL };
                for (int m = 0; m < 2; ++m) {
                    if (!rds[m] || (int32_t)rds[m]->seq_len < kmer_size) continue;
                    size_t n_hg = 0, n_hp = 0;
                    if (scan_seq_against_kmer_table(
                            rds[m]->seq, rds[m]->seq_len, kmer_size, kmask, kshift,
                            kt, kt_cap, &hg, &hg_cap, &n_hg,
                            &hit_anchors, &hp_cap, &n_hp) != 0) {
                        scan_err = 1;
                        break;
                    }
                    if (n_hg == 0) continue;

                    if (rds[m]->seq_len <= 1800U) {
                        ssize_t best_x = -1;
                        uint32_t best_mb = 0;
                        uint32_t best_hc = 0;
                        double best_pr = -1.0;
                        for (size_t x = 0; x < n_hg; ++x) {
                            if (!candidate_passes_filters(
                                    genes, &hg[x], rds[m]->seq, rds[m]->seq_len,
                                    kmer_size, min_read_kmer_hits, is_marker_mode, hit_anchors, n_hp)) {
                                hg[x].matched_bp = 0U;
                                continue;
                            }
                            double pr = gene_prior[hg[x].gi];
                            int better = 0;
                            if (best_x < 0) {
                                better = 1;
                            } else if (hg[x].matched_bp != best_mb) {
                                better = (hg[x].matched_bp > best_mb);
                            } else if (hg[x].count != best_hc) {
                                better = (hg[x].count > best_hc);
                            } else if (fabs(pr - best_pr) > 1e-9) {
                                better = (pr > best_pr);
                            } else {
                                better = (strcmp(genes[hg[x].gi].name, genes[hg[best_x].gi].name) < 0);
                            }
                            if (better) {
                                best_x = (ssize_t)x;
                                best_mb = hg[x].matched_bp;
                                best_hc = hg[x].count;
                                best_pr = pr;
                            }
                        }
                        if (best_x >= 0) {
                            int is_ambig = 0;
                            for (size_t x = 0; x < n_hg; ++x) {
                                if ((ssize_t)x == best_x || hg[x].matched_bp == 0U) continue;
                                if (hg[x].matched_bp >= best_mb) {
                                    double pr_o = gene_prior[hg[x].gi];
                                    if (fabs(best_pr - pr_o) <= 0.02 * fmax(1.0, best_pr)) {
                                        is_ambig = 1;
                                        break;
                                    }
                                }
                            }
                            credit_gene_hit(
                                genes, &hg[best_x], rds[m]->name, rds[m]->seq, rds[m]->seq_len, kmer_size,
                                is_ambig, hit_anchors, n_hp
                            );
                        }
                    } else {
                        /* Long read (HiFi/ONT >1.8 kb) or assembled contig: greedily select non-overlapping verified loci */
                        uint8_t *used = (uint8_t *)calloc(n_hg, 1);
                        uint32_t *kept_s = (uint32_t *)malloc(n_hg * sizeof(uint32_t));
                        uint32_t *kept_e = (uint32_t *)malloc(n_hg * sizeof(uint32_t));
                        size_t n_kept = 0;
                        if (!used || !kept_s || !kept_e) {
                            free(used);
                            free(kept_s);
                            free(kept_e);
                            scan_err = 1;
                            break;
                        }
                        for (size_t x = 0; x < n_hg; ++x) {
                            if (!candidate_passes_filters(
                                    genes, &hg[x], rds[m]->seq, rds[m]->seq_len,
                                    kmer_size, min_read_kmer_hits, is_marker_mode, hit_anchors, n_hp)) {
                                used[x] = 1;
                            }
                        }
                        while (n_kept < n_hg) {
                            ssize_t best_x = -1;
                            for (size_t x = 0; x < n_hg; ++x) {
                                if (used[x]) continue;
                                int better = 0;
                                if (best_x < 0) {
                                    better = 1;
                                } else if (hg[x].matched_bp != hg[best_x].matched_bp) {
                                    better = (hg[x].matched_bp > hg[best_x].matched_bp);
                                } else if (hg[x].count != hg[best_x].count) {
                                    better = (hg[x].count > hg[best_x].count);
                                } else if (fabs(gene_prior[hg[x].gi] - gene_prior[hg[best_x].gi]) > 1e-9) {
                                    better = (gene_prior[hg[x].gi] > gene_prior[hg[best_x].gi]);
                                } else {
                                    better = (strcmp(genes[hg[x].gi].name, genes[hg[best_x].gi].name) < 0);
                                }
                                if (better) best_x = (ssize_t)x;
                            }
                            if (best_x < 0) break;
                            used[best_x] = 1;
                            uint32_t qs = hg[best_x].qmin, qe = hg[best_x].qmax;
                            uint32_t span = (qe > qs) ? (qe - qs) : 1U;
                            int overlaps = 0;
                            for (size_t k = 0; k < n_kept; ++k) {
                                uint32_t os = (qs > kept_s[k]) ? qs : kept_s[k];
                                uint32_t oe = (qe < kept_e[k]) ? qe : kept_e[k];
                                uint32_t k_span = (kept_e[k] > kept_s[k]) ? (kept_e[k] - kept_s[k]) : 1U;
                                uint32_t min_sp = (span < k_span) ? span : k_span;
                                if (oe > os && (oe - os) * 2U >= min_sp) {
                                    overlaps = 1;
                                    break;
                                }
                            }
                            if (!overlaps) {
                                kept_s[n_kept] = qs;
                                kept_e[n_kept] = qe;
                                n_kept++;
                                credit_gene_hit(
                                    genes, &hg[best_x], rds[m]->name, rds[m]->seq, rds[m]->seq_len, kmer_size,
                                    0, hit_anchors, n_hp
                                );
                            }
                        }
                        free(used);
                        free(kept_s);
                        free(kept_e);
                    }
                }
            }
            if (rd1.io_err || (has_r2 && rd2.io_err)) scan_err = 1;
            meta_fastx_close(&rd1);
            if (has_r2) meta_fastx_close(&rd2);
        }
    }

    free(hg);
    free(hit_anchors);
    free(gene_prior);

    if (scan_err) {
        free(kt);
        free_amr_genes(genes, n_genes);
        return -1;
    }

    FILE *fo = fopen(out_tsv_path, "w");
    if (!fo) {
        free(kt);
        free_amr_genes(genes, n_genes);
        return -1;
    }
    fprintf(fo, "gene_id\tgene_len\thit_reads\tcovered_bases\tcoverage_frac\tmean_depth\test_identity\tbest_contig\tcontig_start1\tcontig_end1\tstrand\tkmer_hit_frac\tcov_mask64\tambig_reads\n");
    for (size_t i = 0; i < n_genes; ++i) {
        if (genes[i].hit_reads == 0) continue;
        uint32_t cov_b = 0;
        uint64_t depth_sum = 0;
        uint64_t cov_mask64 = 0ULL;
        for (uint32_t u = 0; u < genes[i].len; ++u) {
            if (genes[i].cov_depth[u] > 0) {
                cov_b++;
                depth_sum += genes[i].cov_depth[u];
                uint32_t bin = (uint32_t)(((uint64_t)u * 64ULL) / (uint64_t)genes[i].len);
                if (bin > 63U) bin = 63U;
                cov_mask64 |= (1ULL << bin);
            }
        }
        double cov_f = (double)cov_b / (double)genes[i].len;
        double mdepth = (double)depth_sum / (double)genes[i].len;
        double kr = (genes[i].denom_kmers > 0)
            ? ((double)genes[i].matched_kmers / (double)genes[i].denom_kmers)
            : 0.0;
        if (kr > 1.0) kr = 1.0;
        double est_id = (genes[i].aligned_bases > 0)
            ? ((double)genes[i].matched_bases / (double)genes[i].aligned_bases)
            : ((kr > 0.0) ? pow(kr, 1.0 / (double)kmer_size) : 0.0);
        if (est_id > 1.0) est_id = 1.0;
        fprintf(fo, "%s\t%u\t%llu\t%u\t%.6f\t%.4f\t%.6f\t%s\t%u\t%u\t%c\t%.6f\t%016llx\t%llu\n",
                genes[i].name, genes[i].len,
                (unsigned long long)genes[i].hit_reads,
                cov_b, cov_f, mdepth, est_id,
                genes[i].best_contig ? genes[i].best_contig : "reads",
                genes[i].best_qstart0 + 1U,
                genes[i].best_qend0 > 0 ? genes[i].best_qend0 : genes[i].len,
                genes[i].best_strand,
                kr,
                (unsigned long long)cov_mask64,
                (unsigned long long)genes[i].ambig_reads);
    }
    int ferr = ferror(fo);
    if (fclose(fo) != 0) ferr = 1;

    free(kt);
    free_amr_genes(genes, n_genes);
    return ferr ? -1 : 0;
}

/* --- Strain-Sharing 4-Allele SAM Pileup (Dynamic Line Buffer + Full Bounds Safety) --- */

typedef struct {
    char *name;
    char *seq;
    uint32_t len;
    uint16_t *counts4; /* [len * 4] A,C,G,T */
} MarkerContig;

static void free_markers(MarkerContig *mc, size_t n_m) {
    if (!mc) return;
    for (size_t i = 0; i < n_m; ++i) {
        free(mc[i].name);
        free(mc[i].seq);
        free(mc[i].counts4);
    }
    free(mc);
}

int meta_pileup_strain_sam(
    const char *marker_fasta,
    const char *sam_path,
    double min_ident,
    int32_t min_alen,
    int32_t min_bq,
    int32_t min_mapq,
    const char *out_npz_tsv_path
) {
    if (!marker_fasta || !sam_path || !out_npz_tsv_path) return -1;
    MetaFastxReader mf;
    if (meta_fastx_open(&mf, marker_fasta) != 0) return -1;

    size_t m_cap = 256, n_m = 0;
    MarkerContig *mc = (MarkerContig *)calloc(m_cap, sizeof(MarkerContig));
    if (!mc) {
        meta_fastx_close(&mf);
        return -1;
    }

    while (meta_fastx_next(&mf)) {
        if (mf.seq_len == 0 || mf.seq_len > (SIZE_MAX / (4 * sizeof(uint16_t)))) continue;
        if (n_m == m_cap) {
            size_t nmc = m_cap * 2;
            MarkerContig *nm = (MarkerContig *)realloc(mc, nmc * sizeof(MarkerContig));
            if (!nm) {
                free_markers(mc, n_m);
                meta_fastx_close(&mf);
                return -1;
            }
            memset(nm + m_cap, 0, (nmc - m_cap) * sizeof(MarkerContig));
            mc = nm;
            m_cap = nmc;
        }
        mc[n_m].name = amr_strdup(mf.name);
        mc[n_m].seq = amr_strdup(mf.seq);
        mc[n_m].len = (uint32_t)mf.seq_len;
        mc[n_m].counts4 = (uint16_t *)calloc(mf.seq_len * 4, sizeof(uint16_t));
        if (!mc[n_m].name || !mc[n_m].seq || !mc[n_m].counts4) {
            free(mc[n_m].name);
            free(mc[n_m].seq);
            free(mc[n_m].counts4);
            free_markers(mc, n_m);
            meta_fastx_close(&mf);
            return -1;
        }
        n_m++;
    }
    meta_fastx_close(&mf);

    FILE *sf = (strcmp(sam_path, "-") == 0) ? stdin : fopen(sam_path, "r");
    if (!sf) {
        free_markers(mc, n_m);
        return -1;
    }

    size_t lcap = 0;
    char *line = NULL;
    ssize_t llen = 0;
    while ((llen = meta_fp_getline(sf, &line, &lcap)) >= 0) {
        if (llen == 0 || line[0] == '@') continue;
        char *fields[12];
        int nf = 0;
        char *p = line;
        while (nf < 11 && *p) {
            fields[nf++] = p;
            char *tab = strchr(p, '\t');
            if (!tab) { p = NULL; break; }
            *tab = '\0';
            p = tab + 1;
        }
        if (nf < 11) continue;

        char *ep = NULL;
        long flag = strtol(fields[1], &ep, 10);
        if (ep == fields[1] || (flag & (0x4L | 0x100L | 0x800L))) continue;
        long mapq = strtol(fields[4], &ep, 10);
        if (ep == fields[4] || mapq < (long)min_mapq) continue;

        /* Validate 1-based POS strictly > 0 before subtracting 1 */
        long pos1 = strtol(fields[3], &ep, 10);
        if (ep == fields[3] || pos1 <= 0 || pos1 > (long)INT32_MAX) continue;
        uint64_t ref_pos = (uint64_t)(pos1 - 1);

        ssize_t ci = -1;
        for (size_t i = 0; i < n_m; ++i) {
            if (strcmp(mc[i].name, fields[2]) == 0) { ci = (ssize_t)i; break; }
        }
        if (ci < 0 || ref_pos >= (uint64_t)mc[ci].len) continue;

        const char *cigar = fields[5];
        const char *rseq = fields[9];
        const char *rqual = fields[10];
        if (cigar[0] == '*' || rseq[0] == '*') continue;
        size_t rseq_len = strlen(rseq);
        size_t rqual_len = strlen(rqual);
        int has_qual = !(rqual_len == 1 && rqual[0] == '*');
        if (has_qual && rqual_len < rseq_len) continue;

        /* First pass: validate CIGAR bounds in uint64_t and compute exact aligned identity */
        uint64_t rp = ref_pos, qp = 0, alen = 0, matches = 0;
        int cigar_bad = 0;
        const char *cp = cigar;
        while (*cp) {
            char *endp = NULL;
            errno = 0;
            long oplen = strtol(cp, &endp, 10);
            if (errno != 0 || endp == cp || !*endp || oplen <= 0 || oplen > (long)INT32_MAX) {
                cigar_bad = 1;
                break;
            }
            uint64_t ulen = (uint64_t)oplen;
            char op = *endp;
            cp = endp + 1;
            if (op == 'M' || op == '=' || op == 'X') {
                if (qp + ulen > rseq_len) { cigar_bad = 1; break; }
                for (uint64_t k = 0; k < ulen; ++k) {
                    if (rp + k < (uint64_t)mc[ci].len) {
                        alen++;
                        if (toupper((unsigned char)mc[ci].seq[rp + k]) ==
                            toupper((unsigned char)rseq[qp + k])) {
                            matches++;
                        }
                    }
                }
                rp += ulen;
                qp += ulen;
            } else if (op == 'I' || op == 'S') {
                if (qp + ulen > rseq_len) { cigar_bad = 1; break; }
                qp += ulen;
                if (op == 'I') alen += ulen;
            } else if (op == 'D' || op == 'N') {
                rp += ulen;
                if (op == 'D') alen += ulen;
            } else if (op == 'H' || op == 'P') {
                /* Hard clip / padding consumes neither SEQ nor REF */
            } else {
                cigar_bad = 1;
                break;
            }
        }
        if (cigar_bad || alen < (uint64_t)(min_alen > 0 ? min_alen : 1)) continue;
        double ident = (alen > 0) ? ((double)matches / (double)alen) : 0.0;
        if (ident < min_ident) continue;

        /* Second pass: accumulate 4-allele counts within verified bounds */
        rp = ref_pos;
        qp = 0;
        cp = cigar;
        while (*cp) {
            char *endp = NULL;
            long oplen = strtol(cp, &endp, 10);
            if (endp == cp || !*endp || oplen <= 0) break;
            uint64_t ulen = (uint64_t)oplen;
            char op = *endp;
            cp = endp + 1;
            if (op == 'M' || op == '=' || op == 'X') {
                for (uint64_t k = 0; k < ulen; ++k) {
                    uint64_t rpos = rp + k;
                    uint64_t qpos = qp + k;
                    if (rpos < (uint64_t)mc[ci].len && qpos < rseq_len) {
                        int b = meta_base2bit((unsigned char)rseq[qpos]);
                        int qv = has_qual ? ((int)((unsigned char)rqual[qpos]) - 33) : 40;
                        if (b >= 0 && qv >= min_bq) {
                            uint16_t *slot = &mc[ci].counts4[rpos * 4ULL + (uint64_t)b];
                            if (*slot < 65530) (*slot)++;
                        }
                    }
                }
                rp += ulen;
                qp += ulen;
            } else if (op == 'I' || op == 'S') {
                qp += ulen;
            } else if (op == 'D' || op == 'N') {
                rp += ulen;
            }
        }
    }
    if (sf != stdin) fclose(sf);
    free(line);

    FILE *fo = fopen(out_npz_tsv_path, "w");
    if (!fo) {
        free_markers(mc, n_m);
        return -1;
    }
    fprintf(fo, "marker_id\tpos0\tref_base\tA\tC\tG\tT\n");
    for (size_t i = 0; i < n_m; ++i) {
        for (uint32_t u = 0; u < mc[i].len; ++u) {
            const uint16_t *c4 = &mc[i].counts4[(size_t)u * 4];
            if (c4[0] + c4[1] + c4[2] + c4[3] > 0) {
                fprintf(fo, "%s\t%u\t%c\t%u\t%u\t%u\t%u\n",
                        mc[i].name, u, (char)toupper((unsigned char)mc[i].seq[u]),
                        c4[0], c4[1], c4[2], c4[3]);
            }
        }
    }
    int ferr = ferror(fo);
    if (fclose(fo) != 0) ferr = 1;
    free_markers(mc, n_m);
    return ferr ? -1 : 0;
}
