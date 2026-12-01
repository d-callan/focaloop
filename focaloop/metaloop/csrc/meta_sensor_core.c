#include "meta_core.h"
#include <ctype.h>
#include <math.h>

/* Universal 16S / 18S / ITS forward & reverse primer library (IUPAC degenerate) */
static const char *UNIVERSAL_PRIMERS[] = {
    "GTGYCAGCMGCCGCGGTAA",    /* 515F-Parada (16S V4) */
    "GTGCCAGCMGCCGCGGTAA",    /* 515F-Caporaso (16S V4) */
    "GGACTACNVGGGTWTCTAAT",   /* 806R-Apprill (16S V4) */
    "GGACTACHVGGGTWTCTAAT",   /* 806R-Caporaso (16S V4) */
    "CCTACGGGNGGCWGCAG",      /* 341F-Klindworth (16S V3-V4) */
    "GACTACHVGGGTATCTAATCC",  /* 785R-Klindworth (16S V3-V4) */
    "AGAGTTTGATCMTGGCTCAG",   /* 27F (full-length 16S) */
    "TACGGYTACCTTGTTACGACTT", /* 1492R (full-length 16S) */
    "CTTGGTCATTTAGAGGAAGTAA", /* ITS1F (fungal ITS1) */
    "GCTGCGTTCTTCATCGATGC",   /* ITS2 (fungal ITS1 rev) */
    "GCATCGATGAAGAACGCAGC",   /* ITS3 (fungal ITS2 fwd) */
    "TCCTCCGCTTATTGATATGC",   /* ITS4 (fungal ITS2 rev) */
    "GTGARTCATCGAATCTTTG",    /* fITS7 (fungal ITS2) */
    "GTACACACCGCCCGTC",       /* Euk1391f (18S V9) */
    "TGATCCTTCTGCAGGTTCACCTAC", /* EukBr (18S V9) */
    "CCAGCASCYGCGGTAATTCC",   /* TAReuk454FWD1 (18S V4) */
    NULL
};

/* Conserved 16S / 18S / 28S / 5.8S 19-mer anchor probes */
static const char *RRNA_ANCHORS_19[] = {
    "GTGCCAGCAGCCGCGGTAA",
    "GTGTCAGCCGCCGCGGTAA",
    "ATTAGATACCCTGGTAGTC",
    "GACTACCAGGGTATCTAAT",
    "ACTCCTACGGGAGGCAGCA",
    "TGCATGGCTGTCGTCAGCT",
    "CGGTGAATACGTTCCCGGG",
    "GTACACACCGCCCGTCACA",
    "AACTTTCAACAACGGATCT", /* 5.8S conserved fungal core */
    "GCATCGATGAAGAACGCAG", /* 5.8S conserved core */
    "GCTGCGTTCTTCATCGATG", /* 5.8S revcomp */
    "AGATACCGTCGTAGTCTTA", /* 18S conserved */
    NULL
};

static int match_iupac_prefix(const char *seq, size_t seq_len, const char *primer, int max_mm) {
    size_t plen = strlen(primer);
    size_t max_off = (seq_len >= 600) ? 24 : 4;
    for (size_t offset = 0; offset <= max_off; ++offset) {
        if (seq_len < offset + plen) break;
        int mm = 0;
        for (size_t i = 0; i < plen; ++i) {
            uint8_t m_seq = meta_iupac_mask((unsigned char)seq[offset + i]);
            uint8_t m_prm = meta_iupac_mask((unsigned char)primer[i]);
            if ((m_seq & m_prm) == 0) {
                mm++;
                if (mm > max_mm) break;
            }
        }
        if (mm <= max_mm) return 1;
    }
    return 0;
}

static uint64_t encode_exact_19mer(const char *s) {
    uint64_t v = 0;
    for (int i = 0; i < 19; ++i) {
        int b = meta_base2bit((unsigned char)s[i]);
        if (b < 0) return ~0ULL;
        v = (v << 2) | (uint64_t)b;
    }
    return v;
}

static int bsearch_u64(const uint64_t *arr, size_t n, uint64_t key) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        uint64_t v = arr[mid];
        if (v == key) return 1;
        if (v < key) lo = mid + 1;
        else hi = mid;
    }
    return 0;
}

static int cmp_u32(const void *a, const void *b) {
    uint32_t va = *(const uint32_t *)a;
    uint32_t vb = *(const uint32_t *)b;
    return (va > vb) - (va < vb);
}

static int ctz64_portable(uint64_t x) {
    if (x == 0) return 64;
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(x);
#else
    int c = 0;
    while ((x & 1ULL) == 0) {
        c++;
        x >>= 1;
    }
    return c;
#endif
}

int meta_sense_fastq(
    const char *r1_path,
    const char *r2_path,
    const MetaSensorConfig *cfg,
    MetaSensorReport *out_report
) {
    if (!r1_path || !out_report) return -1;
    memset(out_report, 0, sizeof(*out_report));

    const uint32_t max_reads = (cfg && cfg->max_reads > 0) ? cfg->max_reads : 50000U;
    MetaFastxReader r1, r2;
    if (meta_fastx_open(&r1, r1_path) != 0) return -1;
    int has_r2 = (r2_path && r2_path[0] != '\0') ? 1 : 0;
    if (has_r2 && meta_fastx_open(&r2, r2_path) != 0) {
        meta_fastx_close(&r1);
        return -1;
    }

    uint64_t rrna_keys[32];
    int n_rrna_keys = 0;
    for (int i = 0; RRNA_ANCHORS_19[i] != NULL && n_rrna_keys < 30; ++i) {
        uint64_t fw = encode_exact_19mer(RRNA_ANCHORS_19[i]);
        if (fw != ~0ULL) {
            uint64_t rv = 0;
            uint64_t tmp = fw;
            for (int j = 0; j < 19; ++j) {
                rv = (rv << 2) | (3ULL - (tmp & 3ULL));
                tmp >>= 2;
            }
            rrna_keys[n_rrna_keys++] = (fw < rv) ? fw : rv;
        }
    }

    uint64_t pos_counts[100][4];
    memset(pos_counts, 0, sizeof(pos_counts));

    const int HLL_P = 14;
    const int HLL_M = 1 << HLL_P;
    uint8_t *hll = (uint8_t *)calloc((size_t)HLL_M, 1);
    uint32_t *lengths = (uint32_t *)malloc((size_t)max_reads * sizeof(uint32_t));
    size_t rc_cap = 2048;
    char *rc_r2 = (char *)malloc(rc_cap);
    if (!hll || !lengths || !rc_r2) {
        free(hll);
        free(lengths);
        free(rc_r2);
        meta_fastx_close(&r1);
        if (has_r2) meta_fastx_close(&r2);
        return -1;
    }

    int n_primers = 0;
    while (UNIVERSAL_PRIMERS[n_primers] != NULL) n_primers++;
    uint64_t primer_hits[32];
    memset(primer_hits, 0, sizeof(primer_hits));

    uint64_t reads_n = 0;
    uint64_t bases_n = 0;
    uint64_t total_q_sum = 0;
    uint64_t total_q_bases = 0;
    uint64_t any_primer_reads = 0;
    uint64_t total_syncmers = 0;
    uint64_t rrna_hit_reads = 0;
    uint64_t host_hit_reads = 0;
    uint64_t pe_overlap_reads = 0;
    uint64_t pe_checked = 0;
    uint32_t max_len = 0;
    int saw_fasta = 0;

    uint64_t sync_buf[512];
    uint64_t host_buf[256];
    int sense_err = 0;

    while (reads_n < max_reads) {
        int ok_r1 = meta_fastx_next(&r1);
        int ok_r2 = has_r2 ? meta_fastx_next(&r2) : 0;
        if (has_r2 && ok_r1 != ok_r2) {
            sense_err = 1;
            break;
        }
        if (!ok_r1) break;
        if (has_r2 && !meta_qnames_match(r1.name, r2.name)) {
            sense_err = 1;
            break;
        }
        if (r1.is_fasta) saw_fasta = 1;

        size_t slen = r1.seq_len;
        lengths[reads_n] = (uint32_t)slen;
        if (slen > max_len) max_len = (uint32_t)slen;
        bases_n += slen;

        size_t lim100 = (slen < 100) ? slen : 100;
        for (size_t i = 0; i < lim100; ++i) {
            int b = meta_base2bit((unsigned char)r1.seq[i]);
            if (b >= 0) pos_counts[i][b]++;
        }

        if (!r1.is_fasta) {
            for (size_t i = 0; i < slen; ++i) {
                int q = (int)((unsigned char)r1.qual[i]) - 33;
                if (q < 0) q = 0;
                if (q > 60) q = 60;
                total_q_sum += (uint64_t)q;
            }
            total_q_bases += slen;
        }

        int hit_prm = 0;
        for (int p = 0; p < n_primers; ++p) {
            if (match_iupac_prefix(r1.seq, slen, UNIVERSAL_PRIMERS[p], 2)) {
                primer_hits[p]++;
                hit_prm = 1;
            }
        }
        if (hit_prm) any_primer_reads++;

        size_t ns = meta_extract_open_syncmers(r1.seq, slen, 21, 11, sync_buf, 512);
        total_syncmers += ns;
        for (size_t j = 0; j < ns; ++j) {
            uint64_t h = meta_splitmix64(sync_buf[j]);
            uint32_t idx = (uint32_t)(h >> (64 - HLL_P));
            uint64_t rem = (h << HLL_P) | (1ULL << (HLL_P - 1));
            uint8_t rho = (uint8_t)(ctz64_portable(rem) + 1);
            if (rho > hll[idx]) hll[idx] = rho;
        }

        if (slen >= 19) {
            const uint64_t mask19 = (1ULL << 38) - 1ULL;
            uint64_t fk = 0, rk = 0;
            int vrun = 0;
            int rhit = 0;
            for (size_t i = 0; i < slen && !rhit; ++i) {
                int b = meta_base2bit((unsigned char)r1.seq[i]);
                if (b < 0) { vrun = 0; fk = rk = 0; continue; }
                fk = ((fk << 2) | (uint64_t)b) & mask19;
                rk = (rk >> 2) | ((uint64_t)(3 - b) << 36);
                if (++vrun >= 19) {
                    uint64_t ck = (fk < rk) ? fk : rk;
                    for (int a = 0; a < n_rrna_keys; ++a) {
                        if (ck == rrna_keys[a]) { rhit = 1; break; }
                    }
                }
            }
            if (rhit) rrna_hit_reads++;
        }

        if (cfg && cfg->host_syncmers && cfg->n_host_syncmers > 0) {
            if (meta_host_sketch_is_bloom(cfg->host_syncmers, cfg->n_host_syncmers)) {
                size_t nh = meta_extract_minimizers_k31(r1.seq, slen, (int)cfg->host_syncmers[2], host_buf, 256);
                int h_hits = 0;
                int req = (nh >= 3) ? 3 : 2;
                for (size_t j = 0; j < nh; ++j) {
                    if (meta_bloom_query_key(cfg->host_syncmers + 4, cfg->host_syncmers[1], host_buf[j])) {
                        if (++h_hits >= req) break;
                    }
                }
                if (nh >= 2 && h_hits >= req) host_hit_reads++;
            } else {
                size_t nh = meta_extract_open_syncmers(r1.seq, slen, 31, 15, host_buf, 256);
                int h_hits = 0;
                for (size_t j = 0; j < nh; ++j) {
                    if (bsearch_u64(cfg->host_syncmers, cfg->n_host_syncmers, host_buf[j])) {
                        if (++h_hits >= 2) break;
                    }
                }
                if (h_hits >= 2) host_hit_reads++;
            }
        }

        /* Full-length reverse-complement R2 overlap probe (handles 2x301 MiSeq without 300 bp truncation) */
        if (has_r2 && ok_r2 && slen >= 60 && r2.seq_len >= 60) {
            pe_checked++;
            size_t l2 = r2.seq_len;
            if (l2 + 2 > rc_cap) {
                size_t ncap = l2 * 2 + 64;
                char *nb = (char *)realloc(rc_r2, ncap);
                if (nb) {
                    rc_r2 = nb;
                    rc_cap = ncap;
                } else {
                    l2 = rc_cap - 2;
                }
            }
            for (size_t i = 0; i < l2; ++i) {
                rc_r2[i] = meta_comp_char(r2.seq[l2 - 1 - i]);
            }
            rc_r2[l2] = '\0';

            int found_ov = 0;
            size_t max_ov = (slen < l2) ? slen : l2;
            for (size_t ov = 20; ov <= max_ov; ++ov) {
                const char *s1 = r1.seq + (slen - ov);
                int mm = 0;
                int max_mm = (int)(ov / 8);
                for (size_t k = 0; k < ov; ++k) {
                    if (toupper((unsigned char)s1[k]) != toupper((unsigned char)rc_r2[k])) {
                        if (++mm > max_mm) break;
                    }
                }
                if (mm <= max_mm) { found_ov = 1; break; }
            }
            if (found_ov) pe_overlap_reads++;
        }

        reads_n++;
    }

    free(rc_r2);
    int r_io_err = r1.io_err || (has_r2 ? r2.io_err : 0);
    meta_fastx_close(&r1);
    if (has_r2) meta_fastx_close(&r2);

    if (sense_err || r_io_err || reads_n == 0) {
        free(hll);
        free(lengths);
        return -1;
    }

    qsort(lengths, (size_t)reads_n, sizeof(uint32_t), cmp_u32);
    double median_len = (double)lengths[reads_n / 2];
    double q25 = (double)lengths[reads_n / 4];
    double q75 = (double)lengths[(reads_n * 3) / 4];
    double iqr_len = q75 - q25;

    double ent_5p = 0.0;
    int cnt_5p = 0;
    for (int i = 0; i < 20; ++i) {
        uint64_t row_sum = pos_counts[i][0] + pos_counts[i][1] + pos_counts[i][2] + pos_counts[i][3];
        if (row_sum >= 10) {
            double h = 0.0;
            for (int b = 0; b < 4; ++b) {
                if (pos_counts[i][b] > 0) {
                    double p = (double)pos_counts[i][b] / (double)row_sum;
                    h -= p * (log(p) / log(2.0));
                }
            }
            ent_5p += h;
            cnt_5p++;
        }
    }
    if (cnt_5p > 0) ent_5p /= (double)cnt_5p;

    double ent_mid = 0.0;
    int cnt_mid = 0;
    for (int i = 40; i < 100; ++i) {
        uint64_t row_sum = pos_counts[i][0] + pos_counts[i][1] + pos_counts[i][2] + pos_counts[i][3];
        if (row_sum >= 10) {
            double h = 0.0;
            for (int b = 0; b < 4; ++b) {
                if (pos_counts[i][b] > 0) {
                    double p = (double)pos_counts[i][b] / (double)row_sum;
                    h -= p * (log(p) / log(2.0));
                }
            }
            ent_mid += h;
            cnt_mid++;
        }
    }
    if (cnt_mid > 0) ent_mid /= (double)cnt_mid;

    double inv_sum = 0.0;
    int zeros = 0;
    for (int i = 0; i < HLL_M; ++i) {
        inv_sum += ldexp(1.0, -((int)hll[i]));
        if (hll[i] == 0) zeros++;
    }
    double alpha_m = 0.7213 / (1.0 + 1.079 / (double)HLL_M);
    double hll_est = alpha_m * (double)HLL_M * (double)HLL_M / inv_sum;
    if (hll_est <= 2.5 * (double)HLL_M && zeros > 0) {
        hll_est = (double)HLL_M * log((double)HLL_M / (double)zeros);
    }

    int top_prm = -1;
    uint64_t best_prm_cnt = 0;
    for (int p = 0; p < n_primers; ++p) {
        if (primer_hits[p] > best_prm_cnt) {
            best_prm_cnt = primer_hits[p];
            top_prm = p;
        }
    }

    double mean_q = (total_q_bases > 0) ? ((double)total_q_sum / (double)total_q_bases) : 40.0;
    double prm_frac = (double)any_primer_reads / (double)reads_n;
    double sync_ratio = (total_syncmers > 0) ? (hll_est / (double)total_syncmers) : 1.0;
    if (sync_ratio > 1.0) sync_ratio = 1.0;
    double pe_ov_frac = (pe_checked > 0) ? ((double)pe_overlap_reads / (double)pe_checked) : 0.0;
    double rrna_frac = (double)rrna_hit_reads / (double)reads_n;
    double host_frac = (double)host_hit_reads / (double)reads_n;

    int32_t chem = META_CHEM_ILLUMINA;
    if (saw_fasta) {
        chem = META_CHEM_FASTA;
    } else if (median_len >= 600.0) {
        if (mean_q >= 22.0 && iqr_len < 0.35 * median_len) chem = META_CHEM_HIFI;
        else if (mean_q >= 14.0) chem = META_CHEM_ONT_HQ;
        else chem = META_CHEM_ONT_LEGACY;
    }

    int32_t modality = META_MODALITY_SHOTGUN;
    if (saw_fasta && median_len >= 1500.0) {
        modality = META_MODALITY_MAG;
    } else if (prm_frac >= 0.35 || (rrna_frac >= 0.45 && sync_ratio < 0.35) ||
               (median_len >= 600.0 && rrna_frac >= 0.25 && iqr_len < 0.35 * median_len) ||
               (ent_5p > 0.0 && ent_5p < 1.40 && sync_ratio < 0.40)) {
        modality = META_MODALITY_AMPLICON;
    }

    out_report->modality = modality;
    out_report->chemistry = chem;
    out_report->reads_sampled = reads_n;
    out_report->bases_sampled = bases_n;
    out_report->mean_len = (double)bases_n / (double)reads_n;
    out_report->median_len = median_len;
    out_report->iqr_len = iqr_len;
    out_report->max_len = max_len;
    out_report->mean_phred = mean_q;
    out_report->entropy_5p = ent_5p;
    out_report->entropy_mid = ent_mid;
    out_report->primer_match_frac = prm_frac;
    out_report->top_primer_id = top_prm;
    out_report->unique_syncmer_ratio = sync_ratio;
    out_report->hll_cardinality = hll_est;
    out_report->pe_overlap_frac = pe_ov_frac;
    out_report->rrna_hit_frac = rrna_frac;
    out_report->host_hit_frac = host_frac;

    free(hll);
    free(lengths);
    return 0;
}

static void revcomp_str(const char *src, char *dst, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        dst[i] = meta_comp_char(src[len - 1 - i]);
    }
    dst[len] = '\0';
}

static int match_barcode(
    const char *obs,
    size_t obs_len,
    char **targets,
    const size_t *t_lens,
    int32_t n_samples,
    int32_t max_mm
) {
    int best_idx = -1;
    int best_mm = max_mm + 1;
    int tied = 0;
    for (int32_t i = 0; i < n_samples; ++i) {
        size_t tl = t_lens[i];
        if (obs_len < tl) continue;
        int mm = 0;
        for (size_t j = 0; j < tl; ++j) {
            if (toupper((unsigned char)obs[j]) != toupper((unsigned char)targets[i][j])) {
                if (++mm > max_mm) break;
            }
        }
        if (mm <= max_mm) {
            if (mm == 0) return i;
            if (mm < best_mm) {
                best_mm = mm;
                best_idx = i;
                tied = 0;
            } else if (mm == best_mm) {
                tied = 1;
            }
        }
    }
    return tied ? -1 : best_idx;
}

typedef struct {
    char *buf;
    size_t len;
    size_t cap;
    char path[2048];
    int initialized;
} GzAppendBuf;

static int flush_gz_buf(GzAppendBuf *gb) {
    if (gb->len == 0) return 0;
    MetaOutStream os;
    if (meta_out_open(&os, gb->path, gb->initialized) != 0) return -1;
    gb->initialized = 1;
    size_t wr = fwrite(gb->buf, 1, gb->len, os.fp);
    int c_rc = meta_out_close(&os);
    if (wr != gb->len || c_rc != 0) return -1;
    gb->len = 0;
    return 0;
}

static int append_fastq_rec(GzAppendBuf *gb, const char *name, const char *seq, size_t slen, const char *qual) {
    size_t nlen = strlen(name);
    size_t need = nlen + slen * 2 + 8;
    if (gb->len + need > gb->cap) {
        if (flush_gz_buf(gb) != 0) return -1;
        if (need > gb->cap) {
            size_t ncap = need + 65536;
            char *nb = (char *)realloc(gb->buf, ncap);
            if (!nb) return -1;
            gb->buf = nb;
            gb->cap = ncap;
        }
    }
    char *p = gb->buf + gb->len;
    *p++ = '@';
    memcpy(p, name, nlen); p += nlen;
    *p++ = '\n';
    memcpy(p, seq, slen); p += slen;
    *p++ = '\n';
    *p++ = '+';
    *p++ = '\n';
    memcpy(p, qual, slen); p += slen;
    *p++ = '\n';
    gb->len = (size_t)(p - gb->buf);
    return 0;
}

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
) {
    if (!barcodes_fq || !r1_fq || !barcode_seqs || !sample_ids || n_samples <= 0 || !out_dir) {
        return -1;
    }
    int has_r2 = (r2_fq && r2_fq[0] != '\0') ? 1 : 0;

    char **fwd_bc = (char **)calloc((size_t)n_samples, sizeof(char *));
    char **rc_bc = (char **)calloc((size_t)n_samples, sizeof(char *));
    size_t *bc_lens = (size_t *)calloc((size_t)n_samples, sizeof(size_t));
    if (!fwd_bc || !rc_bc || !bc_lens) {
        free(fwd_bc); free(rc_bc); free(bc_lens);
        return -1;
    }
    for (int32_t i = 0; i < n_samples; ++i) {
        size_t l = strlen(barcode_seqs[i]);
        bc_lens[i] = l;
        fwd_bc[i] = (char *)malloc(l + 1);
        rc_bc[i] = (char *)malloc(l + 1);
        if (!fwd_bc[i] || !rc_bc[i]) {
            for (int32_t k = 0; k <= i; ++k) { free(fwd_bc[k]); free(rc_bc[k]); }
            free(fwd_bc); free(rc_bc); free(bc_lens);
            return -1;
        }
        memcpy(fwd_bc[i], barcode_seqs[i], l + 1);
        revcomp_str(barcode_seqs[i], rc_bc[i], l);
    }

    int use_rc = (revcomp_mode == 1) ? 1 : 0;
    if (revcomp_mode == 2) {
        MetaFastxReader bprobe;
        if (meta_fastx_open(&bprobe, barcodes_fq) == 0) {
            uint64_t fh = 0, rh = 0, n_pr = 0;
            while (n_pr < 10000 && meta_fastx_next(&bprobe)) {
                if (match_barcode(bprobe.seq, bprobe.seq_len, fwd_bc, bc_lens, n_samples, max_mismatches) >= 0) fh++;
                if (match_barcode(bprobe.seq, bprobe.seq_len, rc_bc, bc_lens, n_samples, max_mismatches) >= 0) rh++;
                n_pr++;
            }
            meta_fastx_close(&bprobe);
            use_rc = (rh > fh) ? 1 : 0;
        }
    }
    if (out_used_revcomp) *out_used_revcomp = use_rc;
    char **active_bc = use_rc ? rc_bc : fwd_bc;

    GzAppendBuf *b1 = (GzAppendBuf *)calloc((size_t)n_samples, sizeof(GzAppendBuf));
    GzAppendBuf *b2 = has_r2 ? (GzAppendBuf *)calloc((size_t)n_samples, sizeof(GzAppendBuf)) : NULL;
    if (!b1 || (has_r2 && !b2)) {
        free(b1); free(b2);
        for (int32_t i = 0; i < n_samples; ++i) { free(fwd_bc[i]); free(rc_bc[i]); }
        free(fwd_bc); free(rc_bc); free(bc_lens);
        return -1;
    }

    int alloc_fail = 0;
    for (int32_t i = 0; i < n_samples; ++i) {
        b1[i].cap = 131072;
        b1[i].buf = (char *)malloc(b1[i].cap);
        if (!b1[i].buf) alloc_fail = 1;
        int nw1 = snprintf(b1[i].path, sizeof(b1[i].path), "%s/%s_%d_L001_R1_001.fastq.gz", out_dir, sample_ids[i], (int)i);
        if (nw1 < 0 || (size_t)nw1 >= sizeof(b1[i].path)) alloc_fail = 1;
        if (has_r2) {
            b2[i].cap = 131072;
            b2[i].buf = (char *)malloc(b2[i].cap);
            if (!b2[i].buf) alloc_fail = 1;
            int nw2 = snprintf(b2[i].path, sizeof(b2[i].path), "%s/%s_%d_L001_R2_001.fastq.gz", out_dir, sample_ids[i], (int)i);
            if (nw2 < 0 || (size_t)nw2 >= sizeof(b2[i].path)) alloc_fail = 1;
        }
        if (out_sample_counts) out_sample_counts[i] = 0;
    }
    if (alloc_fail) {
        for (int32_t i = 0; i < n_samples; ++i) {
            free(b1[i].buf);
            if (has_r2) free(b2[i].buf);
            free(fwd_bc[i]);
            free(rc_bc[i]);
        }
        free(b1); free(b2); free(fwd_bc); free(rc_bc); free(bc_lens);
        return -1;
    }

    MetaFastxReader rb, rr1, rr2;
    if (meta_fastx_open(&rb, barcodes_fq) != 0) {
        for (int32_t i = 0; i < n_samples; ++i) { free(b1[i].buf); if (has_r2) free(b2[i].buf); free(fwd_bc[i]); free(rc_bc[i]); }
        free(b1); free(b2); free(fwd_bc); free(rc_bc); free(bc_lens);
        return -1;
    }
    if (meta_fastx_open(&rr1, r1_fq) != 0) {
        meta_fastx_close(&rb);
        for (int32_t i = 0; i < n_samples; ++i) { free(b1[i].buf); if (has_r2) free(b2[i].buf); free(fwd_bc[i]); free(rc_bc[i]); }
        free(b1); free(b2); free(fwd_bc); free(rc_bc); free(bc_lens);
        return -1;
    }
    if (has_r2 && meta_fastx_open(&rr2, r2_fq) != 0) {
        meta_fastx_close(&rb);
        meta_fastx_close(&rr1);
        for (int32_t i = 0; i < n_samples; ++i) { free(b1[i].buf); free(b2[i].buf); free(fwd_bc[i]); free(rc_bc[i]); }
        free(b1); free(b2); free(fwd_bc); free(rc_bc); free(bc_lens);
        return -1;
    }

    uint64_t tot = 0;
    int io_err = 0;
    while (1) {
        int ok_b = meta_fastx_next(&rb);
        int ok_r1 = meta_fastx_next(&rr1);
        int ok_r2 = has_r2 ? meta_fastx_next(&rr2) : ok_r1;
        if (ok_b != ok_r1 || (has_r2 && ok_r1 != ok_r2)) {
            io_err = 1;
            break;
        }
        if (!ok_r1) break;
        if (has_r2 && !meta_qnames_match(rr1.name, rr2.name)) {
            io_err = 1;
            break;
        }
        tot++;
        int idx = match_barcode(rb.seq, rb.seq_len, active_bc, bc_lens, n_samples, max_mismatches);
        if (idx >= 0) {
            if (append_fastq_rec(&b1[idx], rr1.name, rr1.seq, rr1.seq_len, rr1.qual) != 0) { io_err = 1; break; }
            if (has_r2 && append_fastq_rec(&b2[idx], rr2.name, rr2.seq, rr2.seq_len, rr2.qual) != 0) { io_err = 1; break; }
            if (out_sample_counts) out_sample_counts[idx]++;
        }
    }

    if (rb.io_err || rr1.io_err || (has_r2 && rr2.io_err)) io_err = 1;
    meta_fastx_close(&rb);
    meta_fastx_close(&rr1);
    if (has_r2) meta_fastx_close(&rr2);

    for (int32_t i = 0; i < n_samples; ++i) {
        if (flush_gz_buf(&b1[i]) != 0) io_err = 1;
        free(b1[i].buf);
        if (has_r2) {
            if (flush_gz_buf(&b2[i]) != 0) io_err = 1;
            free(b2[i].buf);
        }
        free(fwd_bc[i]);
        free(rc_bc[i]);
    }
    free(b1);
    free(b2);
    free(fwd_bc);
    free(rc_bc);
    free(bc_lens);
    if (io_err) return -1;
    if (out_total_reads) *out_total_reads = tot;
    return 0;
}
