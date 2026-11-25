#include "meta_core.h"
#include <ctype.h>
#include <math.h>

static char *depth_strdup(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s) + 1;
    char *p = (char *)malloc(n);
    if (p) memcpy(p, s, n);
    return p;
}

static void build_tnf_map(int map256[256]) {
    int next_id = 0;
    for (int k = 0; k < 256; ++k) map256[k] = -1;
    for (int k = 0; k < 256; ++k) {
        if (map256[k] >= 0) continue;
        int rc = 0;
        int tmp = k;
        for (int i = 0; i < 4; ++i) {
            rc = (rc << 2) | (3 - (tmp & 3));
            tmp >>= 2;
        }
        map256[k] = next_id;
        map256[rc] = next_id;
        next_id++;
    }
}

int meta_compute_contig_tnf(
    const char *contig_fasta,
    int32_t min_contig_len,
    double *out_tnf_matrix,
    uint32_t *out_contig_lens,
    uint32_t max_contigs
) {
    if (!contig_fasta || !out_tnf_matrix) return -1;
    MetaFastxReader r;
    if (meta_fastx_open(&r, contig_fasta) != 0) return -1;

    int map256[256];
    build_tnf_map(map256);

    uint32_t idx = 0;
    while (idx < max_contigs && meta_fastx_next(&r)) {
        if ((int32_t)r.seq_len < min_contig_len) continue;
        uint64_t counts[136];
        memset(counts, 0, sizeof(counts));
        int kmer = 0, valid = 0;
        uint64_t total_4 = 0;
        for (size_t i = 0; i < r.seq_len; ++i) {
            int b = meta_base2bit((unsigned char)r.seq[i]);
            if (b < 0) { valid = 0; kmer = 0; continue; }
            kmer = ((kmer << 2) | b) & 0xFF;
            if (++valid >= 4) {
                counts[map256[kmer]]++;
                total_4++;
            }
        }
        double norm = (double)total_4 + 136.0 * 0.5;
        for (int d = 0; d < 136; ++d) {
            out_tnf_matrix[(size_t)idx * 136 + (size_t)d] = ((double)counts[d] + 0.5) / norm;
        }
        if (out_contig_lens) out_contig_lens[idx] = (uint32_t)r.seq_len;
        idx++;
    }
    meta_fastx_close(&r);
    return (int)idx;
}

typedef struct {
    char *name;
    char *seq;
    uint32_t len;
    int32_t *delta;
    uint64_t mapped_reads;
} ContigDepthAcc;

typedef struct {
    uint64_t hash;
    uint32_t idx;
    int used;
} NameSlot;

static uint64_t hash_name(const char *s) {
    uint64_t h = 0xcbf29ce484222325ULL;
    while (*s) {
        h ^= (uint64_t)(unsigned char)(*s++);
        h *= 0x100000001b3ULL;
    }
    return meta_splitmix64(h);
}

static void free_contigs_acc(ContigDepthAcc *contigs, size_t n_c) {
    if (!contigs) return;
    for (size_t i = 0; i < n_c; ++i) {
        free(contigs[i].name);
        free(contigs[i].seq);
        free(contigs[i].delta);
    }
    free(contigs);
}

int meta_depth_from_sam(
    const char *contig_fasta,
    const char *sam_path,
    double min_ident,
    int32_t edge_trim_bp,
    int32_t min_mapq,
    const char *out_depth_tsv,
    MetaDepthStats *out_stats
) {
    if (!contig_fasta || !sam_path || !out_depth_tsv) return -1;
    if (edge_trim_bp < 0) edge_trim_bp = 75;

    MetaFastxReader cf;
    if (meta_fastx_open(&cf, contig_fasta) != 0) return -1;

    size_t c_cap = 1024, n_c = 0;
    ContigDepthAcc *contigs = (ContigDepthAcc *)calloc(c_cap, sizeof(ContigDepthAcc));
    if (!contigs) {
        meta_fastx_close(&cf);
        return -1;
    }
    while (meta_fastx_next(&cf)) {
        if (cf.seq_len > (size_t)UINT32_MAX - 4U) continue;
        if (n_c == c_cap) {
            size_t ncc = c_cap * 2;
            ContigDepthAcc *nc = (ContigDepthAcc *)realloc(contigs, ncc * sizeof(ContigDepthAcc));
            if (!nc) {
                free_contigs_acc(contigs, n_c);
                meta_fastx_close(&cf);
                return -1;
            }
            memset(nc + c_cap, 0, (ncc - c_cap) * sizeof(ContigDepthAcc));
            contigs = nc;
            c_cap = ncc;
        }
        contigs[n_c].name = depth_strdup(cf.name);
        contigs[n_c].seq = depth_strdup(cf.seq);
        contigs[n_c].len = (uint32_t)cf.seq_len;
        contigs[n_c].delta = (int32_t *)calloc(cf.seq_len + 2, sizeof(int32_t));
        contigs[n_c].mapped_reads = 0;
        if (!contigs[n_c].name || !contigs[n_c].seq || !contigs[n_c].delta) {
            free(contigs[n_c].name);
            free(contigs[n_c].seq);
            free(contigs[n_c].delta);
            free_contigs_acc(contigs, n_c);
            meta_fastx_close(&cf);
            return -1;
        }
        n_c++;
    }
    meta_fastx_close(&cf);

    size_t ht_cap = 1;
    while (ht_cap < n_c * 4 + 16) ht_cap *= 2;
    NameSlot *ht = (NameSlot *)calloc(ht_cap, sizeof(NameSlot));
    if (!ht) {
        free_contigs_acc(contigs, n_c);
        return -1;
    }
    for (uint32_t i = 0; i < (uint32_t)n_c; ++i) {
        uint64_t h = hash_name(contigs[i].name);
        size_t sl = (size_t)(h & (ht_cap - 1));
        while (ht[sl].used) sl = (sl + 1) & (ht_cap - 1);
        ht[sl].hash = h;
        ht[sl].idx = i;
        ht[sl].used = 1;
    }

    FILE *sf = (strcmp(sam_path, "-") == 0) ? stdin : fopen(sam_path, "r");
    if (!sf) {
        free(ht);
        free_contigs_acc(contigs, n_c);
        return -1;
    }

    MetaDepthStats st;
    memset(&st, 0, sizeof(st));
    st.n_contigs = (uint32_t)n_c;

    size_t lcap = 0;
    char *line = NULL;
    ssize_t llen = 0;
    while ((llen = meta_fp_getline(sf, &line, &lcap)) >= 0) {
        if (llen == 0 || line[0] == '@') continue;

        char *fields[12];
        int nf = 0;
        char *p = line;
        char *opt_start = NULL;
        while (nf < 11 && *p) {
            fields[nf++] = p;
            char *tab = strchr(p, '\t');
            if (!tab) { p = NULL; break; }
            *tab = '\0';
            p = tab + 1;
        }
        opt_start = p;
        if (nf < 10) continue;

        char *ep = NULL;
        long flag = strtol(fields[1], &ep, 10);
        if (ep == fields[1]) continue;
        /* Ignore secondary/supplementary alignments BEFORE counting primary reads */
        if (flag & (0x100L | 0x800L)) continue;
        st.total_alignments++;

        if (flag & 0x4L) {
            st.unmapped_alignments++;
            continue;
        }
        long mapq = strtol(fields[4], &ep, 10);
        if (ep == fields[4] || mapq < (long)min_mapq) continue;

        uint64_t h = hash_name(fields[2]);
        size_t sl = (size_t)(h & (ht_cap - 1));
        ssize_t ci = -1;
        while (ht[sl].used) {
            if (ht[sl].hash == h && strcmp(contigs[ht[sl].idx].name, fields[2]) == 0) {
                ci = (ssize_t)ht[sl].idx;
                break;
            }
            sl = (sl + 1) & (ht_cap - 1);
        }
        if (ci < 0) continue;

        long pos1 = strtol(fields[3], &ep, 10);
        if (ep == fields[3] || pos1 <= 0 || pos1 > (long)INT32_MAX) continue;
        uint64_t start0 = (uint64_t)(pos1 - 1);
        uint64_t clen = (uint64_t)contigs[ci].len;
        if (start0 >= clen) continue;

        const char *cp = fields[5];
        const char *rseq = fields[9];
        if (cp[0] == '*') continue;
        size_t rseq_len = (rseq[0] == '*') ? 0 : strlen(rseq);

        uint64_t ref_span = 0, aln_cols = 0, soft_clips = 0, qp = 0, seq_matches = 0;
        int cigar_bad = 0;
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
                if (rseq_len > 0 && qp + ulen > rseq_len) { cigar_bad = 1; break; }
                if (rseq_len > 0) {
                    for (uint64_t k = 0; k < ulen; ++k) {
                        uint64_t rp_k = start0 + ref_span + k;
                        if (rp_k < clen &&
                            toupper((unsigned char)contigs[ci].seq[rp_k]) ==
                            toupper((unsigned char)rseq[qp + k])) {
                            seq_matches++;
                        }
                    }
                }
                ref_span += ulen;
                aln_cols += ulen;
                qp += ulen;
            } else if (op == 'D' || op == 'N') {
                ref_span += ulen;
                if (op == 'D') aln_cols += ulen;
            } else if (op == 'I') {
                if (rseq_len > 0 && qp + ulen > rseq_len) { cigar_bad = 1; break; }
                aln_cols += ulen;
                qp += ulen;
            } else if (op == 'S') {
                if (rseq_len > 0 && qp + ulen > rseq_len) { cigar_bad = 1; break; }
                soft_clips += ulen;
                qp += ulen;
            } else if (op == 'H' || op == 'P') {
                soft_clips += ulen;
            } else {
                cigar_bad = 1;
                break;
            }
        }
        if (cigar_bad || ref_span == 0 || aln_cols == 0) continue;

        /* Parse optional NM:i:<val> tag if present, else enforce min_ident directly from SEQ vs contig */
        long nm_val = -1;
        if (opt_start) {
            const char *nm_ptr = strstr(opt_start, "NM:i:");
            if (nm_ptr) {
                char *nep = NULL;
                long v = strtol(nm_ptr + 5, &nep, 10);
                if (nep != nm_ptr + 5 && v >= 0) nm_val = v;
            }
        }
        if (min_ident > 0.0) {
            double ident = 0.0;
            if (nm_val >= 0) {
                ident = 1.0 - ((double)nm_val / (double)aln_cols);
            } else if (rseq_len > 0) {
                ident = (double)seq_matches / (double)aln_cols;
            }
            if (ident < min_ident) continue;
        }

        uint64_t end0 = start0 + ref_span;
        if (end0 > clen) end0 = clen;
        if (soft_clips > 30 && start0 > 20 && end0 + 20 < clen) {
            if ((double)aln_cols / (double)(aln_cols + soft_clips) < 0.70) continue;
        }

        if (start0 < end0) {
            contigs[ci].delta[start0] += 1;
            contigs[ci].delta[end0] -= 1;
            contigs[ci].mapped_reads++;
            st.accepted_alignments++;
        }
    }
    if (sf != stdin) fclose(sf);
    free(line);
    free(ht);

    FILE *fo = fopen(out_depth_tsv, "w");
    if (!fo) {
        free_contigs_acc(contigs, n_c);
        return -1;
    }
    fprintf(fo, "contigName\tcontigLen\tmeanDepth\tvarDepth\tcoveredBases\tmappedReads\n");

    for (size_t i = 0; i < n_c; ++i) {
        uint32_t L = contigs[i].len;
        int32_t *d = contigs[i].delta;

        uint32_t w_start = 0, w_end = L;
        if (L > (uint32_t)(2 * edge_trim_bp + 50)) {
            w_start = (uint32_t)edge_trim_bp;
            w_end = L - (uint32_t)edge_trim_bp;
        }

        int64_t cur = 0;
        uint32_t cov_bases = 0;
        double sum_x = 0.0;
        for (uint32_t p = 0; p < L; ++p) {
            cur += d[p];
            if (cur < 0) cur = 0;
            if (cur > 0) cov_bases++;
            if (p >= w_start && p < w_end) {
                sum_x += (double)cur;
            }
        }
        uint32_t w_len = (w_end > w_start) ? (w_end - w_start) : 1;
        double mean_d = (L > 0) ? (sum_x / (double)w_len) : 0.0;

        cur = 0;
        double sum_sq = 0.0;
        for (uint32_t p = 0; p < w_end; ++p) {
            cur += d[p];
            if (cur < 0) cur = 0;
            if (p >= w_start) {
                double diff = (double)cur - mean_d;
                sum_sq += diff * diff;
            }
        }
        double var_d = (w_len > 1) ? (sum_sq / (double)(w_len - 1)) : 0.0;

        fprintf(fo, "%s\t%u\t%.6f\t%.6f\t%u\t%llu\n",
                contigs[i].name, L, mean_d, var_d, cov_bases,
                (unsigned long long)contigs[i].mapped_reads);
    }
    int ferr = ferror(fo);
    if (fclose(fo) != 0) ferr = 1;
    free_contigs_acc(contigs, n_c);
    if (ferr) return -1;
    if (out_stats) *out_stats = st;
    return 0;
}
