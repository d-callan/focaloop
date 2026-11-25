#include "meta_core.h"
#include <ctype.h>
#include <math.h>

typedef struct {
    char *name;
    uint32_t len;
    uint32_t *cov_depth;
    uint64_t hit_reads;
    uint64_t matched_kmers;
    uint64_t denom_kmers;
    char *best_contig;
    uint32_t best_contig_hits;
    uint32_t best_qstart0;
    uint32_t best_qend0;
    char best_strand;
} AmrGene;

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
        free(genes[i].cov_depth);
        free(genes[i].best_contig);
    }
    free(genes);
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
    if (kmer_size < 17 || kmer_size > 31) kmer_size = 27;
    if (min_read_kmer_hits <= 0) min_read_kmer_hits = 3;

    MetaFastxReader ref;
    if (meta_fastx_open(&ref, amr_ref_fasta) != 0) return -1;

    size_t g_cap = 512, n_genes = 0;
    AmrGene *genes = (AmrGene *)calloc(g_cap, sizeof(AmrGene));
    size_t kt_cap = 262144; /* power of 2 */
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
        genes[gi].len = (uint32_t)ref.seq_len;
        genes[gi].cov_depth = (uint32_t *)calloc(ref.seq_len, sizeof(uint32_t));
        genes[gi].best_strand = '+';
        if (!genes[gi].name || !genes[gi].cov_depth) {
            free(genes[gi].name);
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
    meta_fastx_close(&ref);

    const char *inputs[2] = { r1_fq, (r2_fq && r2_fq[0]) ? r2_fq : NULL };
    uint32_t hit_genes[512], hit_counts[512], hit_qmin[512], hit_qmax[512];
    int32_t hit_strand_vote[512];
    size_t hp_cap = 8192;
    uint32_t *hit_pos_gene = (uint32_t *)malloc(hp_cap * sizeof(uint32_t));
    uint32_t *hit_pos_list = (uint32_t *)malloc(hp_cap * sizeof(uint32_t));
    if (!hit_pos_gene || !hit_pos_list) {
        free(hit_pos_gene);
        free(hit_pos_list);
        free(kt);
        free_amr_genes(genes, n_genes);
        return -1;
    }

    for (int f = 0; f < 2; ++f) {
        if (!inputs[f]) continue;
        MetaFastxReader rd;
        if (meta_fastx_open(&rd, inputs[f]) != 0) continue;
        while (meta_fastx_next(&rd)) {
            if ((int32_t)rd.seq_len < kmer_size) continue;
            int n_hg = 0;
            size_t n_hp = 0;
            uint32_t n_rkmers = 0;
            uint64_t fk = 0, rk = 0;
            int vrun = 0;

            for (size_t i = 0; i < rd.seq_len; ++i) {
                int b = meta_base2bit((unsigned char)rd.seq[i]);
                if (b < 0) { vrun = 0; fk = rk = 0; continue; }
                fk = ((fk << 2) | (uint64_t)b) & kmask;
                rk = (rk >> 2) | ((uint64_t)(3 - b) << kshift);
                if (++vrun >= kmer_size) {
                    n_rkmers++;
                    uint64_t ck = (fk < rk) ? fk : rk;
                    uint8_t q_rc = (rk < fk) ? 1 : 0;
                    uint32_t qpos0 = (uint32_t)(i + 1 - (size_t)kmer_size);
                    size_t sl = (size_t)(meta_splitmix64(ck) & (kt_cap - 1));
                    while (kt[sl].kmer != ~0ULL) {
                        if (kt[sl].kmer == ck) {
                            uint32_t gi = kt[sl].gene_idx;
                            int same_sense = (kt[sl].is_rc == q_rc) ? 1 : -1;
                            int found = -1;
                            for (int x = 0; x < n_hg; ++x) {
                                if (hit_genes[x] == gi) { found = x; break; }
                            }
                            if (found >= 0) {
                                hit_counts[found]++;
                                if (qpos0 < hit_qmin[found]) hit_qmin[found] = qpos0;
                                if (qpos0 + (uint32_t)kmer_size > hit_qmax[found]) hit_qmax[found] = qpos0 + (uint32_t)kmer_size;
                                hit_strand_vote[found] += same_sense;
                            } else if (n_hg < 512) {
                                hit_genes[n_hg] = gi;
                                hit_counts[n_hg] = 1;
                                hit_qmin[n_hg] = qpos0;
                                hit_qmax[n_hg] = qpos0 + (uint32_t)kmer_size;
                                hit_strand_vote[n_hg] = same_sense;
                                n_hg++;
                            }
                            if (n_hp == hp_cap) {
                                size_t nhp = hp_cap * 2;
                                uint32_t *ngp = (uint32_t *)realloc(hit_pos_gene, nhp * sizeof(uint32_t));
                                uint32_t *nlp = (uint32_t *)realloc(hit_pos_list, nhp * sizeof(uint32_t));
                                if (ngp && nlp) {
                                    hit_pos_gene = ngp;
                                    hit_pos_list = nlp;
                                    hp_cap = nhp;
                                }
                            }
                            if (n_hp < hp_cap) {
                                hit_pos_gene[n_hp] = gi;
                                hit_pos_list[n_hp] = kt[sl].pos;
                                n_hp++;
                            }
                        }
                        sl = (sl + 1) & (kt_cap - 1);
                    }
                }
            }

            for (int x = 0; x < n_hg; ++x) {
                if ((int32_t)hit_counts[x] >= min_read_kmer_hits) {
                    uint32_t gi = hit_genes[x];
                    uint32_t g_kmers = (genes[gi].len >= (uint32_t)kmer_size)
                        ? (genes[gi].len - (uint32_t)kmer_size + 1U)
                        : 1U;
                    uint32_t denom = (n_rkmers < g_kmers) ? n_rkmers : g_kmers;
                    uint32_t matched = (hit_counts[x] <= denom) ? hit_counts[x] : denom;
                    genes[gi].hit_reads++;
                    genes[gi].matched_kmers += matched;
                    genes[gi].denom_kmers += denom;

                    if (hit_counts[x] > genes[gi].best_contig_hits) {
                        char *dup_c = amr_strdup(rd.name);
                        if (dup_c) {
                            free(genes[gi].best_contig);
                            genes[gi].best_contig = dup_c;
                            genes[gi].best_contig_hits = hit_counts[x];
                            genes[gi].best_qstart0 = hit_qmin[x];
                            genes[gi].best_qend0 = hit_qmax[x];
                            genes[gi].best_strand = (hit_strand_vote[x] >= 0) ? '+' : '-';
                        }
                    }

                    for (size_t p = 0; p < n_hp; ++p) {
                        if (hit_pos_gene[p] == gi) {
                            uint32_t st = hit_pos_list[p];
                            uint32_t en = st + (uint32_t)kmer_size;
                            if (en > genes[gi].len) en = genes[gi].len;
                            for (uint32_t u = st; u < en; ++u) genes[gi].cov_depth[u]++;
                        }
                    }
                }
            }
        }
        meta_fastx_close(&rd);
    }

    free(hit_pos_gene);
    free(hit_pos_list);

    FILE *fo = fopen(out_tsv_path, "w");
    if (!fo) {
        free(kt);
        free_amr_genes(genes, n_genes);
        return -1;
    }
    fprintf(fo, "gene_id\tgene_len\thit_reads\tcovered_bases\tcoverage_frac\tmean_depth\test_identity\tbest_contig\tcontig_start1\tcontig_end1\tstrand\n");
    for (size_t i = 0; i < n_genes; ++i) {
        if (genes[i].hit_reads == 0) continue;
        uint32_t cov_b = 0;
        uint64_t depth_sum = 0;
        for (uint32_t u = 0; u < genes[i].len; ++u) {
            if (genes[i].cov_depth[u] > 0) {
                cov_b++;
                depth_sum += genes[i].cov_depth[u];
            }
        }
        double cov_f = (double)cov_b / (double)genes[i].len;
        double mdepth = (double)depth_sum / (double)genes[i].len;
        double kr = (genes[i].denom_kmers > 0)
            ? ((double)genes[i].matched_kmers / (double)genes[i].denom_kmers)
            : 1.0;
        if (kr > 1.0) kr = 1.0;
        double est_id = pow(kr > 0.005 ? kr : 0.005, 1.0 / (double)kmer_size);
        if (est_id > 1.0) est_id = 1.0;
        fprintf(fo, "%s\t%u\t%llu\t%u\t%.6f\t%.4f\t%.6f\t%s\t%u\t%u\t%c\n",
                genes[i].name, genes[i].len,
                (unsigned long long)genes[i].hit_reads,
                cov_b, cov_f, mdepth, est_id,
                genes[i].best_contig ? genes[i].best_contig : "reads",
                genes[i].best_qstart0 + 1U,
                genes[i].best_qend0 > 0 ? genes[i].best_qend0 : genes[i].len,
                genes[i].best_strand);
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
