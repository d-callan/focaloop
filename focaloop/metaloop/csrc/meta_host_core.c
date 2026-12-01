#include "meta_core.h"

#define MSYNC_MAGIC 0x4D53594E43303031ULL /* "MSYNC001" */

static int cmp_u64_asc(const void *a, const void *b) {
    uint64_t va = *(const uint64_t *)a;
    uint64_t vb = *(const uint64_t *)b;
    return (va > vb) - (va < vb);
}

static int cmp_u32_desc(const void *a, const void *b) {
    uint32_t va = *(const uint32_t *)a;
    uint32_t vb = *(const uint32_t *)b;
    return (vb > va) - (vb < va);
}

void meta_free_buffer(void *ptr) {
    free(ptr);
}

int meta_build_syncmer_sketch(
    const char *fasta_path,
    uint64_t **out_syncmers,
    size_t *out_count
) {
    if (!fasta_path || !out_syncmers || !out_count) return -1;
    MetaFastxReader r;
    if (meta_fastx_open(&r, fasta_path) != 0) return -1;

    size_t cap = 65536;
    size_t len = 0;
    uint64_t *arr = (uint64_t *)malloc(cap * sizeof(uint64_t));
    size_t tmp_cap = 65536;
    uint64_t *tmp = (uint64_t *)malloc(tmp_cap * sizeof(uint64_t));
    if (!arr || !tmp) {
        free(arr);
        free(tmp);
        meta_fastx_close(&r);
        return -1;
    }

    while (meta_fastx_next(&r)) {
        if (r.seq_len < 31) continue;
        size_t max_expected = r.seq_len / 4 + 64;
        if (max_expected > tmp_cap) {
            if (max_expected > SIZE_MAX / (2 * sizeof(uint64_t))) {
                free(arr);
                free(tmp);
                meta_fastx_close(&r);
                return -1;
            }
            size_t ntc = max_expected * 2;
            uint64_t *ntmp = (uint64_t *)realloc(tmp, ntc * sizeof(uint64_t));
            if (!ntmp) {
                free(arr);
                free(tmp);
                meta_fastx_close(&r);
                return -1;
            }
            tmp = ntmp;
            tmp_cap = ntc;
        }
        size_t ns = meta_extract_open_syncmers(r.seq, r.seq_len, 31, 15, tmp, tmp_cap);
        if (len + ns > cap) {
            size_t ncap = cap;
            while (len + ns > ncap) {
                if (ncap > SIZE_MAX / (2 * sizeof(uint64_t))) {
                    free(arr);
                    free(tmp);
                    meta_fastx_close(&r);
                    return -1;
                }
                ncap *= 2;
            }
            uint64_t *narr = (uint64_t *)realloc(arr, ncap * sizeof(uint64_t));
            if (!narr) {
                free(arr);
                free(tmp);
                meta_fastx_close(&r);
                return -1;
            }
            arr = narr;
            cap = ncap;
        }
        memcpy(arr + len, tmp, ns * sizeof(uint64_t));
        len += ns;
    }
    int io_err = r.io_err;
    free(tmp);
    meta_fastx_close(&r);
    if (io_err) {
        free(arr);
        return -1;
    }

    if (len > 1) {
        qsort(arr, len, sizeof(uint64_t), cmp_u64_asc);
        size_t u = 1;
        for (size_t i = 1; i < len; ++i) {
            if (arr[i] != arr[u - 1]) arr[u++] = arr[i];
        }
        len = u;
    }
    *out_syncmers = arr;
    *out_count = len;
    return 0;
}

int meta_save_syncmer_sketch(
    const char *sketch_path,
    const uint64_t *syncmers,
    size_t count
) {
    if (!sketch_path || (count > 0 && !syncmers)) return -1;
    FILE *fp = fopen(sketch_path, "wb");
    if (!fp) return -1;
    uint64_t hdr[2] = { MSYNC_MAGIC, (uint64_t)count };
    if (fwrite(hdr, sizeof(uint64_t), 2, fp) != 2) {
        fclose(fp);
        return -1;
    }
    if (count > 0) {
        if (fwrite(syncmers, sizeof(uint64_t), count, fp) != count) {
            fclose(fp);
            return -1;
        }
    }
    if (fclose(fp) != 0) return -1;
    return 0;
}

int meta_build_host_bloom_sketch(
    const char * const *fasta_paths,
    int32_t n_fastas,
    uint64_t n_blocks,
    int32_t w_minimizer,
    const char *out_sketch_path,
    uint64_t *out_inserted
) {
    if (!fasta_paths || n_fastas <= 0 || !out_sketch_path) return -1;
    if (n_blocks == 0 || n_blocks > (1ULL << 25)) return -1;
    if (w_minimizer < 1 || w_minimizer > 128) w_minimizer = 60;
    if (n_blocks > (uint64_t)(SIZE_MAX / (8 * sizeof(uint64_t)))) return -1;

    size_t n_words = (size_t)(n_blocks * 8ULL);
    uint64_t *blocks = (uint64_t *)calloc(n_words, sizeof(uint64_t));
    size_t mbuf_cap = 131072;
    uint64_t *mbuf = (uint64_t *)malloc(mbuf_cap * sizeof(uint64_t));
    if (!blocks || !mbuf) {
        free(blocks);
        free(mbuf);
        return -1;
    }

    uint64_t inserted = 0;
    for (int32_t f = 0; f < n_fastas; ++f) {
        if (!fasta_paths[f]) {
            free(blocks);
            free(mbuf);
            return -1;
        }
        MetaFastxReader r;
        if (meta_fastx_open(&r, fasta_paths[f]) != 0) {
            free(blocks);
            free(mbuf);
            return -1;
        }
        while (meta_fastx_next(&r)) {
            if (r.seq_len < 31) continue;
            size_t need = r.seq_len / (size_t)(w_minimizer > 4 ? (w_minimizer / 3) : 1) + 256;
            if (need > mbuf_cap) {
                if (need > SIZE_MAX / (2 * sizeof(uint64_t))) {
                    meta_fastx_close(&r);
                    free(blocks);
                    free(mbuf);
                    return -1;
                }
                size_t ncap = need * 2;
                uint64_t *nmb = (uint64_t *)realloc(mbuf, ncap * sizeof(uint64_t));
                if (!nmb) {
                    meta_fastx_close(&r);
                    free(blocks);
                    free(mbuf);
                    return -1;
                }
                mbuf = nmb;
                mbuf_cap = ncap;
            }
            size_t nm = meta_extract_minimizers_k31(r.seq, r.seq_len, (int)w_minimizer, mbuf, mbuf_cap);
            for (size_t i = 0; i < nm; ++i) {
                meta_bloom_insert_key(blocks, n_blocks, mbuf[i]);
            }
            inserted += (uint64_t)nm;
        }
        int io_err = r.io_err;
        meta_fastx_close(&r);
        if (io_err) {
            free(blocks);
            free(mbuf);
            return -1;
        }
    }
    free(mbuf);

    FILE *fp = fopen(out_sketch_path, "wb");
    if (!fp) {
        free(blocks);
        return -1;
    }
    uint64_t hdr[4] = { META_MSYNC2_MAGIC, n_blocks, (uint64_t)w_minimizer, inserted };
    if (fwrite(hdr, sizeof(uint64_t), 4, fp) != 4 || fwrite(blocks, sizeof(uint64_t), n_words, fp) != n_words) {
        fclose(fp);
        free(blocks);
        return -1;
    }
    free(blocks);
    if (fclose(fp) != 0) return -1;
    if (out_inserted) *out_inserted = inserted;
    return 0;
}

int meta_load_syncmer_sketch(
    const char *sketch_path,
    uint64_t **out_syncmers,
    size_t *out_count
) {
    if (!sketch_path || !out_syncmers || !out_count) return -1;
    FILE *fp = fopen(sketch_path, "rb");
    if (!fp) return -1;
    uint64_t hdr[2] = { 0, 0 };
    if (fread(hdr, sizeof(uint64_t), 2, fp) != 2) {
        fclose(fp);
        return -1;
    }

    if (hdr[0] == META_MSYNC2_MAGIC) {
        uint64_t hdr2[2] = { 0, 0 };
        if (fread(hdr2, sizeof(uint64_t), 2, fp) != 2) {
            fclose(fp);
            return -1;
        }
        uint64_t n_blocks = hdr[1];
        uint64_t w_min = hdr2[0];
        if (n_blocks == 0 || n_blocks > (1ULL << 25) || w_min < 1 || w_min > 128) {
            fclose(fp);
            return -1;
        }
        uint64_t total_words = 4ULL + n_blocks * 8ULL;
        if (total_words > (uint64_t)(SIZE_MAX / sizeof(uint64_t))) {
            fclose(fp);
            return -1;
        }
        if (fseek(fp, 0, SEEK_END) == 0) {
            long fsz = ftell(fp);
            if (fsz >= 0 && (uint64_t)fsz < total_words * sizeof(uint64_t)) {
                fclose(fp);
                return -1;
            }
            if (fseek(fp, 32L, SEEK_SET) != 0) {
                fclose(fp);
                return -1;
            }
        }
        uint64_t *arr = (uint64_t *)malloc((size_t)total_words * sizeof(uint64_t));
        if (!arr) {
            fclose(fp);
            return -1;
        }
        arr[0] = META_MSYNC2_MAGIC;
        arr[1] = n_blocks;
        arr[2] = w_min;
        arr[3] = hdr2[1];
        size_t n_data = (size_t)(n_blocks * 8ULL);
        if (fread(arr + 4, sizeof(uint64_t), n_data, fp) != n_data) {
            free(arr);
            fclose(fp);
            return -1;
        }
        fclose(fp);
        *out_syncmers = arr;
        *out_count = (size_t)total_words;
        return 0;
    }

    if (hdr[0] != MSYNC_MAGIC) {
        fclose(fp);
        return -1;
    }
    /* Guard against 32-bit/64-bit size_t multiplication wraparound and absurd counts (>256M syncmers = 2 GiB) */
    const uint64_t MAX_SYNCMERS = (1ULL << 28);
    if (hdr[1] > MAX_SYNCMERS || hdr[1] > (uint64_t)(SIZE_MAX / sizeof(uint64_t))) {
        fclose(fp);
        return -1;
    }
    size_t n = (size_t)hdr[1];
    if (fseek(fp, 0, SEEK_END) == 0) {
        long fsz = ftell(fp);
        if (fsz >= 0 && (uint64_t)fsz < 16ULL + (uint64_t)n * sizeof(uint64_t)) {
            fclose(fp);
            return -1;
        }
        if (fseek(fp, 16L, SEEK_SET) != 0) {
            fclose(fp);
            return -1;
        }
    }

    uint64_t *arr = (uint64_t *)malloc((n > 0 ? n : 1) * sizeof(uint64_t));
    if (!arr) {
        fclose(fp);
        return -1;
    }
    if (n > 0 && fread(arr, sizeof(uint64_t), n, fp) != n) {
        free(arr);
        fclose(fp);
        return -1;
    }
    fclose(fp);

    /* Ensure ascending sort order so binary search is unconditionally valid */
    int sorted = 1;
    for (size_t i = 1; i < n; ++i) {
        if (arr[i] < arr[i - 1]) {
            sorted = 0;
            break;
        }
    }
    if (!sorted && n > 1) {
        qsort(arr, n, sizeof(uint64_t), cmp_u64_asc);
    }

    *out_syncmers = arr;
    *out_count = n;
    return 0;
}

static inline int bloom_and_bsearch(
    const uint64_t *bloom,
    uint64_t bloom_mask,
    const uint64_t *sorted,
    size_t n,
    uint64_t key
) {
    uint64_t h = meta_splitmix64(key);
    uint64_t bit1 = h & bloom_mask;
    uint64_t bit2 = (h >> 28) & bloom_mask;
    if ((bloom[bit1 >> 6] & (1ULL << (bit1 & 63))) == 0) return 0;
    if ((bloom[bit2 >> 6] & (1ULL << (bit2 & 63))) == 0) return 0;

    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        uint64_t v = sorted[mid];
        if (v == key) return 1;
        if (v < key) lo = mid + 1;
        else hi = mid;
    }
    return 0;
}

static size_t extract_lowest_k31s(
    const char *seq,
    size_t len,
    uint64_t *out_k,
    uint64_t *out_h,
    size_t max_keep
) {
    if (!seq || len < 31 || max_keep == 0) return 0;
    const uint64_t kmask = (1ULL << 62) - 1ULL;
    const int kshift = 60;
    uint64_t fk = 0, rk = 0;
    int valid = 0;
    size_t n_found = 0;

    for (size_t i = 0; i < len; ++i) {
        int b = meta_base2bit((unsigned char)seq[i]);
        if (b < 0) {
            valid = 0;
            fk = rk = 0;
            continue;
        }
        fk = ((fk << 2) | (uint64_t)b) & kmask;
        rk = (rk >> 2) | ((uint64_t)(3 - b) << kshift);
        if (++valid >= 31) {
            uint64_t ck = (fk < rk) ? fk : rk;
            uint64_t h = meta_splitmix64(ck);
            int dup = 0;
            for (size_t z = 0; z < n_found; ++z) {
                if (out_k[z] == ck) { dup = 1; break; }
            }
            if (dup) continue;
            if (n_found < max_keep) {
                size_t pos = n_found++;
                while (pos > 0 && h < out_h[pos - 1]) {
                    out_h[pos] = out_h[pos - 1];
                    out_k[pos] = out_k[pos - 1];
                    pos--;
                }
                out_h[pos] = h;
                out_k[pos] = ck;
            } else if (h < out_h[max_keep - 1]) {
                size_t pos = max_keep - 1;
                while (pos > 0 && h < out_h[pos - 1]) {
                    out_h[pos] = out_h[pos - 1];
                    out_k[pos] = out_k[pos - 1];
                    pos--;
                }
                out_h[pos] = h;
                out_k[pos] = ck;
            }
        }
    }
    return n_found;
}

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
) {
    if (!r1_in) return -1;
    int has_r2 = (r2_in && r2_in[0] != '\0') ? 1 : 0;
    if (min_syncmer_hits <= 0) min_syncmer_hits = 2;

    int is_bloom = meta_host_sketch_is_bloom(host_syncmers, n_host_syncmers);
    uint64_t bloom_n_blocks = is_bloom ? host_syncmers[1] : 0;
    int bloom_w = is_bloom ? (int)host_syncmers[2] : 60;
    const uint64_t *bloom_blocks = is_bloom ? (host_syncmers + 4) : NULL;

    /* Build fast 32M-bit (4 MB) L3-resident Bloom pre-filter for exact MSYNC001 sketches */
    const uint64_t BLOOM_BITS = 1ULL << 25;
    const uint64_t BLOOM_MASK = BLOOM_BITS - 1ULL;
    uint64_t *bloom = NULL;
    if (!is_bloom && host_syncmers && n_host_syncmers > 0) {
        bloom = (uint64_t *)calloc((size_t)(BLOOM_BITS >> 6), sizeof(uint64_t));
        if (!bloom) return -1;
        for (size_t i = 0; i < n_host_syncmers; ++i) {
            uint64_t h = meta_splitmix64(host_syncmers[i]);
            uint64_t b1 = h & BLOOM_MASK;
            uint64_t b2 = (h >> 28) & BLOOM_MASK;
            bloom[b1 >> 6] |= (1ULL << (b1 & 63));
            bloom[b2 >> 6] |= (1ULL << (b2 & 63));
        }
    }

    MetaFastxReader r1, r2;
    if (meta_fastx_open(&r1, r1_in) != 0) {
        free(bloom);
        return -1;
    }
    if (has_r2 && meta_fastx_open(&r2, r2_in) != 0) {
        meta_fastx_close(&r1);
        free(bloom);
        return -1;
    }

    MetaOutStream g1 = { NULL, 0, 0 };
    MetaOutStream g2 = { NULL, 0, 0 };
    if (r1_out && r1_out[0] && meta_out_open(&g1, r1_out, 0) != 0) {
        meta_fastx_close(&r1);
        if (has_r2) meta_fastx_close(&r2);
        free(bloom);
        return -1;
    }
    if (has_r2 && r2_out && r2_out[0] && meta_out_open(&g2, r2_out, 0) != 0) {
        meta_out_close(&g1);
        meta_fastx_close(&r1);
        meta_fastx_close(&r2);
        free(bloom);
        return -1;
    }

    size_t len_cap = 65536;
    size_t len_n = 0;
    uint32_t *ret_lens = (uint32_t *)malloc(len_cap * sizeof(uint32_t));
    size_t sbuf_cap = 4096;
    uint64_t *sbuf = (uint64_t *)malloc(sbuf_cap * sizeof(uint64_t));
    if (!ret_lens || !sbuf) {
        free(ret_lens);
        free(sbuf);
        meta_out_close(&g1);
        meta_out_close(&g2);
        meta_fastx_close(&r1);
        if (has_r2) meta_fastx_close(&r2);
        free(bloom);
        return -1;
    }

    MetaHostStats st;
    memset(&st, 0, sizeof(st));
    double ret_q_sum = 0.0;
    uint64_t ret_q_bases = 0;
    int loop_err = 0;

    while (1) {
        int ok1 = meta_fastx_next(&r1);
        int ok2 = has_r2 ? meta_fastx_next(&r2) : ok1;
        if (has_r2 && ok1 != ok2) {
            loop_err = 1;
            break;
        }
        if (!ok1) break;
        if (has_r2 && !meta_qnames_match(r1.name, r2.name)) {
            loop_err = 1;
            break;
        }
        st.total_reads++;
        st.total_bases += r1.seq_len + (has_r2 ? r2.seq_len : 0);

        if (min_len > 0 && (int32_t)r1.seq_len < min_len) continue;
        if (has_r2 && min_len > 0 && (int32_t)r2.seq_len < min_len) continue;

        double qsum1 = 0.0;
        for (size_t i = 0; i < r1.seq_len; ++i) {
            int q = (int)((unsigned char)r1.qual[i]) - 33;
            if (q < 0) q = 0;
            qsum1 += (double)q;
        }
        double mq1 = (r1.seq_len > 0) ? (qsum1 / (double)r1.seq_len) : 40.0;
        if (min_mean_q > 0.0 && mq1 < min_mean_q) continue;

        int is_host = 0;
        if (is_bloom) {
            size_t max_need = (r1.seq_len + (has_r2 ? r2.seq_len : 0)) / 4 + 128;
            if (max_need > sbuf_cap) {
                size_t ncap = max_need * 2;
                uint64_t *nsb = (uint64_t *)realloc(sbuf, ncap * sizeof(uint64_t));
                if (!nsb) { loop_err = 1; break; }
                sbuf = nsb;
                sbuf_cap = ncap;
            }
            size_t nm1 = meta_extract_minimizers_k31(r1.seq, r1.seq_len, bloom_w, sbuf, sbuf_cap);
            size_t nm_tot = nm1;
            if (has_r2 && nm1 < sbuf_cap) {
                nm_tot += meta_extract_minimizers_k31(r2.seq, r2.seq_len, bloom_w, sbuf + nm1, sbuf_cap - nm1);
            }
            size_t n_uniq = 0;
            if (nm_tot <= 32) {
                for (size_t i = 0; i < nm_tot; ++i) {
                    int dup = 0;
                    for (size_t j = 0; j < n_uniq; ++j) {
                        if (sbuf[j] == sbuf[i]) { dup = 1; break; }
                    }
                    if (!dup) sbuf[n_uniq++] = sbuf[i];
                }
            } else {
                qsort(sbuf, nm_tot, sizeof(uint64_t), cmp_u64_asc);
                n_uniq = 1;
                for (size_t i = 1; i < nm_tot; ++i) {
                    if (sbuf[i] != sbuf[n_uniq - 1]) sbuf[n_uniq++] = sbuf[i];
                }
            }

            if (!has_r2 && (r1.seq_len < 130 || n_uniq <= 2) && r1.seq_len >= 31) {
                /* Short SE reads (75-125 bp): test 3 lowest-hash canonical 31-mers gated on
                 * hash density < 1/48 requiring >=2 Bloom hits (<0.3% bacterial FP). */
                uint64_t k_low[3] = {0, 0, 0};
                uint64_t h_low[3] = {~0ULL, ~0ULL, ~0ULL};
                size_t n_low = extract_lowest_k31s(r1.seq, r1.seq_len, k_low, h_low, 3);
                if (min_syncmer_hits == 1 && n_low >= 1) {
                    if (meta_bloom_query_key(bloom_blocks, bloom_n_blocks, k_low[0])) is_host = 1;
                } else if (n_low >= 2) {
                    int low_hits = 0;
                    uint64_t h_cap = ~0ULL / 48ULL;
                    for (size_t z = 0; z < n_low; ++z) {
                        if (h_low[z] < h_cap && meta_bloom_query_key(bloom_blocks, bloom_n_blocks, k_low[z])) {
                            low_hits++;
                        }
                    }
                    if (low_hits >= 2) {
                        is_host = 1;
                    }
                }
            }
            if (!is_host && n_uniq > 0) {
                int req_hits = 2;
                if (min_syncmer_hits == 1) {
                    req_hits = 1;
                } else if (n_uniq <= 2) {
                    req_hits = 2;
                } else if (n_uniq <= 5) {
                    req_hits = 3;
                } else {
                    req_hits = (int)((n_uniq * 35 + 99) / 100);
                    if (req_hits < 4) req_hits = 4;
                }
                if (min_syncmer_hits > req_hits) req_hits = min_syncmer_hits;

                int host_hits = 0;
                for (size_t i = 0; i < n_uniq; ++i) {
                    if (host_hits + (int)(n_uniq - i) < req_hits) break;
                    if (meta_bloom_query_key(bloom_blocks, bloom_n_blocks, sbuf[i])) {
                        if (++host_hits >= req_hits) {
                            is_host = 1;
                            break;
                        }
                    }
                }
            }
        } else if (bloom && n_host_syncmers > 0) {
            int host_hits = 0;
            size_t max_need = (r1.seq_len + (has_r2 ? r2.seq_len : 0)) / 4 + 64;
            if (max_need > sbuf_cap) {
                size_t ncap = max_need * 2;
                uint64_t *nsb = (uint64_t *)realloc(sbuf, ncap * sizeof(uint64_t));
                if (!nsb) { loop_err = 1; break; }
                sbuf = nsb;
                sbuf_cap = ncap;
            }
            size_t ns1 = meta_extract_open_syncmers(r1.seq, r1.seq_len, 31, 15, sbuf, sbuf_cap);
            size_t ns2 = 0;
            if (has_r2 && ns1 < sbuf_cap) {
                ns2 = meta_extract_open_syncmers(r2.seq, r2.seq_len, 31, 15, sbuf + ns1, sbuf_cap - ns1);
            }
            size_t ns_tot = ns1 + ns2;
            /* Exact sorted 64-bit syncmer lookup has ~6e-10 random collision rate on 3 Gb host, so 1 exact 31-mer syncmer suffices on short SE reads */
            int eff_req = (!has_r2 && r1.seq_len <= 135 && ns_tot >= 1) ? 1 : min_syncmer_hits;
            for (size_t i = 0; i < ns_tot; ++i) {
                if (bloom_and_bsearch(bloom, BLOOM_MASK, host_syncmers, n_host_syncmers, sbuf[i])) {
                    if (++host_hits >= eff_req) break;
                }
            }
            if (ns_tot == 0 && !has_r2 && r1.seq_len >= 31 && r1.seq_len <= 135) {
                uint64_t k_low[2] = {0, 0};
                uint64_t h_low[2] = {~0ULL, ~0ULL};
                if (extract_lowest_k31s(r1.seq, r1.seq_len, k_low, h_low, 2) >= 1 &&
                    bloom_and_bsearch(bloom, BLOOM_MASK, host_syncmers, n_host_syncmers, k_low[0])) {
                    host_hits = eff_req > 0 ? eff_req : 1;
                }
            }
            if (eff_req > 0 && host_hits >= eff_req) is_host = 1;
        }
        if (is_host) {
            st.host_reads++;
            continue;
        }

        st.retained_reads++;
        st.retained_bases += r1.seq_len + (has_r2 ? r2.seq_len : 0);
        if (r1.seq_len > st.max_len) st.max_len = (uint32_t)r1.seq_len;
        ret_q_sum += qsum1;
        ret_q_bases += r1.seq_len;

        if (len_n == len_cap) {
            size_t ncap = len_cap * 2;
            uint32_t *nrl = (uint32_t *)realloc(ret_lens, ncap * sizeof(uint32_t));
            if (!nrl) { loop_err = 1; break; }
            ret_lens = nrl;
            len_cap = ncap;
        }
        ret_lens[len_n++] = (uint32_t)r1.seq_len;

        if (g1.fp && meta_out_write_fastq(&g1, r1.name, r1.seq, r1.qual) != 0) { loop_err = 1; break; }
        if (g2.fp && meta_out_write_fastq(&g2, r2.name, r2.seq, r2.qual) != 0) { loop_err = 1; break; }
    }

    int c1 = meta_out_close(&g1);
    int c2 = meta_out_close(&g2);
    int r_err = r1.io_err || (has_r2 ? r2.io_err : 0);
    meta_fastx_close(&r1);
    if (has_r2) meta_fastx_close(&r2);
    free(bloom);
    free(sbuf);

    if (loop_err || c1 != 0 || c2 != 0 || r_err) {
        free(ret_lens);
        return -1;
    }

    if (len_n > 0) {
        qsort(ret_lens, len_n, sizeof(uint32_t), cmp_u32_desc);
        uint64_t tot_r1_bp = 0;
        for (size_t i = 0; i < len_n; ++i) tot_r1_bp += ret_lens[i];
        uint64_t half = (tot_r1_bp + 1) / 2;
        uint64_t acc = 0;
        for (size_t i = 0; i < len_n; ++i) {
            acc += ret_lens[i];
            if (acc >= half) {
                st.n50_len = ret_lens[i];
                break;
            }
        }
        st.mean_len = (double)tot_r1_bp / (double)len_n;
        st.mean_phred = (ret_q_bases > 0) ? (ret_q_sum / (double)ret_q_bases) : 40.0;
    }
    free(ret_lens);
    if (out_stats) *out_stats = st;
    return 0;
}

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
) {
    if (!r1_in || !disc_r1_out || !hold_r1_out) return -1;
    if (holdout_per_mille < 1 || holdout_per_mille > 500) holdout_per_mille = 100;
    int has_r2 = (r2_in && r2_in[0] != '\0') ? 1 : 0;
    if (has_r2 && (!disc_r2_out || !hold_r2_out)) return -1;

    MetaFastxReader r1, r2;
    if (meta_fastx_open(&r1, r1_in) != 0) return -1;
    if (has_r2 && meta_fastx_open(&r2, r2_in) != 0) {
        meta_fastx_close(&r1);
        return -1;
    }

    MetaOutStream d1 = { NULL, 0, 0 }, d2 = { NULL, 0, 0 };
    MetaOutStream h1 = { NULL, 0, 0 }, h2 = { NULL, 0, 0 };
    if (meta_out_open(&d1, disc_r1_out, 0) != 0 || meta_out_open(&h1, hold_r1_out, 0) != 0) {
        meta_out_close(&d1);
        meta_out_close(&h1);
        meta_fastx_close(&r1);
        if (has_r2) meta_fastx_close(&r2);
        return -1;
    }
    if (has_r2 && (meta_out_open(&d2, disc_r2_out, 0) != 0 || meta_out_open(&h2, hold_r2_out, 0) != 0)) {
        meta_out_close(&d1);
        meta_out_close(&d2);
        meta_out_close(&h1);
        meta_out_close(&h2);
        meta_fastx_close(&r1);
        meta_fastx_close(&r2);
        return -1;
    }

    uint64_t n_disc = 0, n_hold = 0, r_idx = 0;
    int err = 0;
    while (1) {
        int ok1 = meta_fastx_next(&r1);
        int ok2 = has_r2 ? meta_fastx_next(&r2) : ok1;
        if (has_r2 && ok1 != ok2) {
            err = 1;
            break;
        }
        if (!ok1) break;
        if (has_r2 && !meta_qnames_match(r1.name, r2.name)) {
            err = 1;
            break;
        }
        uint64_t hv = meta_splitmix64(((uint64_t)seed << 32) ^ r_idx);
        r_idx++;
        int is_hold = ((int32_t)(hv % 1000ULL) < holdout_per_mille) ? 1 : 0;
        if (is_hold) {
            n_hold++;
            if (meta_out_write_fastq(&h1, r1.name, r1.seq, r1.qual) != 0) { err = 1; break; }
            if (has_r2 && meta_out_write_fastq(&h2, r2.name, r2.seq, r2.qual) != 0) { err = 1; break; }
        } else {
            n_disc++;
            if (meta_out_write_fastq(&d1, r1.name, r1.seq, r1.qual) != 0) { err = 1; break; }
            if (has_r2 && meta_out_write_fastq(&d2, r2.name, r2.seq, r2.qual) != 0) { err = 1; break; }
        }
    }

    if (meta_out_close(&d1) != 0) err = 1;
    if (meta_out_close(&h1) != 0) err = 1;
    if (has_r2) {
        if (meta_out_close(&d2) != 0) err = 1;
        if (meta_out_close(&h2) != 0) err = 1;
    }
    if (r1.io_err || (has_r2 && r2.io_err)) err = 1;
    meta_fastx_close(&r1);
    if (has_r2) meta_fastx_close(&r2);
    if (err) return -1;

    if (out_disc_reads) *out_disc_reads = n_disc;
    if (out_hold_reads) *out_hold_reads = n_hold;
    return 0;
}
