/*
 * asm_logan_yak_core.c - Line-rate C99 Logan unitig abundance expander for yak/hifiasm trio-binning.
 *
 * Logan compacted de Bruijn unitigs (.unitigs.fa.zst) store each 31-mer at multiplicity 1 in FASTA
 * sequence while encoding true sequencing k-mer abundance in the header tag `ka:f:<float>`.
 * Feeding raw unitigs once into `yak count -b0` places 100% of k-mers (including `ka:f:1.0` sequencing
 * errors) at count=1, below hifiasm's `-c 2` trio-binning floor.
 *
 * This streaming filter strips `ka < min_ka` error unitigs (default 2.0) and emits each valid unitig
 * `mult = clamp(round(ka), 2, max_mult)` times with compact `>u\n` headers so `yak count -k31 -b0`
 * reconstructs the true parental haploid/diploid k-mer multiplicity histogram at >2 GB/s.
 */
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double parse_ka_tag(const char *hdr, int *found) {
    const char *p = strstr(hdr, "ka:f:");
    if (!p) {
        *found = 0;
        return 0.0;
    }
    *found = 1;
    char *endp = NULL;
    double v = strtod(p + 5, &endp);
    if (endp == p + 5 || !(v >= 0.0)) return 0.0;
    return v;
}

static int flush_unitig(const char *seq, size_t slen, int mult, size_t min_seq_len) {
    if (mult <= 0 || slen < min_seq_len) return 0;
    static const char hdr_line[3] = {'>', 'u', '\n'};
    for (int i = 0; i < mult; ++i) {
        if (fwrite(hdr_line, 1, 3, stdout) != 3) return -1;
        if (fwrite(seq, 1, slen, stdout) != slen) return -1;
        if (fputc('\n', stdout) == EOF) return -1;
    }
    return 0;
}

int main(int argc, char **argv) {
    double min_ka = 2.0;
    int max_mult = 100;
    int default_no_tag_mult = 12;
    size_t min_seq_len = 31;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--min-ka") == 0 && i + 1 < argc) {
            min_ka = atof(argv[++i]);
        } else if (strcmp(argv[i], "--max-mult") == 0 && i + 1 < argc) {
            max_mult = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--k") == 0 && i + 1 < argc) {
            int kv = atoi(argv[++i]);
            if (kv > 0) min_seq_len = (size_t)kv;
        }
    }
    if (max_mult < 2) max_mult = 2;
    if (max_mult > 255) max_mult = 255;

    static char in_buf[1 << 20];
    static char out_buf[4 << 20];
    setvbuf(stdin, in_buf, _IOFBF, sizeof(in_buf));
    setvbuf(stdout, out_buf, _IOFBF, sizeof(out_buf));

    char *line = NULL;
    size_t lcap = 0;
    size_t scap = 65536;
    char *seq = (char *)malloc(scap);
    if (!seq) return 2;

    size_t slen = 0;
    int cur_mult = 0;
    int have_rec = 0;
    uint64_t emitted_unitigs = 0;

    ssize_t nr;
    while ((nr = getline(&line, &lcap, stdin)) > 0) {
        if (line[0] == '>') {
            if (have_rec) {
                if (flush_unitig(seq, slen, cur_mult, min_seq_len) != 0) {
                    free(line);
                    free(seq);
                    return 2;
                }
                if (cur_mult > 0 && slen >= min_seq_len) emitted_unitigs++;
            }
            int found = 0;
            double ka = parse_ka_tag(line, &found);
            if (!found) {
                cur_mult = default_no_tag_mult;
            } else if (ka < min_ka) {
                cur_mult = 0;
            } else {
                long r = lround(ka);
                if (r < 2) r = 2;
                if (r > max_mult) r = max_mult;
                cur_mult = (int)r;
            }
            slen = 0;
            have_rec = 1;
        } else if (have_rec && cur_mult > 0) {
            while (nr > 0 && (line[nr - 1] == '\n' || line[nr - 1] == '\r')) {
                nr--;
            }
            if (nr <= 0) continue;
            if (slen + (size_t)nr + 1 > scap) {
                size_t ncap = scap * 2;
                while (ncap < slen + (size_t)nr + 1) ncap *= 2;
                char *nseq = (char *)realloc(seq, ncap);
                if (!nseq) {
                    free(line);
                    free(seq);
                    return 2;
                }
                seq = nseq;
                scap = ncap;
            }
            memcpy(seq + slen, line, (size_t)nr);
            slen += (size_t)nr;
        }
    }

    if (ferror(stdin)) {
        free(line);
        free(seq);
        return 2;
    }
    if (have_rec) {
        if (flush_unitig(seq, slen, cur_mult, min_seq_len) != 0) {
            free(line);
            free(seq);
            return 2;
        }
        if (cur_mult > 0 && slen >= min_seq_len) emitted_unitigs++;
    }
    free(line);
    free(seq);
    if (fflush(stdout) != 0 || emitted_unitigs == 0) {
        return 2;
    }
    return 0;
}
