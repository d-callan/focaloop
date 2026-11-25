#include "meta_core.h"

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "--strain-pileup") == 0) {
        if (argc < 5) {
            fprintf(stderr, "Usage: meta_depth_stream --strain-pileup <markers.fa> <out_pile.tsv> [sam_path|-] [min_ident] [min_alen] [min_bq] [min_mapq]\n");
            return 2;
        }
        const char *marker_fa = argv[2];
        const char *out_tsv = argv[3];
        const char *sam_path = argv[4];
        double min_ident = (argc >= 6) ? atof(argv[5]) : 0.90;
        int32_t min_alen = (argc >= 7) ? atoi(argv[6]) : 40;
        int32_t min_bq = (argc >= 8) ? atoi(argv[7]) : 20;
        int32_t min_mapq = (argc >= 9) ? atoi(argv[8]) : 0;
        int rc = meta_pileup_strain_sam(marker_fa, sam_path, min_ident, min_alen, min_bq, min_mapq, out_tsv);
        if (rc != 0) {
            fprintf(stderr, "meta_depth_stream --strain-pileup: failed (rc=%d)\n", rc);
            return 1;
        }
        return 0;
    }

    if (argc < 3) {
        fprintf(stderr, "Usage: meta_depth_stream <contigs.fa> <out_depth.tsv> [sam_path|-] [min_ident] [edge_trim_bp] [min_mapq] [stats_json]\n");
        return 2;
    }
    const char *contig_fa = argv[1];
    const char *out_tsv = argv[2];
    const char *sam_path = (argc >= 4) ? argv[3] : "-";
    double min_ident = (argc >= 5) ? atof(argv[4]) : 0.97;
    int32_t edge_trim = (argc >= 6) ? atoi(argv[5]) : 75;
    int32_t min_mapq = (argc >= 7) ? atoi(argv[6]) : 0;
    const char *stats_json = (argc >= 8) ? argv[7] : NULL;

    MetaDepthStats st;
    int rc = meta_depth_from_sam(contig_fa, sam_path, min_ident, edge_trim, min_mapq, out_tsv, &st);
    if (rc != 0) {
        fprintf(stderr, "meta_depth_stream: failed (rc=%d)\n", rc);
        return 1;
    }
    if (stats_json && stats_json[0]) {
        FILE *jf = fopen(stats_json, "w");
        if (jf) {
            fprintf(jf, "{\"total_alignments\":%llu,\"accepted_alignments\":%llu,\"unmapped_alignments\":%llu,\"n_contigs\":%u}\n",
                    (unsigned long long)st.total_alignments,
                    (unsigned long long)st.accepted_alignments,
                    (unsigned long long)st.unmapped_alignments,
                    st.n_contigs);
            fclose(jf);
        }
    }
    return 0;
}
