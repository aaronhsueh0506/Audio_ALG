/* Prints, for one {sr, fft, hop_in} of the model AINR_TEST_MODEL_ID selects (full, or the lite model
 * AINR_MODEL_ID_LITE), the model's grid lookaheads, ainr_get_graph_info()'s status and the StreamWork views of the
 * first block with a job (the blocks before it, which carry no job on a grid with a mask lookahead, are closed unrun),
 * one line per fact, for the Python pins to compare against the exporter. Built by `make work-dumper`.
 *
 *   dump_work <sr> <fft> <hop_in> [family]        family 0 PCM (default), 1 _freq
 *     rc <int>                                    status of ainr_get_mem_size*() / ainr_init*() / the
 *                                                 preprocess calls (a refused config prints this line only)
 *     info queue <int>                            dfn2_prepost_latency_frames() of the grid; equal to
 *                                                 AinrGraphInfo.queue_frames when there is a graph (else exit 3)
 *     info mask_lookahead <int>                   the grid's mask_lookahead
 *     graph <int>                                 ainr_get_graph_info() status (0, or AINR_ERR_NO_GRAPH)
 *     counts inputs <int> outputs <int>           StreamWork input_count / output_count
 *     in <i> <b> <c> <h> <w> <elements>           StreamWork.inputs[i], signal inputs only
 *     out <i> <b> <c> <h> <w> <elements>          StreamWork.outputs[i], heads only
 *
 * The recurrent state is the accelerator's and is not in the work. N and hop_in are the arguments. */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ainr.h"
#include "ainr_test_fixture.h"   /* ErbTables */
#include "dfn2_grids.h"
#include "dfn2_prepost.h"

int main(int argc, char **argv) {
    AinrConfig cfg = {0};
    cfg.model_id = AINR_TEST_MODEL_ID;
    AinrGraphInfo gi;
    const DFN2GridSpec *spec;
    DFN2GridSpec gspec;
    DFN2Grid grid;
    StreamWork work;
    StreamMemReq req;
    AinrCtx *pcm = NULL;
    AinrFreqCtx *freq = NULL;
    void *pool = NULL;
    int16_t *pcm_in = NULL, *pcm_out = NULL;
    float *zeros = NULL;
    ErbTables erb = { NULL, NULL };
    int rc, i, family, n_erb, hop, bins;

    if (argc != 4 && argc != 5) return 2;
    cfg.sr = atoi(argv[1]); cfg.fft = atoi(argv[2]); cfg.hop_in = atoi(argv[3]);
    family = argc == 5 ? atoi(argv[4]) : 0;
    if (family != 0 && family != 1) return 2;

    rc = family == 0 ? ainr_get_mem_size(&cfg, &req) : ainr_get_mem_size_freq(&cfg, &req);
    if (rc == AINR_OK) {
        hop = cfg.fft / 2;
        bins = hop + 1;
        n_erb = cfg.sr == 16000 ? 24 : cfg.sr == 32000 ? 28 : 32;
        erb = erb_tables(bins, n_erb, ERB_BAND0);
        if (posix_memalign(&pool, (size_t)req.alignment, (size_t)req.bytes) != 0 || !pool) return 2;
        rc = family == 0 ? ainr_init_t(&cfg, &erb, pool, (size_t)req.bytes, &pcm)
                         : ainr_init_freq_t(&cfg, &erb, pool, (size_t)req.bytes, &freq);
    }
    if (rc == AINR_OK) {
        pcm_in = (int16_t *)calloc((size_t)cfg.hop_in, sizeof(int16_t));
        pcm_out = (int16_t *)calloc((size_t)cfg.hop_in, sizeof(int16_t));
        zeros = (float *)calloc(3u * (size_t)(cfg.hop_in / hop) * (size_t)bins, sizeof(float));   /* input, out_re, out_im */
        if (!pcm_in || !pcm_out || !zeros) return 2;
        for (i = 0; rc == AINR_OK; ++i) {   /* a block without a job is closed unrun; its status is not read */
            rc = family == 0 ? ainr_preprocess(pcm, pcm_in, &work)
                             : ainr_preprocess_freq(freq, zeros, zeros, zeros, zeros, &work);
            if (rc != AINR_OK || work.action == STREAM_WORK_SUBMIT) break;
            rc = family == 0 ? ainr_postprocess(pcm, STREAM_RUN_NOT_STARTED, pcm_out)
                             : ainr_postprocess_freq(freq, STREAM_RUN_NOT_STARTED, zeros + (size_t)(cfg.hop_in / hop) * (size_t)bins,
                                                     zeros + 2u * (size_t)(cfg.hop_in / hop) * (size_t)bins);
            if (i >= 8) rc = AINR_ERR_SEQUENCE;
        }
    }
    printf("rc %d\n", rc);
    if (rc != AINR_OK) { free(pool); free(pcm_in); free(pcm_out); free(zeros); erb_tables_free(&erb); return 0; }
    rc = 0;
    spec = dfn2_grids_find(AINR_TEST_MODEL_ID, cfg.sr, cfg.fft);
    if (spec) {
        gspec = *spec;
        gspec.frames_per_call = cfg.hop_in / (cfg.fft / 2);
    }
    if (!spec || dfn2_grid_make(&grid, &gspec) != DFN2_GRID_OK) {
        rc = 3;
    } else {
        printf("info queue %d\n", dfn2_prepost_latency_frames(&grid));
        printf("info mask_lookahead %d\n", grid.mask_lookahead);
        i = ainr_get_graph_info(&cfg, &gi);
        printf("graph %d\n", i);
        if (i == AINR_OK && gi.queue_frames != dfn2_prepost_latency_frames(&grid)) rc = 3;
    }
    if (rc == 0) {
        printf("counts inputs %d outputs %d\n", work.input_count, work.output_count);
        for (i = 0; i < work.input_count; ++i)
            printf("in %d %u %u %u %u %zu\n", i, work.inputs[i].b, work.inputs[i].c, work.inputs[i].h,
                   work.inputs[i].w, work.inputs[i].elements);
        for (i = 0; i < work.output_count; ++i)
            printf("out %d %u %u %u %u %zu\n", i, work.outputs[i].b, work.outputs[i].c, work.outputs[i].h,
                   work.outputs[i].w, work.outputs[i].elements);
    }
    free(pool); free(pcm_in); free(pcm_out); free(zeros);
    erb_tables_free(&erb);
    return rc;
}
