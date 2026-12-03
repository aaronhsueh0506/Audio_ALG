/* An external consumer of the one prebuilt libdfn2_stream.a (Makefile's test-both-models): it sees only dfn2_stream.h and
 * the archive, never this SDK's own .c files, and runs the full model and the mask-only one (DFN2GridSpec.mask_only) from
 * the same archive in one program, a few hops of real audio each: one set of entries, the model a run-time field. */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dfn2_stream.h"
#include "erb_fixture.h"

static float *alloc_filled(size_t n, float fill) {
    float *p = (float *)malloc(n * sizeof(float));
    size_t i;
    if (!p) { fprintf(stderr, "malloc fail\n"); exit(1); }
    for (i = 0; i < n; ++i) p[i] = fill;
    return p;
}

static int fake_accelerator(DFN2PrepostOutputs *out) {
    size_t i;
    for (i = 0; i < out->erb_mask_elements; ++i) out->erb_mask[i] = 0.3f;
    for (i = 0; i < out->coefs_elements; ++i) out->coefs[i] = 0.0f;
    for (i = 0; i < out->alpha_elements; ++i) out->alpha[i] = 0.0f;
    for (i = 0; i < out->gru_hidden_elements; ++i) out->gru_hidden_next[i] = 0.0f;
    for (i = 0; i < out->df_convp_window_elements; ++i) out->df_convp_window_next[i] = 0.0f;
    return 0;
}

/* The 48 kHz / 1024 grid of model `mask_only`, a few hops through the archive; 0 when every call succeeded and every job
 * carried that model's heads (a deep filter for the full model, none for the mask-only one). */
static int run_model(int mask_only) {
    DFN2GridSpec spec;
    DFN2Grid grid;
    DFN2StreamConfig cfg;
    DFN2StreamMemReq req;
    DFN2Stream *s;
    void *pool = NULL;
    float *erb_fwd, *erb_inv;
    int16_t *pcm_in, *pcm_out;
    int hop, hops, i, k, jobs = 0, bad_heads = 0;
    const char *name = mask_only ? "mask_only" : "full";

    memset(&spec, 0, sizeof(spec));
    spec.sample_rate = 48000;
    spec.n_fft = 1024;
    spec.n_erb = 32;
    spec.df_bins = 96;
    spec.mask_lookahead = 1;
    spec.mask_only = mask_only;
    spec.df_order = mask_only ? 0 : 5;
    spec.df_lookahead = mask_only ? 0 : 1;
    spec.frames_per_call = 1;
    if (dfn2_grid_make(&grid, &spec) != DFN2_GRID_OK) { fprintf(stderr, "%s: grid_make fail\n", name); return 1; }
    if (grid.mask_only != mask_only) { fprintf(stderr, "%s: grid.mask_only %d\n", name, grid.mask_only); return 1; }

    erb_fwd = alloc_filled((size_t)grid.n_bins * (size_t)grid.n_erb, 1.0f / (float)grid.n_erb);
    erb_inv = alloc_filled((size_t)grid.n_erb * (size_t)grid.n_bins, 0.0f);
    erb_fixture_unit_inv(erb_inv, grid.n_bins, grid.n_erb);

    memset(&cfg, 0, sizeof(cfg));
    cfg.grid = grid;
    cfg.erb_fwd = erb_fwd;
    cfg.erb_inv = erb_inv;
    if (dfn2_stream_get_mem_size(&cfg, &req) != 0) { fprintf(stderr, "%s: get_mem_size fail\n", name); return 1; }
    if (posix_memalign(&pool, (size_t)req.alignment, (size_t)req.bytes) != 0 || !pool) {
        fprintf(stderr, "%s: pool alloc fail\n", name);
        return 1;
    }
    s = dfn2_stream_init_ex(&cfg, pool, (size_t)req.bytes, &req);
    if (!s) { fprintf(stderr, "%s: init_ex fail\n", name); return 1; }

    hop = dfn2_stream_hop_size(s);
    hops = grid.mask_lookahead + grid.df_lookahead + 4;
    pcm_in = (int16_t *)calloc((size_t)hop, sizeof(int16_t));
    pcm_out = (int16_t *)calloc((size_t)hop, sizeof(int16_t));
    if (!pcm_in || !pcm_out) { fprintf(stderr, "%s: calloc fail\n", name); return 1; }
    for (i = 0; i < hops; ++i) {
        DFN2HopIO io;
        int ai_rc = 0;
        for (k = 0; k < hop; ++k) pcm_in[k] = (int16_t)((k * 11 + i * 7) % 151 - 75);
        if (dfn2_stream_pre_process(s, pcm_in, &io) != 1) { fprintf(stderr, "%s: pre fail (hop %d)\n", name, i); return 1; }
        if (io.action == STREAM_WORK_SUBMIT) {
            ++jobs;
            bad_heads += (io.outputs.coefs_elements == 0) != (mask_only != 0);
            ai_rc = fake_accelerator(&io.outputs);
        }
        if (dfn2_stream_post_process(s, ai_rc, pcm_out) < 0) { fprintf(stderr, "%s: post fail (hop %d)\n", name, i); return 1; }
    }
    if (jobs == 0 || bad_heads) {
        fprintf(stderr, "%s: %d jobs, %d with the other model's heads\n", name, jobs, bad_heads);
        return 1;
    }
    printf("models_consumer (%s): ran %d hops, %d jobs, layout %u, generation=%u\n", name, hops, jobs,
           dfn2_model_io_layout_version(&grid), dfn2_stream_state_generation(s));

    free(pcm_in); free(pcm_out); free(erb_fwd); free(erb_inv); free(pool);
    return 0;
}

int main(void) {
    if (run_model(0) || run_model(1)) return 1;
    printf("models_consumer: PASS (both models from one archive)\n");
    return 0;
}
