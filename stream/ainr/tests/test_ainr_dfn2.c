/* Host-only regression suite for ainr.h/ainr.c against a stand-in accelerator: ainr_preprocess()/postprocess() versus the
 * same scenario driven through dfn2_stream_pre_process()/post_process(), plus the error paths (post-process failure,
 * sequence misuse). */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ainr.h"
#include "ainr_test_fixture.h"
#include "dfn2_stream.h"

/* ---- deterministic stand-in accelerator, same fill on both the ainr path and the reference
 * path driven directly through dfn2_stream -- the fill values themselves are arbitrary, what
 * matters is that both paths get exactly the same ones. ---- */

static int raw_fill_accel(DFN2PrepostOutputs *out) {
    size_t i;
    for (i = 0; i < out->erb_mask_elements; ++i) out->erb_mask[i] = 0.3f;
#ifndef DFN2_MASK_ONLY
    for (i = 0; i < out->coefs_elements; ++i) out->coefs[i] = 0.0f;
    for (i = 0; i < out->alpha_elements; ++i) out->alpha[i] = 0.0f;
#endif
    for (i = 0; i < out->gru_hidden_elements; ++i) out->gru_hidden_next[i] = 0.0f;
#ifndef DFN2_MASK_ONLY
    for (i = 0; i < out->df_convp_window_elements; ++i) out->df_convp_window_next[i] = 0.0f;
#endif
    return 0;
}

static void ainr_fill_accel(StreamWork *io) {
    size_t i;
    for (i = 0; i < io->outputs[0].elements; ++i) io->outputs[0].data[i] = 0.3f;    /* erb_mask */
#ifndef DFN2_MASK_ONLY
    for (i = 0; i < io->outputs[1].elements; ++i) io->outputs[1].data[i] = 0.0f;    /* coefs */
    for (i = 0; i < io->outputs[2].elements; ++i) io->outputs[2].data[i] = 0.0f;    /* alpha */
#endif
}

/* ---- the 16 kHz catalog grid spelled out independently of dfn2_grids.h, so the reference path is driven
 * through dfn2_stream_* with numbers the library did not supply. ---- */

static DFN2Grid make_grid_16k_256(int frames_per_call) {
    DFN2GridSpec spec;
    DFN2Grid grid;
    memset(&spec, 0, sizeof(spec));
    spec.sample_rate = 16000;
    spec.n_fft = 256;
    spec.n_erb = 24;
    spec.df_bins = 96;
    spec.df_order = 5;
    spec.mask_lookahead = 0;
    spec.df_lookahead = 0;
    spec.frames_per_call = frames_per_call;
    if (dfn2_grid_make(&grid, &spec) != DFN2_GRID_OK) { fprintf(stderr, "grid_make fail\n"); exit(1); }
    return grid;
}

static void run_reference_hops(DFN2Stream *s, const int16_t *pcm_in, int hops, int hop, int16_t *pcm_out) {
    int i;
    for (i = 0; i < hops; ++i) {
        DFN2HopIO io;
        int ai_rc = 0;
        if (dfn2_stream_pre_process(s, pcm_in + (size_t)i * (size_t)hop, &io) != 1) {
            fprintf(stderr, "reference pre_process fail at hop %d\n", i);
            exit(1);
        }
        if (io.action == STREAM_WORK_SUBMIT) ai_rc = raw_fill_accel(&io.outputs);
        if (dfn2_stream_post_process(s, ai_rc, pcm_out + (size_t)i * (size_t)hop) < 0) {
            fprintf(stderr, "reference post_process fail at hop %d\n", i);
            exit(1);
        }
    }
}

static int run_ainr_blocks(AinrCtx *ctx, const int16_t *pcm_in, int blocks, int hop_in, int16_t *pcm_out) {
    int i;
    for (i = 0; i < blocks; ++i) {
        StreamWork io;
        int rc = ainr_preprocess(ctx, pcm_in + (size_t)i * (size_t)hop_in, &io);
        if (rc != AINR_OK) { fprintf(stderr, "ainr_preprocess rc=%d at block %d\n", rc, i); return -1; }
        ainr_fill_accel(&io);
        rc = ainr_postprocess(ctx, 0, pcm_out + (size_t)i * (size_t)hop_in);
        if (rc != AINR_OK) { fprintf(stderr, "ainr_postprocess rc=%d at block %d\n", rc, i); return -1; }
    }
    return 0;
}

/* 1. N=1 catalog entry: ainr_* must be byte-identical to driving dfn2_stream_* directly. */
static int test_n1_matches_reference(const ErbTables *erb) {
    AinrConfig cfg = {0};
    cfg.model_id = AINR_TEST_MODEL_ID;
    StreamMemReq req;
    DFN2Grid grid = make_grid_16k_256(1);
    DFN2StreamConfig scfg;
    DFN2StreamMemReq sreq;
    void *ainr_pool, *ref_pool;
    AinrCtx *ctx;
    DFN2Stream *ref;
    int hop = grid.hop, hops = 20;
    int16_t *pcm_in, *ainr_out, *ref_out;

    cfg.sr = 16000;
    cfg.fft = 256;
    cfg.hop_in = hop;   /* N = 1 */

    if (ainr_get_mem_size(&cfg, &req) != AINR_OK) { fprintf(stderr, "ainr_get_mem_size fail\n"); return 1; }
    ainr_pool = alloc_aligned((size_t)req.bytes, req.alignment);
    ainr_init_t(&cfg, erb, ainr_pool, (size_t)req.bytes, &ctx);
    if (!ctx) { fprintf(stderr, "ainr_init fail\n"); return 1; }

    memset(&scfg, 0, sizeof(scfg));
    scfg.grid = grid;
    scfg.erb_fwd = erb->fwd;
    scfg.erb_inv = erb->inv;
    if (dfn2_stream_get_mem_size(&scfg, &sreq) != 0) { fprintf(stderr, "dfn2_stream_get_mem_size fail\n"); return 1; }
    ref_pool = alloc_aligned((size_t)sreq.bytes, sreq.alignment);
    ref = dfn2_stream_init(&scfg, ref_pool, (size_t)sreq.bytes);
    if (!ref) { fprintf(stderr, "dfn2_stream_init fail\n"); return 1; }

    pcm_in = (int16_t *)malloc((size_t)hops * (size_t)hop * sizeof(int16_t));
    ainr_out = (int16_t *)malloc((size_t)hops * (size_t)hop * sizeof(int16_t));
    ref_out = (int16_t *)malloc((size_t)hops * (size_t)hop * sizeof(int16_t));
    fill_pcm(pcm_in, hops * hop, 1);

    if (run_ainr_blocks(ctx, pcm_in, hops, hop, ainr_out) != 0) return 1;
    run_reference_hops(ref, pcm_in, hops, hop, ref_out);

    if (memcmp(ainr_out, ref_out, (size_t)hops * (size_t)hop * sizeof(int16_t)) != 0) {
        fprintf(stderr, "test_n1_matches_reference: PCM mismatch\n");
        return 1;
    }
    printf("test_n1_matches_reference: PASS\n");
    free(pcm_in); free(ainr_out); free(ref_out); free(ainr_pool); free(ref_pool);
    return 0;
}

/* 2 & 3. N=8, mask_lookahead=0, df_lookahead=0: one packet job per block, and the PCM is the N=1 stream's, hop
 * for hop with no extra delay. The reference is the same grid at N=1 driven per hop (this stand-in accelerator's
 * heads do not depend on the window, so both reach the same PCM). Two blocks, the first carrying a non-silent
 * signal and the second all zero: block 1 already carries the signal (one hop of framing delay, none for the
 * packet), and the tail of its last hop lands in block 2's first hop. */
static int test_n8_two_blocks_matches_reference(const ErbTables *erb) {
    AinrConfig cfg = {0};
    cfg.model_id = AINR_TEST_MODEL_ID;
    StreamMemReq req;
    DFN2Grid grid = make_grid_16k_256(1);
    DFN2StreamConfig scfg;
    DFN2StreamMemReq sreq;
    void *ainr_pool, *ref_pool;
    AinrCtx *ctx;
    DFN2Stream *ref;
    int hop = grid.hop, blocks = 2, hops = blocks * 8;
    int hop_in = 8 * hop;
    int16_t *pcm_in, *ainr_out, *ref_out;

    cfg.sr = 16000;
    cfg.fft = 256;
    cfg.hop_in = hop_in;   /* N = 8 */

    if (ainr_get_mem_size(&cfg, &req) != AINR_OK) { fprintf(stderr, "ainr_get_mem_size fail\n"); return 1; }
    ainr_pool = alloc_aligned((size_t)req.bytes, req.alignment);
    ainr_init_t(&cfg, erb, ainr_pool, (size_t)req.bytes, &ctx);
    if (!ctx) { fprintf(stderr, "ainr_init fail\n"); return 1; }

    memset(&scfg, 0, sizeof(scfg));
    scfg.grid = grid;
    scfg.erb_fwd = erb->fwd;
    scfg.erb_inv = erb->inv;
    if (dfn2_stream_get_mem_size(&scfg, &sreq) != 0) { fprintf(stderr, "dfn2_stream_get_mem_size fail\n"); return 1; }
    ref_pool = alloc_aligned((size_t)sreq.bytes, sreq.alignment);
    ref = dfn2_stream_init(&scfg, ref_pool, (size_t)sreq.bytes);
    if (!ref) { fprintf(stderr, "dfn2_stream_init fail\n"); return 1; }

    pcm_in = (int16_t *)malloc((size_t)hops * (size_t)hop * sizeof(int16_t));
    ainr_out = (int16_t *)malloc((size_t)hops * (size_t)hop * sizeof(int16_t));
    ref_out = (int16_t *)malloc((size_t)hops * (size_t)hop * sizeof(int16_t));
    fill_pcm(pcm_in, 8 * hop, 2);                                  /* block 1: non-silent */
    memset(pcm_in + (size_t)8 * hop, 0, (size_t)8 * hop * sizeof(int16_t));  /* block 2: silence */

    if (run_ainr_blocks(ctx, pcm_in, blocks, hop_in, ainr_out) != 0) return 1;
    run_reference_hops(ref, pcm_in, hops, hop, ref_out);

    if (memcmp(ainr_out, ref_out, (size_t)hops * (size_t)hop * sizeof(int16_t)) != 0) {
        fprintf(stderr, "test_n8_two_blocks_matches_reference: PCM differs from the N=1 stream\n");
        return 1;
    }
    {
        int16_t *block1 = ainr_out, *block2 = ainr_out + (size_t)hop_in;
        int silent1 = 1, silent2_head = 1, i;
        for (i = hop; i < hop_in; ++i) if (block1[i] != 0) { silent1 = 0; break; }
        for (i = 0; i < hop; ++i) if (block2[i] != 0) { silent2_head = 0; break; }
        if (silent1 || silent2_head) {
            fprintf(stderr, "test_n8_two_blocks_matches_reference: block 1 %s, the first hop of block 2 %s\n",
                    silent1 ? "is silent" : "carries signal", silent2_head ? "is silent" : "carries signal");
            return 1;
        }
    }
    printf("test_n8_two_blocks_matches_reference: PASS\n");
    free(pcm_in); free(ainr_out); free(ref_out); free(ainr_pool); free(ref_pool);
    return 0;
}

/* 5. A run that did not succeed (run_status != 0) still closes the block and leaves the next one
 * able to proceed normally -- ainr_postprocess's return value is a contract-success flag, not a
 * pass-through of the model's internal spectral-validity bit. A failed run moves the state
 * generation by one; STREAM_RUN_NOT_STARTED leaves it. */
static int test_postprocess_failure_recovery(const ErbTables *erb) {
    AinrConfig cfg = {0};
    cfg.model_id = AINR_TEST_MODEL_ID;
    StreamMemReq req;
    DFN2Grid grid = make_grid_16k_256(1);
    void *pool;
    AinrCtx *ctx;
    int hop = grid.hop;
    int16_t *pcm_in, *pcm_out;
    StreamWork io;
    int rc;

    cfg.sr = 16000;
    cfg.fft = 256;
    cfg.hop_in = hop;

    if (ainr_get_mem_size(&cfg, &req) != AINR_OK) { fprintf(stderr, "ainr_get_mem_size fail\n"); return 1; }
    pool = alloc_aligned((size_t)req.bytes, req.alignment);
    ainr_init_t(&cfg, erb, pool, (size_t)req.bytes, &ctx);
    if (!ctx) { fprintf(stderr, "ainr_init fail\n"); return 1; }

    pcm_in = (int16_t *)malloc((size_t)hop * sizeof(int16_t));
    pcm_out = (int16_t *)malloc((size_t)hop * sizeof(int16_t));
    fill_pcm(pcm_in, hop, 3);

    {
        unsigned int gen_before = ainr_state_generation(ctx);
        int all_zero = 1, i, pass;

        /* The ERB table is a partition of unity, so a bypassed hop is an exact pass-through and the
         * first output hop is the (zero) history half of the overlap-add; the second hop carries the
         * first one's samples. */
        for (pass = 0; pass < 2; ++pass) {
            rc = ainr_preprocess(ctx, pcm_in, &io);
            if (rc != AINR_OK) { fprintf(stderr, "test_postprocess_failure_recovery: preprocess rc=%d\n", rc); return 1; }
            ainr_fill_accel(&io);   /* the accelerator "ran" successfully, but report failure anyway */
            rc = ainr_postprocess(ctx, -1 /* simulated bind/infer/readback failure */, pcm_out);
            if (rc != AINR_OK) {
                fprintf(stderr, "test_postprocess_failure_recovery: postprocess after failure rc=%d, "
                                "expected AINR_OK (PCM still written)\n", rc);
                return 1;
            }
        }
        /* Bypass is a pass-through, not silence -- a nonzero input must come back nonzero, not a
         * zeroed block (this is what ainr.h's doc comment claims). */
        for (i = 0; i < hop; ++i) { if (pcm_out[i] != 0) { all_zero = 0; break; } }
        if (all_zero) {
            fprintf(stderr, "test_postprocess_failure_recovery: bypassed block came back all-zero "
                            "(expected pass-through, not silence)\n");
            return 1;
        }
        /* Each failed run (status -1) advanced the generation by one; the library zeroes its side and tells the
         * sample to reload the device state. */
        if (ainr_state_generation(ctx) != gen_before + 2u) {
            fprintf(stderr, "test_postprocess_failure_recovery: two failed runs moved state_generation "
                            "%u -> %u, want +2\n", gen_before, ainr_state_generation(ctx));
            return 1;
        }
        /* A run that never started touches nothing. */
        gen_before = ainr_state_generation(ctx);
        rc = ainr_preprocess(ctx, pcm_in, &io);
        if (rc != AINR_OK) { fprintf(stderr, "test_postprocess_failure_recovery: preprocess rc=%d\n", rc); return 1; }
        rc = ainr_postprocess(ctx, STREAM_RUN_NOT_STARTED, pcm_out);
        if (rc != AINR_OK || ainr_state_generation(ctx) != gen_before) {
            fprintf(stderr, "test_postprocess_failure_recovery: STREAM_RUN_NOT_STARTED rc=%d, generation %u -> %u\n",
                    rc, gen_before, ainr_state_generation(ctx));
            return 1;
        }
    }

    /* Next block must proceed normally -- nothing left stuck open. */
    rc = ainr_preprocess(ctx, pcm_in, &io);
    if (rc != AINR_OK) { fprintf(stderr, "test_postprocess_failure_recovery: next block preprocess rc=%d\n", rc); return 1; }
    ainr_fill_accel(&io);
    rc = ainr_postprocess(ctx, 0, pcm_out);
    if (rc != AINR_OK) { fprintf(stderr, "test_postprocess_failure_recovery: next block postprocess rc=%d\n", rc); return 1; }

    printf("test_postprocess_failure_recovery: PASS\n");
    free(pcm_in); free(pcm_out); free(pool);
    return 0;
}

/* 6. Sequence misuse: a second preprocess without a matching postprocess must be refused; reset
 * must clear the stuck state so a fresh block works afterwards. */
static int test_sequence_misuse_and_reset(const ErbTables *erb) {
    AinrConfig cfg = {0};
    cfg.model_id = AINR_TEST_MODEL_ID;
    StreamMemReq req;
    DFN2Grid grid = make_grid_16k_256(1);
    void *pool;
    AinrCtx *ctx;
    int hop = grid.hop;
    int16_t *pcm_in, *pcm_out;
    StreamWork io;
    int rc;

    cfg.sr = 16000;
    cfg.fft = 256;
    cfg.hop_in = hop;

    if (ainr_get_mem_size(&cfg, &req) != AINR_OK) { fprintf(stderr, "ainr_get_mem_size fail\n"); return 1; }
    pool = alloc_aligned((size_t)req.bytes, req.alignment);
    ainr_init_t(&cfg, erb, pool, (size_t)req.bytes, &ctx);
    if (!ctx) { fprintf(stderr, "ainr_init fail\n"); return 1; }

    pcm_in = (int16_t *)malloc((size_t)hop * sizeof(int16_t));
    pcm_out = (int16_t *)malloc((size_t)hop * sizeof(int16_t));
    fill_pcm(pcm_in, hop, 4);

    rc = ainr_preprocess(ctx, pcm_in, &io);
    if (rc != AINR_OK) { fprintf(stderr, "test_sequence_misuse_and_reset: first preprocess rc=%d\n", rc); return 1; }
    rc = ainr_preprocess(ctx, pcm_in, &io);   /* no matching postprocess yet -- must be refused */
    if (rc != AINR_ERR_SEQUENCE) {
        fprintf(stderr, "test_sequence_misuse_and_reset: second preprocess rc=%d, expected AINR_ERR_SEQUENCE\n", rc);
        return 1;
    }

    ainr_reset(ctx);   /* must clear the stuck "block_open" state */
    rc = ainr_preprocess(ctx, pcm_in, &io);
    if (rc != AINR_OK) { fprintf(stderr, "test_sequence_misuse_and_reset: preprocess after reset rc=%d\n", rc); return 1; }
    ainr_fill_accel(&io);
    rc = ainr_postprocess(ctx, 0, pcm_out);
    if (rc != AINR_OK) { fprintf(stderr, "test_sequence_misuse_and_reset: postprocess after reset rc=%d\n", rc); return 1; }

    printf("test_sequence_misuse_and_reset: PASS\n");
    free(pcm_in); free(pcm_out); free(pool);
    return 0;
}

int main(void) {
    DFN2Grid grid16 = make_grid_16k_256(1);
    ErbTables erb = erb_tables_synthetic(grid16.n_bins, grid16.n_erb);

    if (test_n1_matches_reference(&erb) != 0) return 1;
    if (test_n8_two_blocks_matches_reference(&erb) != 0) return 1;
    if (test_postprocess_failure_recovery(&erb) != 0) return 1;
    if (test_sequence_misuse_and_reset(&erb) != 0) return 1;

    erb_tables_free(&erb);
    printf("test_ainr_dfn2: ALL PASS\n");
    return 0;
}
