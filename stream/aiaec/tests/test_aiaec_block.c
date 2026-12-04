/* Host coverage for aiaec_preprocess() / aiaec_postprocess() through the real public API,
 * end to end, for one model. The Makefile compiles this file once per model (-DAIAEC_TEST_MODEL_ID=..., the id the
   configs carry); the model and graph tables are test_aiaec_model_id.c, batching, latency, pool gates and the state generation
 * have their own files.
 *
 *   DeepVQE-S (N=1 at 16k/256, N=1 and N=4 at 16k/512, N=1 and N=2 at 48k/1024): the block path against the
 *     deepvqe_stream entries driven directly, bit-exact PCM and identical accelerator-side tensors.
 *   Align-ULCNet (N=1): normal, realignment-bypass and forced-failure hops against ulcnet_stream_*
 *     driven directly.
 *   Both: live work-view shapes, kind/size rejection before any state write, reset. */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aiaec_test_fixture.h"

#if MODEL_E2E
/* The block path against the deepvqe_stream entries driven directly: PCM bit for bit, and
 * the tensors the accelerator sees (element counts, input spectra) identical. The 8x
 * amplitude keeps the compare above the int16 rounding threshold, where an earlier cold-start bug
 * passed with zero mismatches. */
static int test_deepvqe_block_vs_stream(int sr, int n, int fft) {
    AiaecConfig cfg = make_cfg_sr(sr, fft, n);
    void *pool = NULL;
    AiaecCtx *ctx = make_ctx(&cfg, &pool, "block_vs_stream");
    DeepVqeGrid grid;
    DeepVqeStream *ref;
    const int hop = fft / 2, blocks = 6;
    int16_t *mic_in, *far_in, *pcm_blk, *pcm_ref;
    long long ghop = 0;
    int b, k, bad = 0;

    if (!ctx) return 1;
    if (dv_grid(sr, fft, n, &grid) != 0 || !(ref = dv_stream(&grid))) { CHECK(0, "block_vs_stream: reference stream"); return 1; }
    mic_in = calloc((size_t)hop * (size_t)n, sizeof(int16_t));
    far_in = calloc((size_t)hop * (size_t)n, sizeof(int16_t));
    pcm_blk = calloc((size_t)hop * (size_t)n, sizeof(int16_t));
    pcm_ref = calloc((size_t)hop * (size_t)n, sizeof(int16_t));

    for (b = 0; b < blocks; ++b) {
        AiaecInput input;
        StreamWork work;
        DeepVqeHopIO hio;
        int rc;

        for (k = 0; k < hop * n; ++k) {
            mic_in[k] = (int16_t)((((long long)k * 5 + ghop * 3) % 97 - 48) * 8);
            far_in[k] = (int16_t)((((long long)k * 11 + ghop * 7) % 89 - 44) * 8);
        }

        dv_input(&input, mic_in, far_in, hop * n);
        rc = aiaec_preprocess(ctx, &input, &work);
        CHECK(rc == AIAEC_OK && work.action == STREAM_WORK_SUBMIT, "N=%d fft=%d block %d: preprocess rc=%d action=%d", n, fft, b, rc, (int)work.action);
        CHECK(work.input_count == 2 && work.output_count == 1, "N=%d block %d: counts %d/%d", n, b, work.input_count, work.output_count);

        CHECK(deepvqe_stream_pre_process(ref, mic_in, far_in, &hio) == 1, "ref pre");
        CHECK(work.inputs[0].elements == hio.inputs.spectrum_ri_elements && work.inputs[1].elements == hio.inputs.spectrum_ri_elements &&
              work.outputs[0].elements == hio.outputs.taps_elements, "N=%d block %d: tensor element counts differ from deepvqe_stream", n, b);
        CHECK(memcmp(work.inputs[0].data, hio.inputs.mic, work.inputs[0].elements * sizeof(float)) == 0 &&
              memcmp(work.inputs[1].data, hio.inputs.far, work.inputs[1].elements * sizeof(float)) == 0,
              "N=%d block %d: accelerator input spectra differ from deepvqe_stream", n, b);
        CHECK(work.state_generation == hio.state_generation, "N=%d block %d: state_generation", n, b);

        fake_taps(ghop, work.outputs[0].data, work.outputs[0].elements);
        fake_taps(ghop, hio.outputs.taps, hio.outputs.taps_elements);
        CHECK(aiaec_postprocess(ctx, 0, pcm_blk) == AIAEC_OK, "N=%d block %d: postprocess", n, b);
        CHECK(deepvqe_stream_post_process(ref, 0, pcm_ref) == 1, "ref post");

        if (memcmp(pcm_ref, pcm_blk, (size_t)hop * (size_t)n * sizeof(int16_t)) != 0) {
            CHECK(0, "N=%d fft=%d block %d: block pcm_out differs from the deepvqe_stream entries driven directly", n, fft, b);
            bad = 1;
        }
        ghop += n;
    }
    printf("test_deepvqe_block_vs_stream(%d Hz fft=%d N=%d): %d blocks bit-exact vs deepvqe_stream_*\n", sr, fft, n, blocks);
    free(mic_in); free(far_in); free(pcm_blk); free(pcm_ref); free(pool);
    return bad;
}


#endif /* MODEL_E2E */

#if MODEL_HYBRID
/* Normal hops, realignment/event bypass hops and a forced inference failure, against an independent
 * UlcnetStream driven directly with ulcnet_stream_pre_process()/post_process(). */
static int test_align_block(void) {
    AiaecConfig cfg = make_cfg(256, 1);
    void *pool = NULL, *rpool = NULL;
    AiaecCtx *ctx = make_ctx(&cfg, &pool, "align");
    UlcnetGridSpec gspec;
    UlcnetGrid grid;
    UlcnetStreamConfig rcfg;
    StreamPoolDesc rreq;
    UlcnetStream *ref;
    int hop, i, bad = 0, submit_calls = 0;
    int16_t *pcm_blk, *pcm_ref;
    float *residual, *far;
    long long ghop = 0;
    /* changed, solid, force_fail (0 none, 1 a dirty status, 2 STREAM_RUN_NOT_STARTED). Hop 2 is a changed=1
     * realignment; hop 4 the first solid=1 after a false->true edge; hop 7 a normal submit hop whose inference is
     * forced to fail, hop 9 one that never started. */
    const struct { int changed, solid, force_fail; } hops[10] = {
        { 0, 0, 0 }, { 0, 0, 0 }, { 1, 0, 0 }, { 0, 0, 0 },
        { 0, 1, 0 }, { 0, 1, 0 }, { 0, 1, 0 }, { 0, 1, 1 },
        { 0, 1, 0 }, { 0, 1, 2 },
    };
    const int n_hops = 10;

    if (!ctx) return 1;
    memset(&gspec, 0, sizeof(gspec));
    gspec.sample_rate = 16000; gspec.n_fft = 256; gspec.delay_depth = 63; gspec.frames_per_call = 1;
    if (ulcnet_grid_make(&gspec, &grid) != ULCNET_GRID_OK) { CHECK(0, "align: ulcnet_grid_make"); return 1; }
    hop = grid.hop;
    memset(&rcfg, 0, sizeof(rcfg));
    rcfg.grid = grid;
    if (ulcnet_stream_get_mem_size(&rcfg, &rreq) != 0) { CHECK(0, "align: ref get_mem_size"); return 1; }
    if (posix_memalign(&rpool, (size_t)rreq.alignment, (size_t)rreq.bytes) != 0) { CHECK(0, "align: ref pool"); return 1; }
    ref = ulcnet_stream_init(&rcfg, rpool, (size_t)rreq.bytes, &rreq);
    if (!ref) { CHECK(0, "align: ref init"); return 1; }

    residual = calloc((size_t)hop, sizeof(float));
    far = calloc((size_t)hop, sizeof(float));
    pcm_blk = calloc((size_t)hop, sizeof(int16_t));
    pcm_ref = calloc((size_t)hop, sizeof(int16_t));

    for (i = 0; i < n_hops; ++i) {
        AiaecInput input;
        StreamWork work;
        AiaecAlignEvent ev;
        UlcnetStreamEvent rdelay;
        UlcnetHopIO rio;
        int rc, rrc, k, ai_rc, all_zero;
        unsigned int gen_before = aiaec_state_generation(ctx);

        for (k = 0; k < hop; ++k) {
            residual[k] = 0.001f * (float)(((long long)k * 5 + ghop * 3) % 97 - 48);
            far[k]      = 0.001f * (float)(((long long)k * 11 + ghop * 7) % 89 - 44);
        }
        ev.changed = hops[i].changed; ev.solid = hops[i].solid;
        al_input(&input, residual, far, &ev, hop, 1);

        rc = aiaec_preprocess(ctx, &input, &work);
        CHECK(rc == AIAEC_OK, "align hop %d: preprocess rc=%d", i, rc);
        rdelay.changed = ev.changed; rdelay.solid = ev.solid;
        rrc = ulcnet_stream_pre_process(ref, residual, far, &rdelay, &rio);
        CHECK(rrc == 1, "align hop %d: ref pre rc=%d", i, rrc);

        if (rio.action == STREAM_WORK_SUBMIT) {
            CHECK(work.action == STREAM_WORK_SUBMIT, "align hop %d: expected SUBMIT, got %d", i, (int)work.action);
            CHECK(work.input_count == 4 && work.output_count == 1, "align hop %d: counts %d/%d", i, work.input_count, work.output_count);
            CHECK(work.inputs[0].elements == rio.inputs.spectrum_bins_elements && work.inputs[3].elements == rio.inputs.spectrum_bins_elements &&
                  work.outputs[0].elements == rio.outputs.spectrum_ri_elements, "align hop %d: element counts", i);
            fake_mask(ghop, work.outputs[0].data, work.outputs[0].elements);
            fake_mask(ghop, rio.outputs.output, rio.outputs.spectrum_ri_elements);
            submit_calls++;
            ai_rc = hops[i].force_fail == 2 ? STREAM_RUN_NOT_STARTED : hops[i].force_fail ? 1 : STREAM_RUN_OK;
        } else {
            CHECK(work.action == STREAM_WORK_BYPASS, "align hop %d: expected BYPASS, got %d", i, (int)work.action);
            CHECK(work.input_count == 0 && work.output_count == 0 && work.state_generation == 0u, "align hop %d: bypass work not zeroed", i);
            ai_rc = 0;
        }
        CHECK(aiaec_postprocess(ctx, ai_rc, pcm_blk) == AIAEC_OK, "align hop %d: postprocess", i);
        CHECK(ulcnet_stream_post_process(ref, ai_rc, pcm_ref) == 1, "align hop %d: ref post", i);
        CHECK(aiaec_state_generation(ctx) == (unsigned int)ulcnet_stream_state_generation(ref),
              "align hop %d: generation %u, the stream driven directly has %u", i, aiaec_state_generation(ctx),
              (unsigned int)ulcnet_stream_state_generation(ref));
        if (hops[i].force_fail)
            CHECK(aiaec_state_generation(ctx) == gen_before + (hops[i].force_fail == 2 ? 0u : 1u),
                  "align hop %d: a %s status moved the generation %u -> %u", i, hops[i].force_fail == 2 ? "not-started" : "dirty",
                  gen_before, aiaec_state_generation(ctx));
        if (memcmp(pcm_blk, pcm_ref, (size_t)hop * sizeof(int16_t)) != 0) {
            CHECK(0, "align hop %d: block path differs from ulcnet_stream_* driven directly", i);
            bad = 1;
        }
        /* Fail-OPEN: a forced failure on an ordinary submit hop still passes the residual through.
         * A realignment bypass hop is not the place to assert non-silence: the reprime hop coincides
         * with the reset, so its first synthesis half is history that does not exist yet. */
        if (hops[i].force_fail) {
            all_zero = 1;
            for (k = 0; k < hop; ++k) if (pcm_blk[k] != 0) { all_zero = 0; break; }
            CHECK(!all_zero, "align hop %d: forced-failure submit hop produced silence; must fail open", i);
        }
        ghop++;
    }
    CHECK(submit_calls == 8, "align: expected 8 submits across %d hops, got %d", n_hops, submit_calls);
    printf("test_align_block: %d hops, %d submits, bit-exact vs ulcnet_stream_* (2 bypass hops, a dirty and a not-started submit)\n", n_hops, submit_calls);
    free(residual); free(far); free(pcm_blk); free(pcm_ref); free(pool); free(rpool);
    return bad;
}

#endif /* MODEL_HYBRID */

/* Fills a valid input for the model under test; samples = cfg hop_in, zeros. */
typedef struct Feed {
    int16_t mic[1024], far16[1024];
    float resid[1024], farf[1024];
    AiaecAlignEvent ev[8];
} Feed;

static void feed_input(const Feed *f, int samples, int n, AiaecInput *in) {
    memset(in, 0, sizeof(*in));
    in->samples = samples;
#if MODEL_E2E
    (void)n;
    in->kind = AIAEC_INPUT_MIC_FAR;
    in->u.mic_far.mic_in = f->mic;
    in->u.mic_far.far_in = f->far16;
#else
    in->kind = AIAEC_INPUT_RESIDUAL_FAR;
    in->u.residual_far.residual_in = f->resid;
    in->u.residual_far.far_in = f->farf;
    in->u.residual_far.events = f->ev;
    in->u.residual_far.event_count = n;
#endif
}

/* A live first block's views at 16k/256 N=1, against the exporter's literal numbers (129 bins). */
static int test_work_views(void) {
    AiaecConfig cfg = make_cfg(256, 1);
    StreamWork live;
    AiaecInput input;
    static Feed feed;
    void *pool = NULL;
    AiaecCtx *ctx = make_ctx(&cfg, &pool, "views");
    int16_t pcm[128];
    int k;

    if (!ctx) return 1;
    feed_input(&feed, 128, 1, &input);
    CHECK(aiaec_preprocess(ctx, &input, &live) == AIAEC_OK && live.action == STREAM_WORK_SUBMIT, "views: live preprocess");
    CHECK(live.input_count == (MODEL_E2E ? 2 : 4) && live.output_count == 1, "views: counts %d/%d", live.input_count, live.output_count);
    for (k = 0; k < live.input_count; ++k) {
        const unsigned c = MODEL_E2E ? 2u : 1u;
        CHECK(live.inputs[k].data != NULL && live.inputs[k].b == 1u && live.inputs[k].c == c && live.inputs[k].h == 1u &&
              live.inputs[k].w == 129u && live.inputs[k].elements == (size_t)c * 129u, "views: inputs[%d] shape", k);
    }
    CHECK(live.outputs[0].data != NULL && live.outputs[0].b == 1u && live.outputs[0].elements ==
          (MODEL_E2E ? 129u * 18u : 2u * 129u), "views: outputs[0] shape");
    CHECK(MODEL_E2E ? (live.outputs[0].c == 1u && live.outputs[0].h == 129u && live.outputs[0].w == 18u)
                     : (live.outputs[0].c == 2u && live.outputs[0].h == 1u && live.outputs[0].w == 129u),
          "views: outputs[0] axes");
    fake_head(&live, 0);
    CHECK(aiaec_postprocess(ctx, 0, pcm) == AIAEC_OK, "views: cleanup postprocess");
    printf("test_work_views: first-block views equal the exporter's shapes\n");
    free(pool);
    return 0;
}

/* Kind / size / event-count mismatches are rejected before any state write: by return code, by
 * state_generation staying put, and by a correct call on the same ctx still working. */
static int test_mismatch(void) {
    AiaecConfig cfg = make_cfg(256, 1);
    AiaecInput input;
    StreamWork work;
    static Feed feed;
    void *pool = NULL;
    AiaecCtx *ctx = make_ctx(&cfg, &pool, "mismatch");
    unsigned int gen_before, gen_reset;
    int16_t pcm[128];
    int rc;

    if (!ctx) return 1;
    gen_before = aiaec_state_generation(ctx);

    /* wrong kind: the other model's input */
    feed_input(&feed, 128, 1, &input);
    input.kind = MODEL_E2E ? AIAEC_INPUT_RESIDUAL_FAR : AIAEC_INPUT_MIC_FAR;
    rc = aiaec_preprocess(ctx, &input, &work);
    CHECK(rc == AIAEC_ERR_INPUT_KIND, "mismatch: wrong kind rc=%d", rc);
    CHECK(aiaec_state_generation(ctx) == gen_before, "mismatch: state advanced after a rejected kind");

    /* right kind, wrong sample count */
    feed_input(&feed, 64, 1, &input);
    rc = aiaec_preprocess(ctx, &input, &work);
    CHECK(rc == AIAEC_ERR_INPUT_SIZE, "mismatch: wrong samples rc=%d", rc);
    CHECK(aiaec_state_generation(ctx) == gen_before, "mismatch: state advanced after a bad sample count");

#if MODEL_HYBRID
    feed_input(&feed, 128, 0, &input);
    rc = aiaec_preprocess(ctx, &input, &work);
    CHECK(rc == AIAEC_ERR_INPUT_SIZE, "mismatch: event_count=0 rc=%d", rc);
    feed_input(&feed, 128, 2, &input);
    rc = aiaec_preprocess(ctx, &input, &work);
    CHECK(rc == AIAEC_ERR_INPUT_SIZE, "mismatch: event_count=2 rc=%d", rc);
    CHECK(aiaec_state_generation(ctx) == gen_before, "mismatch: state advanced after a bad event count");
    feed_input(&feed, 128, 1, &input);
    input.u.residual_far.events = NULL;
    rc = aiaec_preprocess(ctx, &input, &work);
    CHECK(rc == AIAEC_ERR_NULL, "mismatch: NULL events with event_count=1 rc=%d", rc);
    CHECK(aiaec_state_generation(ctx) == gen_before, "mismatch: state advanced after NULL events");
#endif

    /* NULL pieces */
    CHECK(aiaec_preprocess(NULL, &input, &work) == AIAEC_ERR_NULL, "mismatch: NULL ctx");
    CHECK(aiaec_preprocess(ctx, NULL, &work) == AIAEC_ERR_NULL, "mismatch: NULL input");
    CHECK(aiaec_postprocess(ctx, 0, pcm) == AIAEC_ERR_SEQUENCE, "mismatch: postprocess without preprocess");

    /* a correct call after every rejection; then a double preprocess is a sequence error */
    feed_input(&feed, 128, 1, &input);
    rc = aiaec_preprocess(ctx, &input, &work);
    CHECK(rc == AIAEC_OK && work.action == STREAM_WORK_SUBMIT, "mismatch: correct call after rejections rc=%d", rc);
    CHECK(aiaec_preprocess(ctx, &input, &work) == AIAEC_ERR_SEQUENCE, "mismatch: second preprocess before postprocess");
    fake_head(&work, 0);
    CHECK(aiaec_postprocess(ctx, 0, pcm) == AIAEC_OK, "mismatch: postprocess after recovery");

    /* reset: generation advances, ctx usable at once */
    gen_reset = aiaec_state_generation(ctx);
    aiaec_reset(ctx);
    CHECK(aiaec_state_generation(ctx) != gen_reset, "mismatch: reset did not advance state_generation");
    rc = aiaec_preprocess(ctx, &input, &work);
    CHECK(rc == AIAEC_OK, "mismatch: preprocess after reset rc=%d", rc);
    fake_head(&work, 0);
    CHECK(aiaec_postprocess(ctx, 0, pcm) == AIAEC_OK, "mismatch: postprocess after reset");

    printf("test_mismatch: rejections precede any state write; recovery and reset work\n");
    free(pool);
    return 0;
}

int main(void) {
#if MODEL_E2E
    g_fail += test_deepvqe_block_vs_stream(16000, 1, 256);
    g_fail += test_deepvqe_block_vs_stream(16000, 1, 512);
    g_fail += test_deepvqe_block_vs_stream(16000, 4, 512);
    g_fail += test_deepvqe_block_vs_stream(48000, 1, 1024);
    g_fail += test_deepvqe_block_vs_stream(48000, 2, 1024);
#endif
#if MODEL_HYBRID
    g_fail += test_align_block();
#endif
    g_fail += test_work_views();
    g_fail += test_mismatch();

    return stream_test_summary("test_aiaec_block", MODEL_E2E ? "deepvqe_s" : "align_ulcnet", NULL);
}
