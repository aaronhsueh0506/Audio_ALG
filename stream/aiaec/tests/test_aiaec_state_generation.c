/* The state generation through the block entries, for one model (-DAIAEC_TEST_MODEL_ID): 1 after init and 0 for a NULL
 * ctx, one step per reset, and what every run status does to it. DeepVQE-S: a failed batch is silent after its first hop,
 * its neighbours are the delayed mic, a dirty status or a refused commit advances the generation once and a run that
 * never started leaves it. Align-ULCNet: the run status of a bypass hop is not read. */

#include "aiaec_test_fixture.h"

#if MODEL_E2E
/* The non-finite tap FAIL_NONFINITE plants: NaN a third of the way in; test_fail_closed also plants +Inf first and
 * -Inf last. */
static float g_poison_value = NAN;

static int g_poison_at = 1;   /* 0 first element, 1 a third of the way in, 2 last element */

typedef enum FailKind {
    FAIL_STATUS = 0,       /* the run reports a dirty status (1) and its taps are valid and finite: generation +1 */
    FAIL_NONFINITE = 1,    /* status OK, the taps are not finite (the library refuses the commit): generation +1 */
    FAIL_BOTH = 2,         /* both: generation +1, once */
    FAIL_NOT_STARTED = 3   /* STREAM_RUN_NOT_STARTED, valid taps: bypassed, generation unchanged */
} FailKind;

static int all_zero16(const int16_t *x, size_t n) {
    size_t i;
    for (i = 0; i < n; ++i) if (x[i] != 0) return 0;
    return 1;
}

static long long energy16(const int16_t *x, size_t n) {
    long long e = 0;
    size_t i;
    for (i = 0; i < n; ++i) e += (long long)x[i] * x[i];
    return e;
}

/* A failed block contributes silence, never the mic: with an identity accelerator every hop returns the input of the hop
 * before it (the one hop of framing delay), except the samples the failed job owns. The failed job's N frames are zero
 * spectra; in the PCM family that is the failing block itself: its first hop (half of it still the previous frame's
 * overlap) and then N - 1 hops that are exactly zero; the next block's first hop is again half. Everything else is the
 * delayed mic. The failure is made unmistakable: valid finite taps with a dirty status (the library must act on
 * the status), non-finite taps with status OK (the library must refuse them), both, and a run that never started
 * (the same silent batch, but the state generation must not move). */
static int test_fail_closed_one(FailKind kind) {
    enum { N = 4, HOP = 256, BS = N * HOP, BLOCKS = 6, FAILED = 2 };
    AiaecConfig cfg = make_cfg(2 * HOP, N);
    void *pool = NULL;
    AiaecCtx *ctx = make_ctx(&cfg, &pool, "fail_closed");
    int16_t *mic_in, *far_zero, *pcm_out;
    unsigned int gen_seen[BLOCKS];
    int b, k, h, bad = g_fail;

    if (!ctx) return 1;
    mic_in = calloc((size_t)BS * BLOCKS, sizeof(int16_t));
    far_zero = calloc((size_t)BS, sizeof(int16_t));
    pcm_out = calloc((size_t)BS * BLOCKS, sizeof(int16_t));
    for (k = 0; k < BS * BLOCKS; ++k) mic_in[k] = (int16_t)(((k * 977) % 20001) - 10000);
    for (b = 0; b < BLOCKS; ++b) {
        AiaecInput input;
        StreamWork work;
        const int fail = b == FAILED;
        dv_input(&input, mic_in + (size_t)b * BS, far_zero, BS);
        CHECK(aiaec_preprocess(ctx, &input, &work) == AIAEC_OK && work.action == STREAM_WORK_SUBMIT, "fail_closed block %d: preprocess", b);
        gen_seen[b] = work.state_generation;
        CHECK(work.state_generation == aiaec_state_generation(ctx), "fail_closed block %d: work generation %u, live %u", b,
              work.state_generation, aiaec_state_generation(ctx));
        fill_identity_taps((float *)work.outputs[0].data, work.outputs[0].elements, N);
        if (fail && kind != FAIL_STATUS && kind != FAIL_NOT_STARTED) {
            const size_t n_el = work.outputs[0].elements;
            ((float *)work.outputs[0].data)[g_poison_at == 0 ? 0u : g_poison_at == 2 ? n_el - 1u : n_el / 3u] = g_poison_value;
        }
        {
            const int status = !fail ? STREAM_RUN_OK : kind == FAIL_NOT_STARTED ? STREAM_RUN_NOT_STARTED
                             : kind == FAIL_NONFINITE ? STREAM_RUN_OK : 1;
            CHECK(aiaec_postprocess(ctx, status, pcm_out + (size_t)b * BS) == AIAEC_OK, "fail_closed block %d: postprocess", b);
        }
    }
    for (b = 1; b < BLOCKS; ++b) {
        const int16_t *out = pcm_out + (size_t)b * BS, *want = mic_in + (size_t)b * BS - HOP;
        for (h = 0; h < N; ++h) {
            const int16_t *o = out + (size_t)h * HOP, *w = want + (size_t)h * HOP;
            if (b == FAILED && h == 0) {
                CHECK(!pcm16_close(o, w, HOP) && energy16(o, HOP) > 0, "fail_closed(%d) block %d hop %d: the failing hop is %s", (int)kind, b, h,
                      energy16(o, HOP) > 0 ? "the delayed mic" : "silent (it keeps the previous frame's overlap)");
            } else if (b == FAILED && h > 0) {
                CHECK(all_zero16(o, HOP), "fail_closed(%d) block %d hop %d: not exactly zero (a failed batch must be silent, not the mic)", (int)kind, b, h);
            } else if (b == FAILED + 1 && h == 0) {
                CHECK(!pcm16_close(o, w, HOP) && energy16(o, HOP) > 0, "fail_closed(%d) block %d hop %d: the recovery hop is %s", (int)kind, b, h,
                      energy16(o, HOP) > 0 ? "the delayed mic" : "silent");
            } else {
                CHECK(pcm16_close(o, w, HOP), "fail_closed(%d) block %d hop %d: not the delayed mic", (int)kind, b, h);
            }
        }
    }
    /* a dirty status or a refused commit advances the generation by one (a status and a refused commit together count
     * once), and the next block carries the new value; a run that never started leaves it alone */
    CHECK(gen_seen[FAILED + 1] == gen_seen[FAILED] + (kind == FAIL_NOT_STARTED ? 0u : 1u) && gen_seen[FAILED + 2] == gen_seen[FAILED + 1] &&
          gen_seen[FAILED] == gen_seen[FAILED - 1],
          "fail_closed(%d): generation %u -> %u -> %u around the failed job", (int)kind, gen_seen[FAILED], gen_seen[FAILED + 1], gen_seen[FAILED + 2]);
    {   /* a reset advances the generation and the next SUBMIT block carries it */
        AiaecInput input;
        StreamWork work;
        const unsigned int before = aiaec_state_generation(ctx);
        aiaec_reset(ctx);
        dv_input(&input, mic_in, far_zero, BS);
        CHECK(aiaec_preprocess(ctx, &input, &work) == AIAEC_OK && work.state_generation == aiaec_state_generation(ctx) &&
              work.state_generation != before && work.state_generation != 0u, "fail_closed(%d): after reset work generation %u, live %u, before %u",
              (int)kind, work.state_generation, aiaec_state_generation(ctx), before);
        fill_identity_taps((float *)work.outputs[0].data, work.outputs[0].elements, N);
        CHECK(aiaec_postprocess(ctx, 0, pcm_out) == AIAEC_OK, "fail_closed: postprocess after reset");
    }
    printf("test_fail_closed(%s): failed batch silent after its first hop, neighbours are the delayed mic, generation tracked\n",
           kind == FAIL_STATUS ? "dirty status" : kind == FAIL_NONFINITE ? "non-finite taps" : kind == FAIL_BOTH ? "both"
                                                                                               : "not started");
    free(mic_in); free(far_zero); free(pcm_out); free(pool);
    return g_fail != bad;
}

static int test_fail_closed(void) {
    int rc = test_fail_closed_one(FAIL_STATUS) | test_fail_closed_one(FAIL_NONFINITE) | test_fail_closed_one(FAIL_BOTH) |
             test_fail_closed_one(FAIL_NOT_STARTED);
    g_poison_value = INFINITY; g_poison_at = 0;
    rc |= test_fail_closed_one(FAIL_NONFINITE);
    g_poison_value = -INFINITY; g_poison_at = 2;
    rc |= test_fail_closed_one(FAIL_NONFINITE);
    g_poison_value = NAN; g_poison_at = 1;
    return rc;
}

#endif

#if MODEL_HYBRID
/* The run status must be truly ignored on a bypass hop, not just conventionally 0: two contexts get
 * the same hops; at the bypass hop one is closed with 0 and one with garbage. */
static int test_bypass_ignores_run_status(void) {
    AiaecConfig cfg = make_cfg(256, 1);
    void *pool_a = NULL, *pool_b = NULL;
    AiaecCtx *ctx_a = make_ctx(&cfg, &pool_a, "bypass_a"), *ctx_b = make_ctx(&cfg, &pool_b, "bypass_b");
    int hop = 128, i, bad = 0;
    int16_t pcm_a[128], pcm_b[128];
    float residual[128], far[128];
    const struct { int changed, solid; } hops[2] = { { 0, 0 }, { 1, 0 } };

    if (!ctx_a || !ctx_b) return 1;
    for (i = 0; i < hop; ++i) {
        residual[i] = 0.001f * (float)((i * 5) % 97 - 48);
        far[i]      = 0.001f * (float)((i * 11) % 89 - 44);
    }
    for (i = 0; i < 2; ++i) {
        AiaecInput input;
        StreamWork wa, wb;
        AiaecAlignEvent ev;
        int rc_a, rc_b, ai_a = 0, ai_b = 0;

        ev.changed = hops[i].changed; ev.solid = hops[i].solid;
        al_input(&input, residual, far, &ev, hop, 1);
        rc_a = aiaec_preprocess(ctx_a, &input, &wa);
        rc_b = aiaec_preprocess(ctx_b, &input, &wb);
        CHECK(rc_a == AIAEC_OK && rc_b == AIAEC_OK && wa.action == wb.action, "bypass hop %d: preprocess", i);
        if (i == 1) {
            CHECK(wa.action == STREAM_WORK_BYPASS, "bypass: hop 1 was not flagged BYPASS (test setup is wrong)");
            ai_b = 0xBAD1;
        } else {
            fake_mask(i, wa.outputs[0].data, wa.outputs[0].elements);
            fake_mask(i, wb.outputs[0].data, wb.outputs[0].elements);
        }
        CHECK(aiaec_postprocess(ctx_a, ai_a, pcm_a) == AIAEC_OK, "bypass hop %d: post a", i);
        CHECK(aiaec_postprocess(ctx_b, ai_b, pcm_b) == AIAEC_OK, "bypass hop %d: post b", i);
        if (memcmp(pcm_a, pcm_b, sizeof(pcm_a)) != 0) { CHECK(0, "bypass hop %d: the run status leaked into a bypass hop", i); bad = 1; }
        CHECK(aiaec_state_generation(ctx_a) == aiaec_state_generation(ctx_b), "bypass hop %d: a garbage status moved the generation (%u vs %u)",
              i, aiaec_state_generation(ctx_a), aiaec_state_generation(ctx_b));
    }
    printf("test_bypass_ignores_run_status: bypass hop identical with run status 0 and 0xBAD1\n");
    free(pool_a); free(pool_b);
    return bad;
}

#endif

/* Init starts every family at generation 1, reset steps it once, a NULL ctx has 0. */
static int test_generation_start(void) {
    AiaecConfig cfg = make_cfg(256, 1);
    Pair t;
    unsigned int g;

    if (pair_make(&t, &cfg) != 0) return 1;
    CHECK(aiaec_state_generation(t.blk) == 1u && aiaec_state_generation_freq(t.freq) == 1u,
          "generation: init gives %u / %u, expected 1 / 1", aiaec_state_generation(t.blk), aiaec_state_generation_freq(t.freq));
    CHECK(aiaec_state_generation(NULL) == 0u && aiaec_state_generation_freq(NULL) == 0u, "generation: a NULL ctx has 0");
    g = aiaec_state_generation(t.blk);
    aiaec_reset(t.blk);
    CHECK(aiaec_state_generation(t.blk) == g + 1u, "generation: reset must step the PCM family once");
    g = aiaec_state_generation_freq(t.freq);
    aiaec_reset_freq(t.freq);
    CHECK(aiaec_state_generation_freq(t.freq) == g + 1u, "generation: reset must step the _freq family once");
    pair_free(&t);
    return 0;
}

int main(void) {
    g_fail += test_generation_start();
#if MODEL_E2E
    g_fail += test_fail_closed();
#else
    g_fail += test_bypass_ignores_run_status();
#endif
    return stream_test_summary("test_aiaec_state_generation", MODEL_E2E ? "deepvqe_s" : "align_ulcnet", NULL);
}
