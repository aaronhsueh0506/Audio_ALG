/* The state-generation contract the samples reload their accelerator state by, for both
 * families (PCM, _freq): StreamWork.state_generation must equal the live
 * ainr_state_generation*() at the moment it is read (the seed read right after init included), and
 * the counter must move exactly where ainr.h says:
 *
 *   +1 on ainr_reset(); unchanged by the first mask_lookahead blocks after init or reset (48 kHz): they carry no job
 *   (action BYPASS, an all-zero work, generation 0) and ignore the status posted for them;
 *   +1 on a refused commit (postprocess status 0 with the heads left NaN, or one NaN/Inf element in any head);
 *   +1 on a run status that is neither STREAM_RUN_OK nor STREAM_RUN_NOT_STARTED (the device state may be dirty);
 *   unchanged on STREAM_RUN_NOT_STARTED (no run started).
 *
 * test_status_table() closes the same block with each status next to a twin that closes it with NOT_STARTED: the output
 * is the same bypass whatever the status, the heads of a failing run are never committed, and the generation steps by
 * the rule above.
 *
 * A fault that hands the sample a stale or zero generation passes every functional test, so each
 * value is compared against the live counter after it has moved off zero. */

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ainr.h"
#include "ainr_test_fixture.h"

typedef enum { FAM_PCM = 0, FAM_FREQ } Family;

typedef struct Fam {
    Family family;
    AinrCtx *pcm;
    AinrFreqCtx *freq;
    AinrConfig cfg;
    int n_bins, n;
    int16_t *pcm_in, *pcm_out;
    float *re, *im, *out_re, *out_im;
} Fam;

static const char *fam_name(Family f) { return f == FAM_PCM ? "pcm" : "freq"; }

static int fam_init(Fam *f, const ErbTables *erb) {
    StreamMemReq req;
    void *pool;
    switch (f->family) {
    case FAM_PCM:
        if (ainr_get_mem_size(&f->cfg, &req) != AINR_OK) return 1;
        pool = alloc_aligned((size_t)req.bytes, req.alignment);
        return ainr_init_t(&f->cfg, erb, pool, (size_t)req.bytes, &f->pcm) != AINR_OK || !f->pcm;
    default:
        if (ainr_get_mem_size_freq(&f->cfg, &req) != AINR_OK) return 1;
        pool = alloc_aligned((size_t)req.bytes, req.alignment);
        return ainr_init_freq_t(&f->cfg, erb, pool, (size_t)req.bytes, &f->freq) != AINR_OK || !f->freq;
    }
}

static unsigned int fam_gen(const Fam *f) {
    return f->family == FAM_PCM ? ainr_state_generation(f->pcm) : ainr_state_generation_freq(f->freq);
}

static void fam_reset(Fam *f) {
    if (f->family == FAM_PCM) ainr_reset(f->pcm);
    else ainr_reset_freq(f->freq);
}

static int fam_pre(Fam *f, int blk, StreamWork *io) {
    size_t i, cnt = (size_t)f->n * (size_t)f->n_bins;
    if (f->family == FAM_FREQ) {
        for (i = 0; i < cnt; ++i) {
            f->re[i] = 0.01f * (float)((i * 7 + (size_t)blk * 13) % 31) - 0.15f;
            f->im[i] = 0.01f * (float)((i * 5 + (size_t)blk * 3) % 29) - 0.14f;
        }
        return ainr_preprocess_freq(f->freq, f->re, f->im, f->re, f->im, io);
    }
    for (i = 0; i < (size_t)f->cfg.hop_in; ++i) f->pcm_in[i] = (int16_t)(((i * 13 + (size_t)blk * 7) % 211) - 100);
    return ainr_preprocess(f->pcm, f->pcm_in, io);
}

static int fam_post(Fam *f, int status) {
    return f->family == FAM_PCM ? ainr_postprocess(f->pcm, status, f->pcm_out)
         : ainr_postprocess_freq(f->freq, status, f->out_re, f->out_im);
}

static void fill_heads(StreamWork *io) {
    int o;
    size_t i;
    for (o = 0; o < io->output_count; ++o)
        for (i = 0; i < io->outputs[o].elements; ++i) io->outputs[o].data[i] = (o == 0 ? 0.5f : 0.01f);
}

static int is_bypass_work(const StreamWork *io) {
    return io->action == STREAM_WORK_BYPASS && io->input_count == 0 && io->output_count == 0 && io->state_generation == 0u;
}

/* `warm` = mask_lookahead of the grid (blocks after init/reset that carry no job). */
static int test_generation(Fam *f, int warm, const char *label) {
    StreamWork io;
    unsigned int g, seed;
    int blk = 0, w;

    /* The first `warm` blocks after init are BYPASS, whatever status closes them, and leave the generation at the seed. */
    seed = fam_gen(f);
    for (w = 0; w < warm; ++w) {
        REQUIRE(fam_pre(f, blk++, &io) == AINR_OK, "%s/%s: pre after init failed", label, fam_name(f->family));
        REQUIRE(is_bypass_work(&io),
                "%s/%s: block %d after init is not an all-zero BYPASS work", label, fam_name(f->family), w);
        REQUIRE(fam_post(f, w == 0 ? STREAM_RUN_FAILED : STREAM_RUN_NOT_STARTED) == AINR_OK,
                "%s/%s: BYPASS post failed", label, fam_name(f->family));
        REQUIRE(fam_gen(f) == seed,
                "%s/%s: BYPASS block %d after init: %u -> %u, want unchanged", label, fam_name(f->family), w, seed, fam_gen(f));
    }
    /* The seed a sample reads right after init is what the first block with a job reports. */
    REQUIRE(fam_pre(f, blk++, &io) == AINR_OK, "%s/%s: first pre with a job failed", label, fam_name(f->family));
    REQUIRE(io.action == STREAM_WORK_SUBMIT,
            "%s/%s: first block after the BYPASS ones is not SUBMIT", label, fam_name(f->family));
    REQUIRE(io.state_generation == seed,
            "%s/%s: first job: io %u != seed %u read after init", label, fam_name(f->family), io.state_generation, seed);
    fill_heads(&io);
    REQUIRE(fam_post(f, 0) == AINR_OK, "%s/%s: first job post failed", label, fam_name(f->family));
    REQUIRE(fam_gen(f) == seed,
            "%s/%s: first job moved the generation %u -> %u", label, fam_name(f->family), seed, fam_gen(f));

    /* Reset moves the counter off its initial value; everything below is compared against a live
     * value that is not zero. */
    g = fam_gen(f);
    fam_reset(f);
    REQUIRE(fam_gen(f) == g + 1u, "%s/%s: reset: %u -> %u, want +1", label, fam_name(f->family), g, fam_gen(f));
    REQUIRE(fam_gen(f) != 0u, "%s/%s: reset: generation still 0", label, fam_name(f->family));

    /* The first `warm` blocks after the reset are BYPASS again and leave the generation where the reset put it. */
    for (w = 0; w < warm; ++w) {
        g = fam_gen(f);
        REQUIRE(fam_pre(f, blk++, &io) == AINR_OK, "%s/%s: pre after reset failed", label, fam_name(f->family));
        REQUIRE(is_bypass_work(&io),
                "%s/%s: block %d after reset is not an all-zero BYPASS work", label, fam_name(f->family), w);
        REQUIRE(fam_post(f, w == 0 ? STREAM_RUN_FAILED : STREAM_RUN_NOT_STARTED) == AINR_OK,
                "%s/%s: BYPASS post failed", label, fam_name(f->family));
        REQUIRE(fam_gen(f) == g,
                "%s/%s: BYPASS block %d after reset: %u -> %u, want unchanged", label, fam_name(f->family), w, g, fam_gen(f));
    }

    /* Steady state: commit leaves it alone; io carries the live value. */
    g = fam_gen(f);
    REQUIRE(fam_pre(f, blk++, &io) == AINR_OK, "%s/%s: pre failed", label, fam_name(f->family));
    REQUIRE(io.state_generation == fam_gen(f) && io.state_generation == g && g != 0u,
          "%s/%s: pre: io %u, live %u, expected %u (nonzero)", label, fam_name(f->family), io.state_generation, fam_gen(f), g);
    fill_heads(&io);
    REQUIRE(fam_post(f, 0) == AINR_OK, "%s/%s: commit post failed", label, fam_name(f->family));
    REQUIRE(fam_gen(f) == g,
            "%s/%s: good commit moved the generation %u -> %u", label, fam_name(f->family), g, fam_gen(f));

    /* A run that did not start leaves it alone; a failed run moves it by one, and the next block shows it. */
    REQUIRE(fam_pre(f, blk++, &io) == AINR_OK, "%s/%s: pre failed", label, fam_name(f->family));
    REQUIRE(io.state_generation == fam_gen(f),
            "%s/%s: pre before bypass: io %u != live %u", label, fam_name(f->family), io.state_generation, fam_gen(f));
    REQUIRE(fam_post(f, STREAM_RUN_NOT_STARTED) == AINR_OK,
            "%s/%s: not-started post failed", label, fam_name(f->family));
    REQUIRE(fam_gen(f) == g,
            "%s/%s: STREAM_RUN_NOT_STARTED moved the generation %u -> %u", label, fam_name(f->family), g, fam_gen(f));
    REQUIRE(fam_pre(f, blk++, &io) == AINR_OK, "%s/%s: pre failed", label, fam_name(f->family));
    REQUIRE(fam_post(f, STREAM_RUN_FAILED) == AINR_OK, "%s/%s: failed-run post failed", label, fam_name(f->family));
    REQUIRE(fam_gen(f) == g + 1u,
            "%s/%s: STREAM_RUN_FAILED: %u -> %u, want +1", label, fam_name(f->family), g, fam_gen(f));
    g = fam_gen(f);
    REQUIRE(fam_pre(f, blk++, &io) == AINR_OK, "%s/%s: pre failed", label, fam_name(f->family));
    REQUIRE(io.state_generation == g,
            "%s/%s: pre after a failed run: io %u != live %u", label, fam_name(f->family), io.state_generation, g);
    fill_heads(&io);
    REQUIRE(fam_post(f, 0) == AINR_OK, "%s/%s: post after a failed run failed", label, fam_name(f->family));
    REQUIRE(fam_gen(f) == g, "%s/%s: a commit after a failed run moved the generation", label, fam_name(f->family));

    /* A refused commit (status 0, heads still NaN) moves it by one, and the next block shows it. */
    REQUIRE(fam_pre(f, blk++, &io) == AINR_OK, "%s/%s: pre failed", label, fam_name(f->family));
    REQUIRE(fam_post(f, 0) == AINR_OK, "%s/%s: refused-commit post failed", label, fam_name(f->family));
    REQUIRE(fam_gen(f) == g + 1u,
            "%s/%s: refused commit: %u -> %u, want +1", label, fam_name(f->family), g, fam_gen(f));
    g = fam_gen(f);
    REQUIRE(fam_pre(f, blk++, &io) == AINR_OK, "%s/%s: pre failed", label, fam_name(f->family));
    REQUIRE(io.state_generation == g,
            "%s/%s: pre after refusal: io %u != live %u", label, fam_name(f->family), io.state_generation, g);
    fill_heads(&io);
    REQUIRE(fam_post(f, 0) == AINR_OK, "%s/%s: post failed", label, fam_name(f->family));

    /* A float head from the accelerator can carry one non-finite element among finite ones: any head, either end,
     * NaN or Inf, is a refused commit. */
    {
        static const float bad_value[3] = { NAN, INFINITY, -INFINITY };
        int head, v, at;
        for (head = 0; head < io.output_count; ++head)
            for (v = 0; v < 3; ++v)
                for (at = 0; at < 2; ++at) {
                    StreamWork pw;
                    size_t idx;
                    g = fam_gen(f);
                    REQUIRE(fam_pre(f, blk++, &pw) == AINR_OK, "%s/%s: pre failed", label, fam_name(f->family));
                    fill_heads(&pw);
                    idx = at ? pw.outputs[head].elements - 1u : 0u;
                    pw.outputs[head].data[idx] = bad_value[v];
                    REQUIRE(fam_post(f, 0) == AINR_OK, "%s/%s: poisoned post failed", label, fam_name(f->family));
                    REQUIRE(fam_gen(f) == g + 1u,
                            "%s/%s: head %d element %zu = %g: generation %u -> %u, want +1", label, fam_name(f->family), head, idx,
                          (double)bad_value[v], g, fam_gen(f));
                    g = fam_gen(f);
                    REQUIRE(fam_pre(f, blk++, &pw) == AINR_OK, "%s/%s: pre failed", label, fam_name(f->family));
                    fill_heads(&pw);
                    REQUIRE(fam_post(f, 0) == AINR_OK, "%s/%s: clean post failed", label, fam_name(f->family));
                    REQUIRE(fam_gen(f) == g,
                            "%s/%s: head %d: a finite block after the refusal moved the generation", label, fam_name(f->family), head);
                }
    }
    return 0;
}

static void fill_heads_with(StreamWork *io, float mask, float other) {
    int o;
    size_t i;
    for (o = 0; o < io->output_count; ++o)
        for (i = 0; i < io->outputs[o].elements; ++i) io->outputs[o].data[i] = (o == 0 ? mask : other);
}

static int out_equal(const Fam *a, const Fam *b) {
    size_t cnt = (size_t)a->n * (size_t)a->n_bins;
    if (a->family == FAM_PCM)
        return memcmp(a->pcm_out, b->pcm_out, (size_t)a->cfg.hop_in * sizeof(int16_t)) == 0;
    return memcmp(a->out_re, b->out_re, cnt * sizeof(float)) == 0 && memcmp(a->out_im, b->out_im, cnt * sizeof(float)) == 0;
}

static unsigned int status_step(int status) { return (status == STREAM_RUN_OK || status == STREAM_RUN_NOT_STARTED) ? 0u : 1u; }

/* One status against its NOT_STARTED twin: same input, same history. A failing status is the twin's bypass output and
 * moves the generation by status_step(); status 0 commits the heads (a different output) and leaves it. */
static int test_status_one(Fam *f, Fam *twin, int warm, int status, const char *label) {
    StreamWork io, tio;
    unsigned int g, tg;
    int blk = 0, w, k;

    for (w = 0; w < warm + 2; ++w) {   /* the blocks without a job, then two committed ones */
        REQUIRE(fam_pre(f, blk, &io) == AINR_OK && fam_pre(twin, blk, &tio) == AINR_OK,
                "%s/%s: lead-in pre failed", label, fam_name(f->family));
        fill_heads(&io);
        fill_heads(&tio);
        REQUIRE(fam_post(f, 0) == AINR_OK && fam_post(twin, 0) == AINR_OK,
                "%s/%s: lead-in post failed", label, fam_name(f->family));
        ++blk;
    }
    REQUIRE(fam_gen(f) == fam_gen(twin), "%s/%s: lead-in generations differ", label, fam_name(f->family));
    g = fam_gen(f);
    tg = fam_gen(twin);
    for (k = 0; k < 3; ++k) {   /* the status block, then two more committed blocks on both */
        REQUIRE(fam_pre(f, blk, &io) == AINR_OK && fam_pre(twin, blk, &tio) == AINR_OK,
                "%s/%s: pre failed", label, fam_name(f->family));
        REQUIRE(io.state_generation == fam_gen(f) && tio.state_generation == fam_gen(twin),
                "%s/%s: io generation is not live", label, fam_name(f->family));
        if (k == 0) {
            fill_heads_with(&io, 0.9f, 0.7f);   /* a run that failed may have written anything */
            fill_heads_with(&tio, 0.2f, 0.1f);
            REQUIRE(fam_post(f, status) == AINR_OK && fam_post(twin, STREAM_RUN_NOT_STARTED) == AINR_OK,
                    "%s/%s: post failed", label, fam_name(f->family));
            REQUIRE(fam_gen(f) == g + status_step(status),
                    "%s/%s: status %d: generation %u -> %u, want +%u", label, fam_name(f->family), status, g,
                  fam_gen(f), status_step(status));
            REQUIRE(fam_gen(twin) == tg, "%s/%s: twin (NOT_STARTED) moved the generation", label, fam_name(f->family));
            REQUIRE(status == 0 ? !out_equal(f, twin) : out_equal(f, twin),
                  "%s/%s: status %d: output %s the bypass", label, fam_name(f->family), status, status == 0 ? "equals" : "differs from");
        } else {
            fill_heads(&io);
            fill_heads(&tio);
            REQUIRE(fam_post(f, 0) == AINR_OK && fam_post(twin, 0) == AINR_OK,
                    "%s/%s: follow-up post failed", label, fam_name(f->family));
            REQUIRE(fam_gen(f) == g + status_step(status),
                    "%s/%s: status %d: a later commit moved the generation", label, fam_name(f->family), status);
            if (status != 0)
                REQUIRE(out_equal(f, twin),
                        "%s/%s: status %d: block %d after the failed one differs from the twin's", label, fam_name(f->family), status, k);
        }
        ++blk;
    }
    return 0;
}

static int test_status_table(int sr, int fft, int n_erb, int n, int warm, const char *label) {
    static const int statuses[] = { STREAM_RUN_NOT_STARTED, STREAM_RUN_FAILED, 1, 5, 7, -2,
                                    STREAM_RUN_NOT_STARTED + 1, STREAM_RUN_NOT_STARTED - 1, INT_MAX, INT_MIN, 0 };
    int fi, si, rc = 0;
    int n_bins = fft / 2 + 1;
    ErbTables erb = erb_tables_synthetic(n_bins, n_erb);
    for (fi = 0; fi < 2; ++fi)
        for (si = 0; si < (int)(sizeof(statuses) / sizeof(statuses[0])); ++si) {
            Fam fs[2];
            size_t cnt = (size_t)n * (size_t)n_bins;
            int j;
            for (j = 0; j < 2; ++j) {
                memset(&fs[j], 0, sizeof(fs[j]));
                fs[j].family = (Family)fi;
                fs[j].cfg.sr = sr; fs[j].cfg.fft = fft; fs[j].cfg.hop_in = n * (fft / 2); fs[j].cfg.model_id = AINR_TEST_MODEL_ID;
                fs[j].n_bins = n_bins; fs[j].n = n;
                fs[j].pcm_in = (int16_t *)calloc((size_t)fs[j].cfg.hop_in, sizeof(int16_t));
                fs[j].pcm_out = (int16_t *)calloc((size_t)fs[j].cfg.hop_in, sizeof(int16_t));
                fs[j].re = (float *)calloc(cnt, sizeof(float)); fs[j].im = (float *)calloc(cnt, sizeof(float));
                fs[j].out_re = (float *)calloc(cnt, sizeof(float)); fs[j].out_im = (float *)calloc(cnt, sizeof(float));
                REQUIRE(!fam_init(&fs[j], &erb), "%s: init failed", label);
            }
            if (test_status_one(&fs[0], &fs[1], warm, statuses[si], label)) rc = 1;
        }
    erb_tables_free(&erb);
    if (!rc) printf("%s: run status table OK (%d statuses x 2 families)\n", label,
                    (int)(sizeof(statuses) / sizeof(statuses[0])));
    return rc;
}

static int test_state_generation(int sr, int fft, int n_erb, int n, int warm, const char *label) {
    int fi, rc = 0;
    int n_bins = fft / 2 + 1;
    ErbTables erb = erb_tables_synthetic(n_bins, n_erb);
    for (fi = 0; fi < 2; ++fi) {
        Fam f;
        size_t cnt = (size_t)n * (size_t)n_bins;
        memset(&f, 0, sizeof(f));
        f.family = (Family)fi;
        f.cfg.sr = sr; f.cfg.fft = fft; f.cfg.hop_in = n * (fft / 2); f.cfg.model_id = AINR_TEST_MODEL_ID;
        f.n_bins = n_bins; f.n = n;
        f.pcm_in = (int16_t *)calloc((size_t)f.cfg.hop_in, sizeof(int16_t));
        f.pcm_out = (int16_t *)calloc((size_t)f.cfg.hop_in, sizeof(int16_t));
        f.re = (float *)calloc(cnt, sizeof(float)); f.im = (float *)calloc(cnt, sizeof(float));
        f.out_re = (float *)calloc(cnt, sizeof(float)); f.out_im = (float *)calloc(cnt, sizeof(float));
        if (fam_init(&f, &erb)) { CHECK(0, "%s/%s: init failed", label, fam_name(f.family)); rc = 1; continue; }
        if (test_generation(&f, warm, label)) rc = 1;
        else printf("%s/%s: state generation contract OK\n", label, fam_name(f.family));
    }
    erb_tables_free(&erb);
    return rc;
}

int main(void) {
#if AINR_TEST_MODEL_ID == AINR_MODEL_ID_LITE
    g_fail += test_state_generation(48000, 1024, 32, 1, 1, "stategen[lite 48k/1024 N=1]");
    g_fail += test_status_table(48000, 1024, 32, 1, 1, "runstatus[lite 48k/1024 N=1]");
#else
    g_fail += test_state_generation(16000, 256, 24, 1, 0, "stategen[full 16k/256 N=1]");
    g_fail += test_state_generation(16000, 256, 24, 8, 0, "stategen[full 16k/256 N=8]");
    g_fail += test_state_generation(48000, 1024, 32, 1, 1, "stategen[full 48k/1024 N=1]");
    g_fail += test_status_table(16000, 256, 24, 1, 0, "runstatus[full 16k/256 N=1]");
    g_fail += test_status_table(16000, 256, 24, 8, 0, "runstatus[full 16k/256 N=8]");
    g_fail += test_status_table(48000, 1024, 32, 1, 1, "runstatus[full 48k/1024 N=1]");
#endif
    return stream_test_summary("test_ainr_state_generation", AINR_TEST_MODEL_TAG, NULL);
}
