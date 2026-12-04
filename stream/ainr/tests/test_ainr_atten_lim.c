/* ainr_set_atten_lim*(): the limit reaches the enhance stage (a fully suppressing mask leaves more
 * energy under a 20 dB limit than with the limit disabled), the value survives ainr_reset(), and the
 * two families refuse NULL, NaN/Inf and a call with a block open. */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ainr.h"
#include "ainr_test_fixture.h"

/* Energy of `blocks` PCM blocks through a fully suppressing mask (every head zero). */
static double run_energy(AinrCtx *ctx, int hop_in, int blocks) {
    int16_t *in = (int16_t *)calloc((size_t)hop_in, sizeof(int16_t));
    int16_t *out = (int16_t *)calloc((size_t)hop_in, sizeof(int16_t));
    double e = 0.0;
    int b, i, o;
    size_t k;
    for (b = 0; b < blocks; ++b) {
        StreamWork io;
        for (i = 0; i < hop_in; ++i) in[i] = (int16_t)((((i * 37 + b * 11) % 201) - 100) * 40);
        if (ainr_preprocess(ctx, in, &io) != AINR_OK) exit(1);
        for (o = 0; o < io.output_count; ++o)
            for (k = 0; k < io.outputs[o].elements; ++k) io.outputs[o].data[k] = 0.0f;
        if (ainr_postprocess(ctx, 0, out) != AINR_OK) exit(1);
        for (i = 0; i < hop_in; ++i) e += (double)out[i] * (double)out[i];
    }
    free(in); free(out);
    return e;
}

static AinrCtx *make_pcm(const AinrConfig *cfg, const ErbTables *erb) {
    StreamMemReq req;
    if (ainr_get_mem_size(cfg, &req) != AINR_OK) return NULL;
    AinrCtx *ctx = NULL;
    if (ainr_init_t(cfg, erb, alloc_aligned((size_t)req.bytes, req.alignment), (size_t)req.bytes, &ctx) != AINR_OK)
        return NULL;
    return ctx;
}

static int test_atten_lim(int sr, int fft, int n_erb, int n, const char *label) {
    AinrConfig cfg = {0};
    StreamMemReq req;
    AinrCtx *ctx;
    AinrFreqCtx *fq;
    StreamWork io;
    int16_t *buf;
    double e_off, e_lim, e_lim2;
    int n_bins = fft / 2 + 1;
    float *z;
    const int blocks = 24;

    ErbTables erb = erb_tables_synthetic(n_bins, n_erb);
    memset(&cfg, 0, sizeof(cfg));
    cfg.sr = sr; cfg.fft = fft; cfg.hop_in = n * (fft / 2); cfg.model_id = AINR_TEST_MODEL_ID;

    /* Behaviour: default (disabled) vs 20 dB, same input; the value survives a reset. */
    ctx = make_pcm(&cfg, &erb);
    REQUIRE(ctx, "%s: init failed", label);
    e_off = run_energy(ctx, cfg.hop_in, blocks);
    ainr_reset(ctx);
    REQUIRE(ainr_set_atten_lim(ctx, 20.0f) == AINR_OK, "%s: set 20 dB refused", label);
    e_lim = run_energy(ctx, cfg.hop_in, blocks);
    ainr_reset(ctx);
    e_lim2 = run_energy(ctx, cfg.hop_in, blocks);
    REQUIRE(e_lim > 4.0 * e_off + 1.0, "%s: 20 dB limit left %.3g vs %.3g with it disabled", label, e_lim, e_off);
    REQUIRE(e_lim2 == e_lim, "%s: value lost across reset: %.6g vs %.6g", label, e_lim2, e_lim);
    ainr_reset(ctx);
    REQUIRE(ainr_set_atten_lim(ctx, 0.0f) == AINR_OK, "%s: set 0 dB refused", label);
    REQUIRE(run_energy(ctx, cfg.hop_in, blocks) == e_off, "%s: 0 dB does not restore the disabled output", label);

    /* Refusals: NaN/Inf, a block open, NULL. A refused call changes nothing. */
    REQUIRE(ainr_set_atten_lim(ctx, NAN) == AINR_ERR_NONFINITE_INPUT, "%s: NaN not refused", label);
    REQUIRE(ainr_set_atten_lim(ctx, INFINITY) == AINR_ERR_NONFINITE_INPUT, "%s: Inf not refused", label);
    REQUIRE(ainr_set_atten_lim(NULL, 6.0f) == AINR_ERR_NULL, "%s: NULL ctx not refused", label);
    buf = (int16_t *)calloc((size_t)cfg.hop_in, sizeof(int16_t));
    REQUIRE(ainr_preprocess(ctx, buf, &io) == AINR_OK, "%s: pre failed", label);
    REQUIRE(ainr_set_atten_lim(ctx, 6.0f) == AINR_ERR_SEQUENCE, "%s: open block not refused", label);
    REQUIRE(ainr_postprocess(ctx, -1, buf) == AINR_OK, "%s: post failed", label);
    REQUIRE(ainr_set_atten_lim(ctx, 6.0f) == AINR_OK, "%s: set after post refused", label);
    free(buf);

    /* Same refusals on the _freq family. */
    REQUIRE(ainr_get_mem_size_freq(&cfg, &req) == AINR_OK, "%s: freq size", label);
    fq = NULL;
    if (ainr_init_freq_t(&cfg, &erb, alloc_aligned((size_t)req.bytes, req.alignment), (size_t)req.bytes, &fq) != AINR_OK) fq = NULL;
    REQUIRE(fq, "%s: freq init failed", label);
    z = (float *)calloc((size_t)n * (size_t)n_bins * 4u, sizeof(float));
    buf = (int16_t *)calloc((size_t)cfg.hop_in, sizeof(int16_t));
    REQUIRE(ainr_set_atten_lim_freq(fq, 12.0f) == AINR_OK, "%s: freq set refused", label);
    REQUIRE(ainr_set_atten_lim_freq(fq, NAN) == AINR_ERR_NONFINITE_INPUT, "%s: freq NaN not refused", label);
    REQUIRE(ainr_set_atten_lim_freq(NULL, 1.0f) == AINR_ERR_NULL, "%s: freq NULL not refused", label);
    REQUIRE(ainr_preprocess_freq(fq, z, z + (size_t)n * (size_t)n_bins, z, z + (size_t)n * (size_t)n_bins, &io) == AINR_OK, "%s: freq pre failed", label);
    REQUIRE(ainr_set_atten_lim_freq(fq, 6.0f) == AINR_ERR_SEQUENCE, "%s: freq open block not refused", label);
    REQUIRE(ainr_postprocess_freq(fq, -1, z + (size_t)n * (size_t)n_bins * 2u, z + (size_t)n * (size_t)n_bins * 3u) == AINR_OK, "%s: freq post failed", label);
    free(z); free(buf);
    erb_tables_free(&erb);
    printf("%s: atten-lim setter OK (limit energy %.3g vs %.3g disabled)\n", label, e_lim, e_off);
    return 0;
}

int main(void) {
#if AINR_TEST_MODEL_ID == AINR_MODEL_ID_LITE
    g_fail += test_atten_lim(48000, 1024, 32, 1, "attenlim[lite 48k/1024 N=1]");
#else
    g_fail += test_atten_lim(16000, 256, 24, 1, "attenlim[full 16k/256 N=1]");
    g_fail += test_atten_lim(16000, 256, 24, 8, "attenlim[full 16k/256 N=8]");
    g_fail += test_atten_lim(48000, 1024, 32, 1, "attenlim[full 48k/1024 N=1]");
#endif
    return stream_test_summary("test_ainr_atten_lim", AINR_TEST_MODEL_TAG, NULL);
}
