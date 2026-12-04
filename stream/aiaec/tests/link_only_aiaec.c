/* Only includes aiaec.h and links against the already-built libaiaec.a plus the model stream
 * archives (never recompiling any core/stream source) -- confirms the shipped archive actually
 * exports the customer entry points and that both models construct from it: the end-to-end model runs a
 * 16k/256 N=1 block round trip and size-checks the 16k/512 row, the hybrid model constructs the same grid, reports
 * its graph and runs one block; AIAEC_MODEL_ID_NONE is refused. */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aiaec.h"

/* The customer header does not pull in the debug checker. */
#ifdef STREAM_COMMON_CHECK_H
#error "aiaec.h must not include stream_check.h"
#endif

static int g_status;
#define FAIL(...) do { fprintf(stderr, "link_only_aiaec: FAIL "); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); g_status = 1; } while (0)

static AiaecConfig cfg_of(int model_id, int sr, int fft, int hop_in) {
    AiaecConfig c;
    c.sr = sr; c.fft = fft; c.hop_in = hop_in; c.model_id = model_id;
    return c;
}

/* One model's 16k/256 N=1 row: graph info, both inits, one block of zeros of its kind, the _freq pool size. */
static void run_model(int model_id, const char *name) {
    AiaecConfig cfg = cfg_of(model_id, 16000, 256, 128);
    StreamMemReq req, rf;
    AiaecGraphInfo gi;
    AiaecCtx *ctx = NULL;
    AiaecFreqCtx *cf = NULL;
    void *pool = NULL, *pool_f = NULL;
    int rc;

    rc = aiaec_get_mem_size(&cfg, &req);
    if (rc != AIAEC_OK) { FAIL("%s 16kHz/256/N=1 row: rc=%d (%s)", name, rc, aiaec_status_text(rc)); return; }
    rc = aiaec_get_graph_info(&cfg, &gi);
    if (rc != AIAEC_OK || gi.frames != 1 || gi.model_id != model_id || gi.ports.signal_in_count < 1) {
        FAIL("%s row graph info rc=%d (%s)", name, rc, aiaec_status_text(rc));
        return;
    }
    if (aiaec_get_mem_size_freq(&cfg, &rf) != AIAEC_OK ||
        posix_memalign(&pool, (size_t)req.alignment, (size_t)req.bytes) != 0 || !pool ||
        posix_memalign(&pool_f, (size_t)rf.alignment, (size_t)rf.bytes) != 0 || !pool_f) {
        FAIL("%s row pool allocation", name);
        return;
    }
    rc = aiaec_init(&cfg, pool, (size_t)req.bytes, &ctx);
    if (rc != AIAEC_OK || !ctx) {
        FAIL("%s row init rc=%d (%s)", name, rc, aiaec_status_text(rc));
    } else {
        static const int16_t zeros16[128];
        static const float zeros_f[128];
        static const AiaecAlignEvent no_event[1];
        StreamWork work;
        AiaecInput in;
        int16_t out[128];
        memset(&in, 0, sizeof in);
        in.kind = gi.input_kind; in.samples = 128;
        if (gi.input_kind == AIAEC_INPUT_MIC_FAR) {
            in.u.mic_far.mic_in = zeros16; in.u.mic_far.far_in = zeros16;
        } else {
            in.u.residual_far.residual_in = zeros_f; in.u.residual_far.far_in = zeros_f;
            in.u.residual_far.events = no_event; in.u.residual_far.event_count = 1;
        }
        if (aiaec_preprocess(ctx, &in, &work) != AIAEC_OK || work.action != STREAM_WORK_SUBMIT ||
            work.input_count != gi.ports.signal_in_count || work.output_count != gi.ports.head_out_count ||
            aiaec_postprocess(ctx, 0, out) != AIAEC_OK)
            FAIL("%s row block round trip", name);
        else
            printf("link_only_aiaec: %s 16kHz/256/N=1 row constructs and runs a block (%d inputs, %d outputs)\n", name,
                   gi.ports.input_count, gi.ports.output_count);
    }
    if (aiaec_init_freq(&cfg, pool_f, (size_t)rf.bytes, &cf) != AIAEC_OK)
        FAIL("%s row _freq entries", name);
    else
        printf("link_only_aiaec: %s row _freq pool %llu bytes\n", name, (unsigned long long)rf.bytes);
    free(pool); free(pool_f);
}

int main(void) {
    AiaecConfig cfg = cfg_of(AIAEC_MODEL_ID_E2E, 16000, 512, 256);
    StreamMemReq req;
    int rc;

    rc = aiaec_get_mem_size(&cfg, &req);
    printf("link_only_aiaec: aiaec_get_mem_size(e2e 16k/512) rc=%d (%s)\n", rc, aiaec_status_text(rc));
    if (rc != AIAEC_OK) g_status = 1;

    run_model(AIAEC_MODEL_ID_E2E, "e2e");
    run_model(AIAEC_MODEL_ID_HYBRID, "hybrid");

    cfg = cfg_of(AIAEC_MODEL_ID_NONE, 16000, 256, 128);
    rc = aiaec_get_mem_size(&cfg, &req);
    if (rc != AIAEC_ERR_MODEL_ID) FAIL("model NONE must be refused with AIAEC_ERR_MODEL_ID, got %d", rc);

    printf("link_only_aiaec: %s (aiaec_* symbols link and run for both models)\n", g_status ? "FAIL" : "PASS");
    return g_status;
}
