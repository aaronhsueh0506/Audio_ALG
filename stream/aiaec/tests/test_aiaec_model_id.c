/* cfg->model_id selects the model at run time in one build of the library: AIAEC_MODEL_ID_NONE and an unknown id are
 * refused by every entry of both families with AIAEC_ERR_MODEL_ID before the grid or hop_in is read (req untouched, info
 * zeroed, *ctx NULL); each model resolves the same {sr, fft, hop_in} to its own graph (the id and its input kind echoed),
 * refuses the other model's input kind, runs a block of its own, and the two pool sizes differ. The catalog sweep per
 * model is test_aiaec_catalog.c's. */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aiaec.h"

static int g_fail;
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL (line %d): ", __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); ++g_fail; } } while (0)

static AiaecConfig cfg_of(int model_id, int sr, int fft, int hop_in) {
    AiaecConfig c;
    c.sr = sr; c.fft = fft; c.hop_in = hop_in; c.model_id = model_id;
    return c;
}

/* Every entry refuses model_id with AIAEC_ERR_MODEL_ID and writes nothing, before the grid and hop_in checks. */
static void expect_model_refused(int model_id, const char *what) {
    AiaecConfig cfg = cfg_of(model_id, 16000, 256, 128);
    AiaecConfig odd = cfg_of(model_id, 16000, 256, 129);
    AiaecConfig no_grid = cfg_of(model_id, 32000, 1024, 512);
    _Alignas(16) unsigned char pool[256];
    StreamMemReq req;
    AiaecGraphInfo gi;
    AiaecCtx *ctx = (AiaecCtx *)pool;
    AiaecFreqCtx *cf = (AiaecFreqCtx *)pool;
    int rc;

    memset(&req, 0xA5, sizeof req);
    rc = aiaec_get_mem_size(&cfg, &req);
    CHECK(rc == AIAEC_ERR_MODEL_ID && req.bytes == 0xA5A5A5A5A5A5A5A5ull, "%s: get_mem_size rc=%d (%s)", what, rc, aiaec_status_text(rc));
    CHECK(aiaec_get_mem_size_freq(&cfg, &req) == AIAEC_ERR_MODEL_ID && req.bytes == 0xA5A5A5A5A5A5A5A5ull, "%s: get_mem_size_freq", what);
    memset(&gi, 0x5a, sizeof gi);
    rc = aiaec_get_graph_info(&cfg, &gi);
    CHECK(rc == AIAEC_ERR_MODEL_ID && gi.file == NULL && gi.model_id == 0 && gi.frames == 0 && gi.ports.input_count == 0,
          "%s: get_graph_info rc=%d, info not zeroed", what, rc);
    CHECK(aiaec_init(&cfg, pool, sizeof pool, &ctx) == AIAEC_ERR_MODEL_ID && ctx == NULL, "%s: init", what);
    CHECK(aiaec_init_freq(&cfg, pool, sizeof pool, &cf) == AIAEC_ERR_MODEL_ID && cf == NULL, "%s: init_freq", what);
    CHECK(aiaec_get_mem_size(&odd, &req) == AIAEC_ERR_MODEL_ID, "%s: the model is checked before hop_in", what);
    CHECK(aiaec_get_mem_size(&no_grid, &req) == AIAEC_ERR_MODEL_ID, "%s: the model is checked before the grid", what);
}

/* init of cfg into a fresh pool of exactly the reported size; *pool_out freed by the caller. */
static int init_cfg(const AiaecConfig *cfg, void **pool_out, AiaecCtx **ctx_out) {
    StreamMemReq req;
    int rc = aiaec_get_mem_size(cfg, &req);
    *pool_out = NULL;
    *ctx_out = NULL;
    if (rc != AIAEC_OK) return rc;
    if (posix_memalign(pool_out, (size_t)req.alignment, (size_t)req.bytes) != 0) return -99;
    return aiaec_init(cfg, *pool_out, (size_t)req.bytes, ctx_out);
}

/* One block of zeros of the given kind at 16k/256 N = 1 through aiaec_preprocess(). */
static int pre_zero(AiaecCtx *ctx, AiaecInputKind kind, StreamWork *work) {
    static const int16_t pcm[128];
    static const float f[128];
    static const AiaecAlignEvent ev[1];
    AiaecInput in;
    memset(&in, 0, sizeof in);
    in.kind = kind;
    in.samples = 128;
    if (kind == AIAEC_INPUT_MIC_FAR) {
        in.u.mic_far.mic_in = pcm; in.u.mic_far.far_in = pcm;
    } else {
        in.u.residual_far.residual_in = f; in.u.residual_far.far_in = f;
        in.u.residual_far.events = ev; in.u.residual_far.event_count = 1;
    }
    return aiaec_preprocess(ctx, &in, work);
}

/* model_id resolves its own graph: 16k/256 N = 1 constructs, reports the id and its kind, and takes only that kind.
 * Returns the N = 1 pool size. */
static unsigned long long check_model(int model_id, AiaecInputKind kind, const char *what) {
    AiaecConfig n1 = cfg_of(model_id, 16000, 256, 128);
    const AiaecInputKind other = kind == AIAEC_INPUT_MIC_FAR ? AIAEC_INPUT_RESIDUAL_FAR : AIAEC_INPUT_MIC_FAR;
    StreamMemReq req;
    AiaecGraphInfo gi;
    StreamWork work;
    AiaecCtx *ctx = NULL;
    void *pool = NULL;
    int16_t out[128];
    int rc;

    rc = aiaec_get_mem_size(&n1, &req);
    CHECK(rc == AIAEC_OK, "%s: N=1 get_mem_size rc=%d (%s)", what, rc, aiaec_status_text(rc));
    if (rc != AIAEC_OK) return 0;
    rc = aiaec_get_graph_info(&n1, &gi);
    CHECK(rc == AIAEC_OK && gi.model_id == model_id && gi.input_kind == kind && gi.frames == 1 && gi.file != NULL &&
          gi.ports.signal_in_count >= 2, "%s: N=1 graph info rc=%d model %d kind %d", what, rc, gi.model_id, (int)gi.input_kind);
    rc = init_cfg(&n1, &pool, &ctx);
    CHECK(rc == AIAEC_OK && ctx != NULL, "%s: N=1 init rc=%d", what, rc);
    if (ctx) {
        CHECK(pre_zero(ctx, other, &work) == AIAEC_ERR_INPUT_KIND, "%s: the other model's input kind must be refused", what);
        CHECK(pre_zero(ctx, kind, &work) == AIAEC_OK && work.action == STREAM_WORK_SUBMIT &&
              work.input_count == gi.ports.signal_in_count && work.output_count == gi.ports.head_out_count,
              "%s: a block of its own kind opens with the graph's signal and head counts", what);
        CHECK(aiaec_postprocess(ctx, 0, out) == AIAEC_OK, "%s: postprocess", what);
    }
    free(pool);
    return (unsigned long long)req.bytes;
}

int main(void) {
    unsigned long long e2e, hybrid;

    expect_model_refused(AIAEC_MODEL_ID_NONE, "model NONE");
    expect_model_refused(999, "model 999");
    expect_model_refused(-1, "model -1");
    e2e = check_model(AIAEC_MODEL_ID_E2E, AIAEC_INPUT_MIC_FAR, "e2e");
    hybrid = check_model(AIAEC_MODEL_ID_HYBRID, AIAEC_INPUT_RESIDUAL_FAR, "hybrid");
    CHECK(e2e != 0 && hybrid != 0 && e2e != hybrid, "the two models' N=1 pools must differ (%llu vs %llu)", e2e, hybrid);
    CHECK(strcmp(aiaec_status_text(AIAEC_ERR_MODEL_ID), "unknown aiaec status") != 0, "MODEL_ID has a text");

    if (g_fail) { printf("test_aiaec_model_id: FAIL\n"); return 1; }
    printf("test_aiaec_model_id: PASS (NONE/unknown refused first; e2e pool %llu, hybrid pool %llu)\n", e2e, hybrid);
    return 0;
}
