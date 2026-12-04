/* The model id and its tables through the public API, per model (-DAIAEC_TEST_MODEL_ID, the id its configs carry).
 * cfg->model_id selects the model at run time in one build of the library: 0 and an unknown id are refused by every
 * entry of both families with AIAEC_ERR_MODEL_ID before the grid or hop_in is read (req untouched, info zeroed, *ctx
 * NULL); each model resolves the same {sr, fft, hop_in} to its own graph (the id and its input kind echoed), refuses the
 * other model's input kind, runs a block of its own, and the two pool sizes differ. The grid table of the model under test:
 * the five delivered grid/N rows construct and have a graph row; a bad grid, hop_in, N = 65 or an N in 1..64 without a
 * graph is refused by every entry with its status in that order. Row-by-row work views against the graph rows:
 * test_aiaec_graph_io.c. */

#include "aiaec_test_fixture.h"

static AiaecConfig cfg_of(int model_id, int sr, int fft, int hop_in) {
    AiaecConfig c;
    memset(&c, 0, sizeof c);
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
    CHECK(rc == AIAEC_ERR_MODEL_ID && gi.model_id == 0 && gi.frames == 0 && gi.ports.input_count == 0,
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
    CHECK(rc == AIAEC_OK && gi.model_id == model_id && gi.input_kind == kind && gi.frames == 1 &&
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

/* The model under test's config. */
static AiaecConfig cfg_here(int sr, int fft, int hop_in) {
    return cfg_of(AIAEC_TEST_MODEL_ID, sr, fft, hop_in);
}

/* One config refused with `want` by every entry that validates, with nothing allocated or written. */
static void expect_refused(const AiaecConfig *cfg, int want, const char *what) {
    static const AiaecGraphInfo zero_info;
    StreamMemReq req;
    AiaecGraphInfo gi;
    AiaecCtx *ctx;
    AiaecFreqCtx *cf;
    unsigned char pool[256];
    int rc;

    memset(&req, 0xA5, sizeof(req));
    rc = aiaec_get_mem_size(cfg, &req);
    CHECK(rc == want, "%s: get_mem_size rc=%d (%s), want %d", what, rc, aiaec_status_text(rc), want);
    CHECK(req.bytes == 0xA5A5A5A5A5A5A5A5ull, "%s: req touched on a refusal", what);
    CHECK(aiaec_get_mem_size_freq(cfg, &req) == want && req.bytes == 0xA5A5A5A5A5A5A5A5ull, "%s: get_mem_size_freq", what);
    memset(&gi, 0xA5, sizeof(gi));
    rc = aiaec_get_graph_info(cfg, &gi);
    CHECK(rc == want && memcmp(&gi, &zero_info, sizeof gi) == 0, "%s: get_graph_info rc=%d, info zeroed", what, rc);
    ctx = (AiaecCtx *)pool;
    rc = aiaec_init(cfg, pool, sizeof(pool), &ctx);
    CHECK(rc == want && ctx == NULL, "%s: init rc=%d (%s)", what, rc, aiaec_status_text(rc));
    cf = (AiaecFreqCtx *)pool;
    CHECK(aiaec_init_freq(cfg, pool, sizeof(pool), &cf) == want && cf == NULL, "%s: init_freq", what);
}

static void test_refusal_order(void) {
    AiaecConfig c;

    c = cfg_here(32000, 1024, 512);   expect_refused(&c, AIAEC_ERR_GRID, "no (sr,fft) row");
    c = cfg_here(48000, 512, 256);    expect_refused(&c, AIAEC_ERR_GRID, "48k with fft 512 not registered");
    c = cfg_here(16000, 1024, 512);   expect_refused(&c, AIAEC_ERR_GRID, "fft not registered");
    c = cfg_here(16000, 256, 129);    expect_refused(&c, AIAEC_ERR_IN_HOP, "hop_in 129 at 16k/256");
    c = cfg_here(16000, 256, 100);    expect_refused(&c, AIAEC_ERR_IN_HOP, "hop_in 100");
    c = cfg_here(16000, 256, 0);      expect_refused(&c, AIAEC_ERR_IN_HOP, "hop_in 0");
    c = cfg_here(16000, 256, -128);   expect_refused(&c, AIAEC_ERR_IN_HOP, "hop_in negative");
    c = cfg_here(16000, 512, 255);    expect_refused(&c, AIAEC_ERR_IN_HOP, "hop_in 255 at 16k/512");
    /* grid precedes hop_in: an unregistered grid with a bad hop_in is a grid error */
    c = cfg_here(32000, 1024, 129);   expect_refused(&c, AIAEC_ERR_GRID, "grid before hop_in");
    c = cfg_here(48000, 1024, 513);   expect_refused(&c, AIAEC_ERR_IN_HOP, "hop_in 513 at 48k/1024");
    /* N beyond the model stream's range (64) on every registered grid */
    c = cfg_here(16000, 256, 65 * 128);   expect_refused(&c, AIAEC_ERR_FRAMES_PER_CALL, "16k/256 N=65");
    c = cfg_here(16000, 512, 65 * 256);   expect_refused(&c, AIAEC_ERR_FRAMES_PER_CALL, "16k/512 N=65");
    c = cfg_here(48000, 1024, 65 * 512);  expect_refused(&c, AIAEC_ERR_FRAMES_PER_CALL, "48k/1024 N=65");
    /* N is checked after hop_in: a non-multiple beyond the range is an IN_HOP error */
    c = cfg_here(16000, 256, 65 * 128 + 1);   expect_refused(&c, AIAEC_ERR_IN_HOP, "hop_in beyond the range, not a multiple");
    /* an N inside the model stream's range without a graph, after the range check */
    c = cfg_here(16000, 256, 2 * 128);    expect_refused(&c, AIAEC_ERR_NO_GRAPH, "16k/256 N=2");
    c = cfg_here(16000, 256, 8 * 128);    expect_refused(&c, AIAEC_ERR_NO_GRAPH, "16k/256 N=8");
    c = cfg_here(16000, 256, 64 * 128);   expect_refused(&c, AIAEC_ERR_NO_GRAPH, "16k/256 N=64");
    c = cfg_here(16000, 512, 2 * 256);    expect_refused(&c, AIAEC_ERR_NO_GRAPH, "16k/512 N=2");
    c = cfg_here(16000, 512, 8 * 256);    expect_refused(&c, AIAEC_ERR_NO_GRAPH, "16k/512 N=8");
    c = cfg_here(48000, 1024, 4 * 512);   expect_refused(&c, AIAEC_ERR_NO_GRAPH, "48k/1024 N=4");
    c = cfg_here(48000, 1024, 8 * 512);   expect_refused(&c, AIAEC_ERR_NO_GRAPH, "48k/1024 N=8");
    printf("test_refusal_order: done\n");
}

/* One registered row: constructs, has a graph row, and its first pre call carries the row's work. */
static void expect_row(int sr, int fft, int hop_in) {
    AiaecConfig cfg = cfg_here(sr, fft, hop_in);
    const unsigned bins = (unsigned)(fft / 2 + 1), nf = (unsigned)(hop_in / (fft / 2));
    StreamMemReq req, req_f;
    AiaecCtx *ctx = NULL;
    AiaecFreqCtx *cf = NULL;
    void *pool = NULL, *pool_f = NULL;
    int rc;

    rc = aiaec_get_mem_size(&cfg, &req);
    CHECK(rc == AIAEC_OK, "row %d/%d: get_mem_size rc=%d (%s)", fft, hop_in, rc, aiaec_status_text(rc));
    if (rc != AIAEC_OK) return;
    CHECK(posix_memalign(&pool, (size_t)req.alignment, (size_t)req.bytes) == 0, "row %d/%d: pool", fft, hop_in);
    rc = aiaec_init(&cfg, pool, (size_t)req.bytes, &ctx);
    CHECK(rc == AIAEC_OK && ctx != NULL, "row %d/%d: init rc=%d (%s)", fft, hop_in, rc, aiaec_status_text(rc));
    if (ctx) {
#if MODEL_E2E
        static const int16_t zeros16[1024];
#else
        static const float zeros_f[1024];
        AiaecAlignEvent no_event[8];
#endif
        AiaecInput in;
        StreamWork work;

        CHECK(aiaec_state_generation(ctx) == 1u, "row %d/%d: generation after init", fft, hop_in);
        memset(&in, 0, sizeof(in));
        in.samples = hop_in;
#if MODEL_E2E
        in.kind = AIAEC_INPUT_MIC_FAR;
        in.u.mic_far.mic_in = zeros16; in.u.mic_far.far_in = zeros16;
#else
        memset(no_event, 0, sizeof(no_event));
        in.kind = AIAEC_INPUT_RESIDUAL_FAR;
        in.u.residual_far.residual_in = zeros_f; in.u.residual_far.far_in = zeros_f;
        in.u.residual_far.events = no_event; in.u.residual_far.event_count = (int)nf;
#endif
        CHECK(aiaec_preprocess(ctx, &in, &work) == AIAEC_OK && work.action == STREAM_WORK_SUBMIT &&
              work.output_count >= 1 && work.inputs[0].w == bins,
              "row %d/%d: work (%d in, %d out)", fft, hop_in, work.input_count, work.output_count);
#if MODEL_E2E
        /* mic, far [1,2,N,bins]; CCM taps [1,N,bins,18] */
        CHECK(work.input_count == 2 && work.output_count == 1 &&
              work.inputs[0].b == 1u && work.inputs[0].c == 2u && work.inputs[0].h == nf &&
              work.inputs[0].elements == 2u * nf * bins && work.inputs[1].w == bins && work.inputs[1].elements == 2u * nf * bins &&
              work.outputs[0].b == 1u && work.outputs[0].c == nf && work.outputs[0].h == bins && work.outputs[0].w == 18u &&
              work.outputs[0].elements == 18u * nf * bins,
              "row %d/%d: DeepVQE-S work views", fft, hop_in);
#else
        /* four signals [1,1,N,bins], frame_reset [1,1,1,N] last at N > 1; the mask [1,2,N,bins] */
        CHECK(work.input_count == (nf > 1u ? 5 : 4) && work.output_count == 1 &&
              work.inputs[0].h == nf && work.inputs[0].elements == nf * bins &&
              work.outputs[0].c == 2u && work.outputs[0].h == nf && work.outputs[0].elements == 2u * nf * bins &&
              (nf == 1u || (work.inputs[4].h == 1u && work.inputs[4].w == nf)),
              "row %d/%d: Align-ULCNet work views", fft, hop_in);
#endif
        aiaec_reset(ctx);   /* closes the open block and restarts */
        CHECK(aiaec_state_generation(ctx) != 0u, "row %d/%d: a reset advances the generation", fft, hop_in);
    }
    CHECK(aiaec_get_mem_size_freq(&cfg, &req_f) == AIAEC_OK &&
          posix_memalign(&pool_f, (size_t)req_f.alignment, (size_t)req_f.bytes) == 0, "row %d/%d: freq pool", fft, hop_in);
    CHECK(aiaec_init_freq(&cfg, pool_f, (size_t)req_f.bytes, &cf) == AIAEC_OK && cf != NULL, "row %d/%d: the _freq family constructs", fft, hop_in);
    CHECK(aiaec_init(NULL, pool, (size_t)req.bytes, &ctx) == AIAEC_ERR_NULL && ctx == NULL, "row %d/%d: NULL cfg", fft, hop_in);
    CHECK(aiaec_init(&cfg, NULL, (size_t)req.bytes, &ctx) == AIAEC_ERR_NULL, "row %d/%d: NULL pool", fft, hop_in);
    CHECK(aiaec_init(&cfg, pool, (size_t)req.bytes, NULL) == AIAEC_ERR_NULL, "row %d/%d: NULL ctx", fft, hop_in);
    free(pool);
    free(pool_f);
}

static void test_delivered_rows(void) {
    expect_row(16000, 256, 128);
    expect_row(16000, 512, 256);
    expect_row(16000, 512, 1024);
    expect_row(48000, 1024, 512);
    expect_row(48000, 1024, 1024);
    printf("test_delivered_rows: %s 16k/256 N=1, 16k/512 N=1 and N=4, 48k/1024 N=1 and N=2 construct and have a graph row\n",
           MODEL_E2E ? "DeepVQE-S" : "Align-ULCNet");
}

static void test_model_id(void) {
    unsigned long long e2e, hybrid;

    expect_model_refused(0, "model NONE");
    expect_model_refused(999, "model 999");
    expect_model_refused(-1, "model -1");
    e2e = check_model(AIAEC_MODEL_ID_E2E, AIAEC_INPUT_MIC_FAR, "e2e");
    hybrid = check_model(AIAEC_MODEL_ID_HYBRID, AIAEC_INPUT_RESIDUAL_FAR, "hybrid");
    CHECK(e2e != 0 && hybrid != 0 && e2e != hybrid, "the two models' N=1 pools must differ (%llu vs %llu)", e2e, hybrid);
    CHECK(strcmp(aiaec_status_text(AIAEC_ERR_MODEL_ID), "unknown status") != 0, "MODEL_ID has a text");
}

int main(void) {
    test_model_id();
    test_refusal_order();
    test_delivered_rows();
    return stream_test_summary("test_aiaec_model_id", MODEL_E2E ? "deepvqe_s" : "align_ulcnet", NULL);
}
