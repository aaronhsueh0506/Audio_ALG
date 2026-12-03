/* cfg->model_id picks the model at run time. AINR_MODEL_ID_NONE, an unknown id and the other archive variant's ids are
 * refused with AINR_ERR_MODEL_ID by every entry of both families before the grid or hop_in is read (req untouched, info
 * zeroed, *ctx NULL). Each model of this variant resolves {sr, fft, hop_in} against its own grids: every N 1..64 sized,
 * the table's rows initialised and given their row as the graph (file, ERB file, the model id echoed, the queue), the other
 * N AINR_ERR_NO_GRAPH, N = 65 and a grid of another model refused. */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ainr.h"
#include "ainr_test_fixture.h"
#include "dfn2_grids.h"
#include "graph_io_dfn2.h"
#include "../../common/tests/stream_test_work.h"

static int g_fail;
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL (line %d): ", __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); ++g_fail; } } while (0)

static AinrConfig cfg_of(int model_id, int sr, int fft, int hop_in) {
    AinrConfig c = {0};
    c.sr = sr; c.fft = fft; c.hop_in = hop_in; c.model_id = model_id;
    return c;
}

/* Init of cfg over tables of its grid with a fresh pool; the context and pool are released. */
static int init_ok(const AinrConfig *cfg) {
    StreamMemReq req;
    void *pool = NULL;
    AinrCtx *ctx = NULL;
    ErbTables erb;
    const DFN2GridSpec *grid = dfn2_grids_find(cfg->model_id, cfg->sr, cfg->fft);
    int rc = ainr_get_mem_size(cfg, &req);
    if (rc != AINR_OK) return rc;
    CHECK(grid != NULL, "model %d %d Hz / %d: no grid", cfg->model_id, cfg->sr, cfg->fft);
    if (!grid) return AINR_ERR_GRID;
    erb = erb_tables_synthetic(cfg->fft / 2 + 1, grid->n_erb);
    pool = alloc_aligned((size_t)req.bytes, req.alignment);
    rc = ainr_init_t(cfg, &erb, pool, (size_t)req.bytes, &ctx);
    CHECK((rc == AINR_OK) == (ctx != NULL), "init rc=%d with ctx %p", rc, (void *)ctx);
    free(pool);
    erb_tables_free(&erb);
    return rc;
}

/* Every entry refuses cfg with `want` before anything is written: req untouched, *ctx NULL, info zeroed. */
static void expect_refused(const AinrConfig *cfg, int want, const char *what) {
    _Alignas(16) static unsigned char pool[64];
    AinrCtx *ctx = (AinrCtx *)pool;
    AinrFreqCtx *cf = (AinrFreqCtx *)pool;
    AinrGraphInfo gi;
    StreamMemReq req;
    int rc;

    memset(&req, 0xA5, sizeof req);
    rc = ainr_get_mem_size(cfg, &req);
    CHECK(rc == want && req.bytes == 0xA5A5A5A5A5A5A5A5ull, "%s: get_mem_size rc=%d (%s), want %d", what, rc, ainr_status_text(rc), want);
    CHECK(ainr_get_mem_size_freq(cfg, &req) == want && req.bytes == 0xA5A5A5A5A5A5A5A5ull, "%s: get_mem_size_freq", what);
    rc = ainr_init(cfg, pool, sizeof(pool), &ctx);
    CHECK(rc == want && ctx == NULL, "%s: init rc=%d (%s), want %d", what, rc, ainr_status_text(rc), want);
    CHECK(ainr_init_freq(cfg, pool, sizeof(pool), &cf) == want && cf == NULL, "%s: init_freq", what);
    memset(&gi, 0x5a, sizeof(gi));
    rc = ainr_get_graph_info(cfg, &gi);
    CHECK(rc == want && gi.file == NULL && gi.erb_file == NULL && gi.model_id == 0 && gi.frames == 0,
          "%s: graph info rc=%d, want %d with info zeroed", what, rc, want);
}

/* model_id refused everywhere, before the grid and hop_in checks. */
static void expect_model_refused(int model_id, const char *what) {
    AinrConfig c = cfg_of(model_id, 16000, 256, 128);
    expect_refused(&c, AINR_ERR_MODEL_ID, what);
    c = cfg_of(model_id, 48000, 1024, 512);
    expect_refused(&c, AINR_ERR_MODEL_ID, what);
    c = cfg_of(model_id, 44100, 256, 129);   /* no grid of any model and a bad hop_in: the model is checked first */
    expect_refused(&c, AINR_ERR_MODEL_ID, what);
}

typedef struct GridWant { int sr, fft, mask_lookahead, queue_frames; } GridWant;

/* Every N in 1..64 of model_id at the grid: sized; at the N of the table's rows, initialised and given that row as its
 * graph (the model id echoed), elsewhere AINR_ERR_NO_GRAPH; N = 65 refused. */
static void check_grid(int model_id, const GridWant *g, int row_model) {
    AinrConfig cfg = cfg_of(model_id, g->sr, g->fft, 0);
    StreamMemReq req;
    AinrGraphInfo gi;
    int n, rows = 0, rc;
    for (n = 1; n <= 64; ++n) {
        const GraphIoDfn2Row *row;
        cfg.hop_in = n * (g->fft / 2);
        rc = ainr_get_mem_size(&cfg, &req);
        CHECK(rc == AINR_OK, "model %d %d Hz N %d: get_mem_size rc=%d (%s)", model_id, g->sr, n, rc, ainr_status_text(rc));
        memset(&gi, 0x5a, sizeof(gi));
        rc = ainr_get_graph_info(&cfg, &gi);
        row = graph_io_dfn2_lookup(row_model, g->sr, g->fft, n, g->mask_lookahead);
        if (row) {
            ++rows;
            CHECK(init_ok(&cfg) == AINR_OK, "model %d %d Hz N %d init", model_id, g->sr, n);
            CHECK(rc == AINR_OK && stream_test_same_str(gi.file, row->row.file) &&
                  stream_test_same_str(gi.erb_file, row->erb_file) && gi.frames == n &&
                  gi.model_id == model_id && gi.queue_frames == g->queue_frames &&
                  gi.n_bins == g->fft / 2 + 1 && gi.n_erb == (int)row->row.signal[0][3],
                  "model %d %d Hz N %d: graph info rc %d model %d queue %d, want the mask_lookahead %d row and %d",
                  model_id, g->sr, n, rc, gi.model_id, gi.queue_frames, g->mask_lookahead, g->queue_frames);
        } else {
            CHECK(rc == AINR_ERR_NO_GRAPH && gi.file == NULL && gi.queue_frames == 0,
                  "model %d %d Hz N %d: graph info rc %d, want AINR_ERR_NO_GRAPH", model_id, g->sr, n, rc);
        }
    }
    CHECK(rows > 0, "model %d %d Hz: the graph_io table has no row at mask_lookahead %d", model_id, g->sr, g->mask_lookahead);
    cfg.hop_in = 65 * (g->fft / 2);
    rc = ainr_get_mem_size(&cfg, &req);
    CHECK(rc == AINR_ERR_FRAMES_PER_CALL, "model %d %d Hz N 65: rc=%d, want AINR_ERR_FRAMES_PER_CALL", model_id, g->sr, rc);
}

int main(void) {
    size_t i;

    expect_model_refused(AINR_MODEL_ID_NONE, "model NONE");
    expect_model_refused(999, "model 999");
    expect_model_refused(-1, "model -1");

#ifdef DFN2_MASK_ONLY
    {
        static const GridWant want[] = { { 48000, 1024, 1, 1 } };
        AinrConfig c;
        for (i = 0; i < sizeof want / sizeof want[0]; ++i) check_grid(AINR_MODEL_ID_LITE, &want[i], GRAPH_IO_DFN2_LITE);
        c = cfg_of(AINR_MODEL_ID_LITE, 16000, 256, 128);
        expect_refused(&c, AINR_ERR_GRID, "lite: a grid of another model");
        expect_model_refused(AINR_MODEL_ID_FULL, "the full model in the lite archive");
        expect_model_refused(AINR_MODEL_ID_FULL_L0, "the mask_lookahead 0 model in the lite archive");
    }
#else
    {
        static const GridWant full[] = { { 16000, 256, 0, 0 }, { 48000, 1024, 1, 2 } };
        static const GridWant l0[] = { { 16000, 256, 0, 0 }, { 32000, 512, 0, 0 }, { 48000, 1024, 0, 0 } };
        AinrConfig c;
        for (i = 0; i < sizeof full / sizeof full[0]; ++i) check_grid(AINR_MODEL_ID_FULL, &full[i], GRAPH_IO_DFN2_FULL);
        for (i = 0; i < sizeof l0 / sizeof l0[0]; ++i) check_grid(AINR_MODEL_ID_FULL_L0, &l0[i], GRAPH_IO_DFN2_FULL);
        c = cfg_of(AINR_MODEL_ID_FULL, 32000, 512, 256);
        expect_refused(&c, AINR_ERR_GRID, "full: 32 kHz is the mask_lookahead 0 model's grid");
        c = cfg_of(AINR_MODEL_ID_FULL_L0, 44100, 256, 128);
        expect_refused(&c, AINR_ERR_GRID, "mask_lookahead 0 model: 44.1 kHz");
        expect_model_refused(AINR_MODEL_ID_LITE, "the lite model in the full archive");
    }
#endif
    CHECK(strcmp(ainr_status_text(AINR_ERR_MODEL_ID), "unknown ainr status") != 0, "MODEL_ID has a text");

    if (g_fail) { printf("test_ainr_model_id: FAIL\n"); return 1; }
    printf("test_ainr_model_id: PASS (%s archive: NONE/unknown/other-variant ids refused first, own models resolve their grids)\n",
#ifdef DFN2_MASK_ONLY
           "lite"
#else
           "full"
#endif
    );
    return 0;
}
