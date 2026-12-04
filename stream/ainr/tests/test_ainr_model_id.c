/* cfg->model_id picks the model at run time, every model in one archive. 0 and an unknown id are refused
 * with AINR_ERR_MODEL_ID by every entry of both families before the grid or hop_in is read (req untouched, info zeroed,
 * *ctx NULL). Each model resolves {sr, fft, hop_in} against its own grids: at the N of the graph table's rows sized,
 * initialised and given that row as the graph (every port, the model id echoed, the ERB size, the queue); every other N in
 * 1..64 refused by every entry with AINR_ERR_NO_GRAPH, N = 65 and a grid of another model refused; the lite model's work has one head, the full models' three, and the entries past
 * the counts of a SUBMIT block are zero. */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ainr.h"
#include "ainr_test_fixture.h"
#include "stream_test.h"
#include "dfn2_grids.h"
#include "graph_io_dfn2.h"
#include "../../common/tests/stream_test_work.h"


static AinrConfig cfg_of(int model_id, int sr, int fft, int hop_in) {
    AinrConfig c = {0};
    c.sr = sr; c.fft = fft; c.hop_in = hop_in; c.model_id = model_id;
    return c;
}

/* Init of cfg over tables of its grid with a fresh pool; one block opens with `heads` heads. The context and pool are released. */
static int init_ok(const AinrConfig *cfg, int heads) {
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
    if (ctx) {
        int16_t *pcm = (int16_t *)calloc((size_t)cfg->hop_in, sizeof(int16_t));
        StreamWork work;
        int b, i, seen = 0;
        for (b = 0; b < 4 && !seen; ++b) {   /* the first mask_lookahead blocks of N == 1 carry no job */
            memset(&work, 0xA5, sizeof work);   /* a reused block: the entries past the counts must come back zero */
            CHECK(ainr_preprocess(ctx, pcm, &work) == AINR_OK, "model %d: preprocess", cfg->model_id);
            if (work.action == STREAM_WORK_SUBMIT) {
                CHECK(work.output_count == heads, "model %d: %d heads, want %d", cfg->model_id, work.output_count, heads);
                for (i = work.input_count; i < STREAM_WORK_MAX_INPUTS; ++i)
                    CHECK(work.inputs[i].data == NULL && work.inputs[i].elements == 0,
                          "model %d: input %d past the count is not zero", cfg->model_id, i);
                for (i = work.output_count; i < STREAM_WORK_MAX_OUTPUTS; ++i)
                    CHECK(work.outputs[i].data == NULL && work.outputs[i].elements == 0,
                          "model %d: output %d past the count is not zero", cfg->model_id, i);
                seen = 1;
            }
            CHECK(ainr_postprocess(ctx, STREAM_RUN_NOT_STARTED, pcm) == AINR_OK, "model %d: postprocess", cfg->model_id);
        }
        CHECK(seen, "model %d: no job within 4 blocks", cfg->model_id);
        free(pcm);
    }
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
    CHECK(rc == want && gi.model_id == 0 && gi.frames == 0 && gi.n_erb == 0 && gi.ports.input_count == 0,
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

typedef struct GridWant { int sr, fft, queue_frames; } GridWant;

/* Every N in 1..64 of model_id at the grid: at the N of the rows, sized, initialised and given that row as its graph (the
 * model id echoed, `heads` heads in the work); every other N refused with AINR_ERR_NO_GRAPH; N = 65 refused. */
static void check_grid(int model_id, const GridWant *g, const GraphIoRow *rows, int row_count, int heads) {
    AinrConfig cfg = cfg_of(model_id, g->sr, g->fft, 0);
    StreamMemReq req;
    AinrGraphInfo gi;
    int n, hit = 0, rc;
    for (n = 1; n <= 64; ++n) {
        const GraphIoRow *row = graph_io_find(rows, row_count, g->sr, g->fft, n);
        StreamWiring w;
        char what[64];
        cfg.hop_in = n * (g->fft / 2);
        if (!row) {
            snprintf(what, sizeof what, "model %d %d Hz N %d without a graph", model_id, g->sr, n);
            expect_refused(&cfg, AINR_ERR_NO_GRAPH, what);
            continue;
        }
        ++hit;
        rc = ainr_get_mem_size(&cfg, &req);
        CHECK(rc == AINR_OK, "model %d %d Hz N %d: get_mem_size rc=%d (%s)", model_id, g->sr, n, rc, ainr_status_text(rc));
        CHECK(init_ok(&cfg, heads) == AINR_OK, "model %d %d Hz N %d init", model_id, g->sr, n);
        memset(&gi, 0x5a, sizeof(gi));
        rc = ainr_get_graph_info(&cfg, &gi);
        CHECK(rc == AINR_OK && graph_io_expand(row, &w) == GRAPH_IO_OK && stream_test_same_wiring(&gi.ports, &w) &&
              gi.frames == n && gi.model_id == model_id && gi.queue_frames == g->queue_frames &&
              gi.n_bins == g->fft / 2 + 1 && gi.n_erb == (int)row->input[0][3] && gi.ports.head_out_count == heads,
              "model %d %d Hz N %d: graph info rc %d model %d queue %d heads %d, want the row, queue %d, %d heads",
              model_id, g->sr, n, rc, gi.model_id, gi.queue_frames, gi.ports.head_out_count, g->queue_frames, heads);
    }
    CHECK(hit > 0, "model %d %d Hz: the graph table has no row", model_id, g->sr);
    cfg.hop_in = 65 * (g->fft / 2);
    rc = ainr_get_mem_size(&cfg, &req);
    CHECK(rc == AINR_ERR_FRAMES_PER_CALL, "model %d %d Hz N 65: rc=%d, want AINR_ERR_FRAMES_PER_CALL", model_id, g->sr, rc);
}

/* The status values and texts are the shared contract of the AI products. */
static void test_status_table(void)
{
    static const struct { int code; const char *text; } T[] = {
        { AINR_OK, "ok" }, { AINR_ERR_NULL, "NULL argument" },
        { AINR_ERR_MODEL_ID, "model id is NONE or not a model of this library" },
        { AINR_ERR_GRID, "no grid of the model at (sr, fft)" },
        { AINR_ERR_IN_HOP, "hop_in is not a positive multiple of the model hop" },
        { AINR_ERR_FRAMES_PER_CALL, "frames per call beyond the model's maximum" },
        { AINR_ERR_POOL, "pool too small or misaligned" },
        { AINR_ERR_SEQUENCE, "preprocess and postprocess not called in pairs" },
        { AINR_ERR_NONFINITE_INPUT, "non-finite or out-of-range input" },
        { AINR_ERR_NO_GRAPH, "no graph of the model at (sr, fft, N)" },
        { AINR_ERR_ERB_TABLES, "ERB tables missing, of another size or invalid" },
    };
    static const int V[] = { 0, -1, -2, -3, -4, -5, -6, -7, -10, -11, -12 };
    size_t i;
    for (i = 0; i < sizeof T / sizeof T[0]; ++i) {
        CHECK(T[i].code == V[i], "status %zu has value %d, want %d", i, T[i].code, V[i]);
        CHECK(strcmp(ainr_status_text(T[i].code), T[i].text) == 0, "status %d text \"%s\"", T[i].code, ainr_status_text(T[i].code));
    }
    CHECK(strcmp(ainr_status_text(-99), "unknown status") == 0, "unknown status text");
}

int main(void) {
    static const GridWant full[] = { { 16000, 256, 0 }, { 48000, 1024, 2 } };
    static const GridWant l0[] = { { 16000, 256, 0 }, { 32000, 512, 0 }, { 48000, 1024, 0 } };
    static const GridWant lite[] = { { 48000, 1024, 1 } };
    AinrConfig c;
    size_t i;

    expect_model_refused(0, "model NONE");
    expect_model_refused(999, "model 999");
    expect_model_refused(-1, "model -1");

    for (i = 0; i < sizeof full / sizeof full[0]; ++i)
        check_grid(AINR_MODEL_ID_FULL, &full[i], GRAPH_IO_DFN2_ROWS, GRAPH_IO_ROW_COUNT(GRAPH_IO_DFN2_ROWS), 3);
    for (i = 0; i < sizeof l0 / sizeof l0[0]; ++i)
        check_grid(AINR_MODEL_ID_FULL_L0, &l0[i], GRAPH_IO_DFN2_ROWS, GRAPH_IO_ROW_COUNT(GRAPH_IO_DFN2_ROWS), 3);
    for (i = 0; i < sizeof lite / sizeof lite[0]; ++i)
        check_grid(AINR_MODEL_ID_LITE, &lite[i], GRAPH_IO_DFN2_LITE_ROWS, GRAPH_IO_ROW_COUNT(GRAPH_IO_DFN2_LITE_ROWS), 1);
    c = cfg_of(AINR_MODEL_ID_FULL, 32000, 512, 256);
    expect_refused(&c, AINR_ERR_GRID, "full: 32 kHz is the mask_lookahead 0 model's grid");
    c = cfg_of(AINR_MODEL_ID_FULL_L0, 44100, 256, 128);
    expect_refused(&c, AINR_ERR_GRID, "mask_lookahead 0 model: 44.1 kHz");
    c = cfg_of(AINR_MODEL_ID_LITE, 16000, 256, 128);
    expect_refused(&c, AINR_ERR_GRID, "lite: a grid of another model");
    test_status_table();

    return stream_test_summary("test_ainr_model_id", AINR_TEST_MODEL_TAG, "0/unknown refused first; full, full_l0 and lite resolve their grids from one archive");
}
