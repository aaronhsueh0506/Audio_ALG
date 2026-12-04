/* The DFN2 graph rows (stream/ainr/graph_io_dfn2.h) against this build's library and the StreamWork a real preprocess
 * returns: every row expands, has a unique key, follows its grid (N + 2 frame windows, N heads, the grid's n_erb) and is
 * owned by a model's grid; for a configuration with a row ainr_get_graph_info() gives exactly that row (n_bins, n_erb,
 * queue, every port with its peer) and its blocks pass stream_check_work(); a grid and N without a row is
 * AINR_ERR_NO_GRAPH; every ainr_get_mem_size() refusal comes back from both inits (*ctx NULL) and from
 * ainr_get_graph_info() (info zeroed). Rows against an export: test_dfn2_port_order.py. */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ainr.h"
#include "ainr_test_fixture.h"   /* ErbTables */
#include "dfn2_grids.h"
#include "dfn2_model_io.h"
#include "graph_io.h"
#include "graph_io_dfn2.h"
#include "stream_check.h"
#include "../../common/tests/stream_test_work.h"

/* The model under test (-DAINR_TEST_MODEL_ID; the Makefile runs all three): its graph table, the other model's, the
 * configurations of its grids in the sweep below (grids x N 1..8) and the rows it owns. */
#if AINR_TEST_MODEL_ID == AINR_MODEL_ID_FULL
#define IS_LITE 0
#define EXPECTED_GRID_CONFIGS 16   /* 2 grids x N 1..8 */
#define EXPECTED_ROWS 4            /* 16 kHz N 1, 8; 48 kHz N 1, 2 */
#elif AINR_TEST_MODEL_ID == AINR_MODEL_ID_FULL_L0
#define IS_LITE 0
#define EXPECTED_GRID_CONFIGS 24   /* 3 grids x N 1..8 */
#define EXPECTED_ROWS 6            /* 16 kHz N 1, 8; 32 kHz N 1, 4; 48 kHz N 1, 2 */
#elif AINR_TEST_MODEL_ID == AINR_MODEL_ID_LITE
#define IS_LITE 1
#define EXPECTED_GRID_CONFIGS 8    /* 1 grid x N 1..8 */
#define EXPECTED_ROWS 1            /* 48 kHz N 1 */
#else
#error "AINR_TEST_MODEL_ID must be AINR_MODEL_ID_FULL, AINR_MODEL_ID_FULL_L0 or AINR_MODEL_ID_LITE"
#endif
#if IS_LITE
#define ROWS GRAPH_IO_DFN2_LITE_ROWS
#define OTHER_ROWS GRAPH_IO_DFN2_ROWS
#else
#define ROWS GRAPH_IO_DFN2_ROWS
#define OTHER_ROWS GRAPH_IO_DFN2_LITE_ROWS
#endif
#define ROW_COUNT GRAPH_IO_ROW_COUNT(ROWS)

static int info_zeroed(const AinrGraphInfo *gi)
{
    AinrGraphInfo z;
    memset(&z, 0, sizeof z);
    return gi->model_id == 0 && gi->frames == 0 && gi->n_bins == 0 && gi->n_erb == 0 && gi->queue_frames == 0 &&
           stream_test_same_wiring(&gi->ports, &z.ports);
}

static void compare_work(const char *tag, const StreamWiring *w, const StreamWork *work)
{
    int rc;

    CHECK(work->action == STREAM_WORK_SUBMIT, "%s action %d", tag, (int)work->action);
    CHECK(work->input_count == w->signal_in_count, "%s input_count %d vs %d", tag, work->input_count, w->signal_in_count);
    CHECK(work->output_count == w->head_out_count, "%s output_count %d vs %d", tag, work->output_count, w->head_out_count);
    rc = stream_check_work(w, work);
    CHECK(rc == STREAM_PORT_OK, "%s stream_check_work rc %d", tag, rc);
}

static void fill_heads(StreamWork *w)
{
    int i;
    size_t k;
    for (i = 0; i < w->output_count; ++i)
        for (k = 0; k < w->outputs[i].elements; ++k) w->outputs[i].data[k] = i == 0 ? 0.5f : 0.0f;
}

/* Every refusal of the sizing call comes back from the two init families (*ctx NULL) and the graph info (zeroed). */
static void test_refusals(const ErbTables *erb)
{
    static const struct { int sr, fft, hop_in, want; const char *what; } cases[] = {
        { 44100, 256, 128, AINR_ERR_GRID, "unregistered grid" },
        { 48000, 1024, 100, AINR_ERR_IN_HOP, "hop_in not a multiple of model_hop" },
        { 48000, 1024, 65 * 512, AINR_ERR_FRAMES_PER_CALL, "N = 65" },
        { 48000, 1024, 65 * 512 + 1, AINR_ERR_IN_HOP, "hop_in is checked before N" },
        { 48000, 1024, 0, AINR_ERR_IN_HOP, "hop_in 0" },
        { 22000, 333, 65 * 166, AINR_ERR_GRID, "unregistered grid, N = 65" },
        { 48000, 1024, 4 * 512, AINR_ERR_NO_GRAPH, "48 kHz N = 4 has no graph" },
        { 48000, 1024, 64 * 512, AINR_ERR_NO_GRAPH, "48 kHz N = 64 has no graph" },
#if AINR_TEST_MODEL_ID != AINR_MODEL_ID_FULL_L0
        { 32000, 512, 256, AINR_ERR_GRID, "32 kHz is not a grid of this model" },
#endif
    };
    _Alignas(16) static unsigned char pool[1 << 21];
    size_t i;
    AinrConfig cfg = {0};
    cfg.model_id = AINR_TEST_MODEL_ID;
    AinrGraphInfo gi;
    StreamMemReq req;
    for (i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        AinrCtx *c0 = (AinrCtx *)pool;
        AinrFreqCtx *c2 = (AinrFreqCtx *)pool;
        cfg.sr = cases[i].sr; cfg.fft = cases[i].fft; cfg.hop_in = cases[i].hop_in;
        CHECK(ainr_get_mem_size(&cfg, &req) == cases[i].want, "refusal (%s): get_mem_size", cases[i].what);
        CHECK(ainr_get_mem_size_freq(&cfg, &req) == cases[i].want, "refusal (%s): get_mem_size_freq", cases[i].what);
        CHECK(ainr_init_t(&cfg, erb, pool, sizeof(pool), &c0) == cases[i].want, "refusal (%s): init", cases[i].what);
        CHECK(c0 == NULL, "refusal (%s): ctx after init", cases[i].what);
        CHECK(ainr_init_freq_t(&cfg, erb, pool, sizeof(pool), &c2) == cases[i].want, "refusal (%s): init_freq",
              cases[i].what);
        CHECK(c2 == NULL, "refusal (%s): ctx after init_freq", cases[i].what);
        memset(&gi, 0x5a, sizeof gi);
        CHECK(ainr_get_graph_info(&cfg, &gi) == cases[i].want && info_zeroed(&gi), "refusal (%s): graph info",
              cases[i].what);
    }
}

/* One pre call of `family` (0 PCM, 1 _freq) on a fresh init: the blocks without a job (the first mask_lookahead after
 * init at N = 1) must be all-zero BYPASS works that the row refuses; the first block with a job is compared with the row,
 * then the block is closed and the next one compared. */
static void test_family(const AinrConfig *cfg, int family, int n, const StreamWiring *gw, int mask_lookahead,
                        const char *tag)
{
    StreamWork work;
    StreamMemReq req;
    AinrCtx *pcm = NULL;
    AinrFreqCtx *freq = NULL;
    void *pool = NULL;
    int16_t *pcm_in;
    float *zeros, *out_re, *out_im;
    ErbTables erb;
    int rc, bins = cfg->fft / 2 + 1;

    rc = family == 0 ? ainr_get_mem_size(cfg, &req) : ainr_get_mem_size_freq(cfg, &req);
    CHECK(rc == AINR_OK, "%s mem size %d", tag, rc);
    if (rc != AINR_OK) return;
    erb = erb_tables(bins, (int)gw->outputs[0].w, ERB_BAND0);
    if (posix_memalign(&pool, req.alignment, (size_t)req.bytes) != 0) exit(2);
    rc = family == 0 ? ainr_init_t(cfg, &erb, pool, (size_t)req.bytes, &pcm)
                     : ainr_init_freq_t(cfg, &erb, pool, (size_t)req.bytes, &freq);
    CHECK(rc == AINR_OK, "%s init %d", tag, rc);
    pcm_in = (int16_t *)calloc((size_t)cfg->hop_in, sizeof(int16_t));
    zeros = (float *)calloc((size_t)n * (size_t)bins, sizeof(float));
    out_re = (float *)calloc((size_t)n * (size_t)bins, sizeof(float));
    out_im = (float *)calloc((size_t)n * (size_t)bins, sizeof(float));
    if (!pcm_in || !zeros || !out_re || !out_im) exit(2);
    memset(&work, 0, sizeof work);
    if (rc == AINR_OK) {
        int bypassed = 0, want_bypassed = n == 1 ? mask_lookahead : 0;
        for (;;) {
            rc = family == 0 ? ainr_preprocess(pcm, pcm_in, &work)
                             : ainr_preprocess_freq(freq, zeros, zeros, zeros, zeros, &work);
            CHECK(rc == AINR_OK, "%s preprocess %d", tag, rc);
            if (rc != AINR_OK || work.action == STREAM_WORK_SUBMIT || bypassed > want_bypassed) break;
            CHECK(work.input_count == 0 && work.output_count == 0 && work.state_generation == 0u,
                  "%s BYPASS work is not all zero (%d inputs, %d outputs, generation %u)", tag, work.input_count,
                  work.output_count, work.state_generation);
            CHECK(stream_check_work(gw, &work) == STREAM_PORT_OK, "%s the boundary check refused an empty BYPASS work", tag);
            rc = family == 0 ? ainr_postprocess(pcm, STREAM_RUN_NOT_STARTED, pcm_in)
                             : ainr_postprocess_freq(freq, STREAM_RUN_NOT_STARTED, out_re, out_im);
            CHECK(rc == AINR_OK, "%s postprocess of a BYPASS block %d", tag, rc);
            ++bypassed;
        }
        CHECK(bypassed == want_bypassed, "%s %d BYPASS blocks after init, want %d", tag, bypassed, want_bypassed);
        if (rc == AINR_OK) {
            const GraphIoRow *other = graph_io_find(OTHER_ROWS, GRAPH_IO_ROW_COUNT(OTHER_ROWS), cfg->sr, cfg->fft, n);
            StreamWiring ow;
            compare_work(tag, gw, &work);
            /* the other model's row of the same grid must refuse this model's work */
            if (other && graph_io_expand(other, &ow) == GRAPH_IO_OK)
                CHECK(stream_check_work(&ow, &work) != STREAM_PORT_OK, "%s the other model's row accepted this work", tag);
            fill_heads(&work);
            rc = family == 0 ? ainr_postprocess(pcm, 0, pcm_in) : ainr_postprocess_freq(freq, 0, out_re, out_im);
            CHECK(rc == AINR_OK, "%s postprocess %d", tag, rc);
            memset(&work, 0, sizeof work);
            rc = family == 0 ? ainr_preprocess(pcm, pcm_in, &work)
                             : ainr_preprocess_freq(freq, zeros, zeros, zeros, zeros, &work);
            CHECK(rc == AINR_OK, "%s second preprocess %d", tag, rc);
            if (rc == AINR_OK) compare_work(tag, gw, &work);
        }
    }
    free(pool); free(pcm_in); free(zeros); free(out_re); free(out_im);
    erb_tables_free(&erb);
}

/* The model ids whose grid table (dfn2_grids.h) has this row's (sr, fft), with the row's n_erb, in the row's table (lite
 * or full): a bitmask over AINR_MODEL_ID_*. */
static unsigned owners_of(const GraphIoRow *r, int lite_table)
{
    static const int ids[] = { AINR_MODEL_ID_FULL, AINR_MODEL_ID_FULL_L0, AINR_MODEL_ID_LITE };
    unsigned mask = 0;
    size_t i;
    for (i = 0; i < sizeof(ids) / sizeof(ids[0]); ++i) {
        const DFN2GridSpec *g = dfn2_grids_find(ids[i], r->sample_rate, r->fft);
        if (g && g->mask_only == lite_table && g->n_erb == (int)r->input[0][3]) mask |= 1u << ids[i];
    }
    return mask;
}

/* Every row of one table: expands, its key finds itself, its windows hold N + 2 frames and its heads N, and a model's
 * grid owns it. */
static void test_rows(const GraphIoRow *rows, int count, int lite_table)
{
    int i;
    const char *tag = lite_table ? "lite" : "full";
    for (i = 0; i < count; ++i) {
        const GraphIoRow *r = &rows[i];
        StreamWiring w;
        const unsigned n = (unsigned)r->frames;
        CHECK(graph_io_expand(r, &w) == GRAPH_IO_OK, "%s row %d: expand", tag, i);
        CHECK(graph_io_find(rows, count, r->sample_rate, r->fft, r->frames) == r,
              "%s row %d: its key does not find itself (duplicate key)", tag, i);
        CHECK(w.signal_in_count == 2 && w.head_out_count == (lite_table ? 1 : 3) &&
              w.inputs[0].h == n + 2u && w.inputs[1].h == n + 2u && w.inputs[1].c == 2u && w.outputs[0].h == n &&
              w.outputs[0].w == w.inputs[0].w && (lite_table || (w.outputs[1].c == n && w.outputs[2].h == n)),
              "%s row %d (%d Hz N %d): windows of N + 2 frames, heads of N", tag, i, r->sample_rate, r->frames);
        CHECK(owners_of(r, lite_table) != 0, "%s row %d (%d Hz N %d): no model's grid owns it", tag, i, r->sample_rate,
              r->frames);
    }
}

/* Every (sr, fft, N) of the sweep against the library and the table: the library accepts exactly the grids with a row,
 * hands back that row's graph info and the real pre calls pass the boundary check; the rest is refused. */
static void test_grid_sweep(int *grid_configs_out, int *no_row_out, int *compared_out)
{
    static const int srs[] = { 8000, 16000, 32000, 48000 };
    static const int ffts[] = { 128, 256, 512, 1024, 2048 };
    int si, fi, n, grid_configs = 0, compared = 0, no_row = 0;

    for (si = 0; si < 4; ++si) for (fi = 0; fi < 5; ++fi) for (n = 1; n <= 8; ++n) {
        AinrConfig cfg = {0};
        cfg.model_id = AINR_TEST_MODEL_ID;
        AinrGraphInfo gi;
        StreamWiring gw;
        StreamMemReq req;
        const DFN2GridSpec *grid;
        const GraphIoRow *row;
        int lib_rc, info_rc, lib_ok, family;

        cfg.sr = srs[si]; cfg.fft = ffts[fi]; cfg.hop_in = n * (ffts[fi] / 2);
        grid = dfn2_grids_find(AINR_TEST_MODEL_ID, cfg.sr, cfg.fft);
        row = grid ? graph_io_find(ROWS, ROW_COUNT, cfg.sr, cfg.fft, n) : NULL;
        lib_rc = ainr_get_mem_size(&cfg, &req);
        lib_ok = lib_rc == AINR_OK;
        memset(&gi, 0x5a, sizeof gi);
        info_rc = ainr_get_graph_info(&cfg, &gi);
        grid_configs += grid != NULL;
        CHECK(lib_ok == (row != NULL), "sr %d fft %d N %d: library %s, graph table %s", cfg.sr, cfg.fft, n,
              lib_ok ? "accepts" : "refuses", row ? "has the row" : "has no row");
        if (!lib_ok) {
            CHECK(info_rc == lib_rc && info_zeroed(&gi), "sr %d fft %d N %d: graph info rc %d, get_mem_size %d", cfg.sr,
                  cfg.fft, n, info_rc, lib_rc);
            if (grid) {   /* a grid of the model, no graph for N: refused before any accelerator call */
                CHECK(lib_rc == AINR_ERR_NO_GRAPH, "sr %d fft %d N %d: rc %d, want NO_GRAPH", cfg.sr, cfg.fft, n, lib_rc);
                ++no_row;
            }
            continue;
        }
        CHECK(graph_io_expand(row, &gw) == GRAPH_IO_OK, "sr %d fft %d N %d: expand", cfg.sr, cfg.fft, n);
        CHECK(info_rc == AINR_OK && gi.frames == n && gi.model_id == AINR_TEST_MODEL_ID && gi.n_bins == cfg.fft / 2 + 1 &&
              gi.n_erb == grid->n_erb && gi.queue_frames == grid->mask_lookahead + grid->df_lookahead &&
              stream_test_same_wiring(&gi.ports, &gw),
              "sr %d fft %d N %d: graph info rc %d is not the row", cfg.sr, cfg.fft, n, info_rc);
        CHECK((int)gw.outputs[0].w == grid->n_erb, "sr %d fft %d N %d: row erb width %u, grid %d", cfg.sr, cfg.fft, n,
              gw.outputs[0].w, grid->n_erb);
        {   /* the row's state count against the library's (the model's: DFN2Grid.mask_only) at this grid and N */
            DFN2GridSpec gs = *grid;
            DFN2Grid dgrid;
            DFN2ModelIoDescriptor desc;
            gs.frames_per_call = n;
            CHECK(dfn2_grid_make(&gs, &dgrid) == DFN2_GRID_OK && dfn2_model_io_descriptor_default(&dgrid, &desc) == 0,
                  "sr %d fft %d N %d: no descriptor to compare the state count with", cfg.sr, cfg.fft, n);
            CHECK(gw.input_count - gw.signal_in_count == desc.state_tensor_count,
                  "sr %d fft %d N %d: row has %d states, the library %d", cfg.sr, cfg.fft, n,
                  gw.input_count - gw.signal_in_count, desc.state_tensor_count);
        }
        for (family = 0; family < 2; ++family) {
            char tag[96];
            snprintf(tag, sizeof tag, "sr %d fft %d N %d family %d", cfg.sr, cfg.fft, n, family);
            test_family(&cfg, family, n, &gw, grid->mask_lookahead, tag);
        }
        ++compared;
    }
    /* the sweep met every grid configuration of the model, accepted exactly its rows and refused the rest */
    CHECK(grid_configs == EXPECTED_GRID_CONFIGS, "%d grid configs, expected %d", grid_configs, EXPECTED_GRID_CONFIGS);
    CHECK(compared == EXPECTED_ROWS && no_row == grid_configs - compared, "compared %d, NO_GRAPH %d, expected %d rows",
          compared, no_row, EXPECTED_ROWS);
    *grid_configs_out = grid_configs;
    *no_row_out = no_row;
    *compared_out = compared;
}

/* The table facts the sweep relies on, and the NULL gates of ainr_get_graph_info(). */
static void test_tables(void)
{
    /* the tables: lite has no 16 kHz row, the full models no 16 kHz N = 2 or 48 kHz N = 4 */
    CHECK(!graph_io_find(GRAPH_IO_DFN2_LITE_ROWS, GRAPH_IO_ROW_COUNT(GRAPH_IO_DFN2_LITE_ROWS), 16000, 256, 1),
          "lite has no 16 kHz row");
    CHECK(!graph_io_find(GRAPH_IO_DFN2_ROWS, GRAPH_IO_ROW_COUNT(GRAPH_IO_DFN2_ROWS), 16000, 256, 2), "16 kHz N = 2 has no row");
    CHECK(!graph_io_find(GRAPH_IO_DFN2_ROWS, GRAPH_IO_ROW_COUNT(GRAPH_IO_DFN2_ROWS), 48000, 1024, 4), "48 kHz N = 4 has no row");
    {
        AinrConfig cfg = {0};
        cfg.model_id = AINR_TEST_MODEL_ID;
        AinrGraphInfo gi;
        cfg.sr = 48000; cfg.fft = 1024; cfg.hop_in = 512;
        CHECK(ainr_get_graph_info(NULL, &gi) == AINR_ERR_NULL && info_zeroed(&gi), "graph info of a NULL cfg");
        CHECK(ainr_get_graph_info(&cfg, NULL) == AINR_ERR_NULL, "graph info into NULL");
        CHECK(strcmp(ainr_status_text(AINR_ERR_NO_GRAPH), "unknown ainr status") != 0, "NO_GRAPH has a text");
    }
}

int main(void)
{
    char detail[128];
    int i, own_rows = 0, grid_configs, compared, no_row;
    ErbTables erb;

    test_rows(GRAPH_IO_DFN2_ROWS, GRAPH_IO_ROW_COUNT(GRAPH_IO_DFN2_ROWS), 0);
    test_rows(GRAPH_IO_DFN2_LITE_ROWS, GRAPH_IO_ROW_COUNT(GRAPH_IO_DFN2_LITE_ROWS), 1);
    for (i = 0; i < ROW_COUNT; ++i) own_rows += (owners_of(&ROWS[i], IS_LITE) >> AINR_TEST_MODEL_ID) & 1u;
    CHECK(own_rows == EXPECTED_ROWS, "the table has %d rows owned by model %d, expected %d", own_rows,
          (int)AINR_TEST_MODEL_ID, EXPECTED_ROWS);

    erb = erb_tables(513, 32, ERB_BAND0);
    test_refusals(&erb);
    erb_tables_free(&erb);

    test_grid_sweep(&grid_configs, &no_row, &compared);
    test_tables();
    snprintf(detail, sizeof detail, "grid configs %d, rows %d of %d, NO_GRAPH %d, real pre calls compared %d",
             grid_configs, own_rows, ROW_COUNT, no_row, compared * 2);
    return stream_test_summary("test_ainr_graph_io", AINR_TEST_MODEL_TAG, detail);
}
