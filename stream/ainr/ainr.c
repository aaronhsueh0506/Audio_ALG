/* ainr.h implementation: a block-level (hop_in samples per call) wrapper over dfn2_stream's N-generic entries (N model
 * hops per call). cfg->model_id (AINR_MODEL_ID_*) picks the model a context runs; dfn2_grids.h holds its grids and
 * graph_io_dfn2.h its graph rows with their ports: every entry refuses an N without a row, and ainr_get_graph_info()
 * reports the ports. Running the graph, moving tensors and the filterbank tables are the caller's; the library reads no
 * file. */

#include "ainr.h"

#include "dfn2_grid.h"
#include "dfn2_grids.h"
#include "dfn2_stream.h"
#include "graph_io_dfn2.h"
#include "stream_mem.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#define AINR_ALIGNMENT 16u

/* The per-model facts: the model stream's frames_per_call range and its graph rows. */
typedef struct AinrModel {
    int               model_id;
    int               max_frames_per_call;
    const GraphIoRow *rows;
    int               row_count;
} AinrModel;

static const AinrModel AINR_MODELS[] = {
    { AINR_MODEL_ID_FULL,    DFN2_MODEL_MAX_FRAMES_PER_CALL, GRAPH_IO_DFN2_ROWS,
      GRAPH_IO_ROW_COUNT(GRAPH_IO_DFN2_ROWS) },
    { AINR_MODEL_ID_LITE,    DFN2_MODEL_MAX_FRAMES_PER_CALL, GRAPH_IO_DFN2_LITE_ROWS,
      GRAPH_IO_ROW_COUNT(GRAPH_IO_DFN2_LITE_ROWS) },
    { AINR_MODEL_ID_FULL_L0, DFN2_MODEL_MAX_FRAMES_PER_CALL, GRAPH_IO_DFN2_ROWS,
      GRAPH_IO_ROW_COUNT(GRAPH_IO_DFN2_ROWS) },
};
#define AINR_MODEL_COUNT ((int)(sizeof(AINR_MODELS) / sizeof(AINR_MODELS[0])))

/* The model of an id; NULL for model id 0 or an unknown value. */
static const AinrModel *ainr_model_find(int model_id)
{
    int i;
    for (i = 0; i < AINR_MODEL_COUNT; ++i)
        if (AINR_MODELS[i].model_id == model_id) return &AINR_MODELS[i];
    return NULL;
}

typedef enum AinrFamily { AINR_FAMILY_PCM = 0, AINR_FAMILY_FREQ = 1 } AinrFamily;

/* One core serves both families (PCM, _freq); the public context types are one-member wrappers, so a context of one
 * family cannot be passed to the other family's entry. */
typedef struct AinrCore {
    DFN2Stream  *inner;
    DFN2Grid     grid;
    int          block_open;
} AinrCore;

struct AinrCtx { AinrCore core; };
struct AinrFreqCtx { AinrCore core; };

/* A config resolved for one family: the model and its graph row, N, the model's grid and the pool sizes. */
typedef struct AinrPlan {
    const AinrModel  *model;
    const GraphIoRow *graph;
    int               frames_per_call;
    DFN2Grid          grid;
    StreamPoolDesc    inner;   /* the model stream's own pool, as its get_mem_size gave it */
    size_t            total;   /* the AinrCore header and the inner pool, as ainr_layout() carves them */
} AinrPlan;

/* The inner stream's config, the one sizing and init both use: freq_only for the _freq family, no HPF, attenuation
 * limit off (ainr_set_atten_lim()). No state registration: the accelerator owns its state. The ERB pointers may be NULL
 * for sizing. */
static void ainr_stream_config(AinrFamily family, const DFN2Grid *grid, const float *erb_fwd, const float *erb_inv,
                               DFN2StreamConfig *scfg)
{
    memset(scfg, 0, sizeof(*scfg));
    scfg->grid = *grid;
    scfg->freq_only = family == AINR_FAMILY_FREQ;
    scfg->erb_fwd = erb_fwd;
    scfg->erb_inv = erb_inv;
}

/* The pool: the core header, then the model stream's own region (stream_mem.h's overflow-checked stream_carve()). base
 * NULL only sizes: the one walk of both, so size and carve cannot disagree. */
typedef struct AinrLayout {
    AinrCore *core;
    void     *inner_pool;
    size_t    total;
} AinrLayout;

static int ainr_layout(const AinrPlan *plan, unsigned char *base, AinrLayout *out)
{
    size_t cursor = 0;
    void *p;

    memset(out, 0, sizeof(*out));
    if (stream_carve(base, &cursor, sizeof(AinrCore), &p) != 0) return -1;
    out->core = (AinrCore *)p;
    if (stream_carve(base, &cursor, (size_t)plan->inner.bytes, &p) != 0) return -1;
    out->inner_pool = p;
    out->total = cursor;
    return 0;
}

/* cfg to its plan for `family`, the checks in ainr_get_mem_size()'s order: model_id names a model; a grid of the model
 * at (sr, fft); hop_in a positive multiple of fft / 2; N within the model stream's range; a graph row at (sr, fft, N);
 * then the grid and the pool sizes. */
static int ainr_plan(const AinrConfig *cfg, AinrFamily family, AinrPlan *plan)
{
    const DFN2GridSpec *grid_row;
    DFN2GridSpec spec;
    DFN2StreamConfig scfg;
    AinrLayout lay;
    int model_hop;

    if (!cfg) return AINR_ERR_NULL;
    memset(plan, 0, sizeof(*plan));
    plan->model = ainr_model_find(cfg->model_id);
    if (!plan->model) return AINR_ERR_MODEL_ID;
    grid_row = dfn2_grids_find(cfg->model_id, cfg->sr, cfg->fft);
    if (!grid_row) return AINR_ERR_GRID;

    model_hop = cfg->fft / 2;
    if (model_hop <= 0 || cfg->hop_in <= 0 || cfg->hop_in % model_hop != 0) return AINR_ERR_IN_HOP;
    plan->frames_per_call = cfg->hop_in / model_hop;
    if (plan->frames_per_call > plan->model->max_frames_per_call) return AINR_ERR_FRAMES_PER_CALL;
    plan->graph = graph_io_find(plan->model->rows, plan->model->row_count, cfg->sr, cfg->fft, plan->frames_per_call);
    if (!plan->graph) return AINR_ERR_NO_GRAPH;

    spec = *grid_row;
    spec.frames_per_call = plan->frames_per_call;
    if (dfn2_grid_make(&spec, &plan->grid) != DFN2_GRID_OK) return AINR_ERR_GRID;

    ainr_stream_config(family, &plan->grid, NULL, NULL, &scfg);
    if (dfn2_stream_get_mem_size(&scfg, &plan->inner) != 0) return AINR_ERR_POOL;
    if (ainr_layout(plan, NULL, &lay) != 0) return AINR_ERR_POOL;
    plan->total = lay.total;
    return AINR_OK;
}

static int ainr_core_mem_size(const AinrConfig *cfg, AinrFamily family, StreamMemReq *req)
{
    AinrPlan plan;
    int rc;

    if (!req) return AINR_ERR_NULL;
    rc = ainr_plan(cfg, family, &plan);
    if (rc != AINR_OK) return rc;
    req->alignment = AINR_ALIGNMENT;
    req->bytes = (uint64_t)plan.total;
    return AINR_OK;
}

int ainr_get_mem_size(const AinrConfig *cfg, StreamMemReq *req)
{
    return ainr_core_mem_size(cfg, AINR_FAMILY_PCM, req);
}

int ainr_get_mem_size_freq(const AinrConfig *cfg, StreamMemReq *req)
{
    return ainr_core_mem_size(cfg, AINR_FAMILY_FREQ, req);
}

int ainr_get_graph_info(const AinrConfig *cfg, AinrGraphInfo *info)
{
    AinrPlan plan;
    int rc;

    if (!info) return AINR_ERR_NULL;
    memset(info, 0, sizeof *info);
    rc = ainr_plan(cfg, AINR_FAMILY_PCM, &plan);   /* the sizing call's refusals, in its order */
    if (rc != AINR_OK) return rc;
    if (graph_io_expand(plan.graph, &info->ports) != GRAPH_IO_OK) return AINR_ERR_NO_GRAPH;
    info->model_id = plan.model->model_id;
    info->frames = plan.frames_per_call;
    info->n_bins = plan.grid.n_bins;
    info->n_bands = plan.grid.n_erb;
    info->queue_frames = dfn2_prepost_latency_frames(&plan.grid);
    return AINR_OK;
}

/* Shared by both families. Writes *core_out only on success; the pool is zeroed only once every argument check has
 * passed. */
static int ainr_core_init(const AinrConfig *cfg, AinrFamily family, void *pool, size_t pool_bytes,
                          AinrCore **core_out)
{
    AinrPlan plan;
    DFN2StreamConfig scfg;
    AinrLayout lay;
    int rc;

    rc = ainr_plan(cfg, family, &plan);   /* the sizing call's refusals, in its order */
    if (rc != AINR_OK) return rc;
    if (!pool) return AINR_ERR_NULL;
    if (pool_bytes < plan.total) return AINR_ERR_POOL;
    if (((uintptr_t)pool % (uintptr_t)AINR_ALIGNMENT) != 0u) return AINR_ERR_POOL;
    if (!cfg->fb_fwd || !cfg->fb_inv || cfg->n_bands != plan.grid.n_erb) return AINR_ERR_FB_TABLES;

    memset(pool, 0, plan.total);
    if (ainr_layout(&plan, (unsigned char *)pool, &lay) != 0 ||
        lay.total != plan.total)   /* sizing/carve agreement */
        return AINR_ERR_POOL;

    ainr_stream_config(family, &plan.grid, cfg->fb_fwd, cfg->fb_inv, &scfg);
    lay.core->inner = dfn2_stream_init(&scfg, lay.inner_pool, (size_t)plan.inner.bytes, &plan.inner);
    if (!lay.core->inner) return AINR_ERR_FB_TABLES;

    lay.core->grid = plan.grid;
    lay.core->block_open = 0;
    *core_out = lay.core;
    return AINR_OK;
}

/* *ctx is NULL on every refusal; the core pointer converts to the one-member context type. */
int ainr_init(const AinrConfig *cfg, void *pool, size_t pool_bytes, AinrCtx **ctx)
{
    AinrCore *core = NULL;
    int rc;

    if (!ctx) return AINR_ERR_NULL;
    *ctx = NULL;
    rc = ainr_core_init(cfg, AINR_FAMILY_PCM, pool, pool_bytes, &core);
    if (rc == AINR_OK) *ctx = (AinrCtx *)core;
    return rc;
}

int ainr_init_freq(const AinrConfig *cfg, void *pool, size_t pool_bytes, AinrFreqCtx **ctx)
{
    AinrCore *core = NULL;
    int rc;

    if (!ctx) return AINR_ERR_NULL;
    *ctx = NULL;
    rc = ainr_core_init(cfg, AINR_FAMILY_FREQ, pool, pool_bytes, &core);
    if (rc == AINR_OK) *ctx = (AinrFreqCtx *)core;
    return rc;
}

static void ainr_core_reset(AinrCore *c)
{
    dfn2_stream_reset(c->inner);
    c->block_open = 0;
}

void ainr_reset(AinrCtx *ctx) { if (ctx) ainr_core_reset(&ctx->core); }
void ainr_reset_freq(AinrFreqCtx *ctx) { if (ctx) ainr_core_reset(&ctx->core); }

static int ainr_core_set_atten_lim(AinrCore *c, float atten_lim_db)
{
    if (!isfinite(atten_lim_db)) return AINR_ERR_NONFINITE_INPUT;
    return dfn2_stream_set_atten_lim(c->inner, atten_lim_db) == 0 ? AINR_OK : AINR_ERR_SEQUENCE;
}

int ainr_set_atten_lim(AinrCtx *ctx, float atten_lim_db)
{
    return ctx ? ainr_core_set_atten_lim(&ctx->core, atten_lim_db) : AINR_ERR_NULL;
}

int ainr_set_atten_lim_freq(AinrFreqCtx *ctx, float atten_lim_db)
{
    return ctx ? ainr_core_set_atten_lim(&ctx->core, atten_lim_db) : AINR_ERR_NULL;
}

static unsigned int ainr_core_generation(const AinrCore *c)
{
    return dfn2_stream_state_generation(c->inner);
}

unsigned int ainr_state_generation(const AinrCtx *ctx)
{
    return ctx ? ainr_core_generation(&ctx->core) : 0u;
}

unsigned int ainr_state_generation_freq(const AinrFreqCtx *ctx)
{
    return ctx ? ainr_core_generation(&ctx->core) : 0u;
}

/* The block's work: the call's action and, on SUBMIT, the tensors and the state generation; else an all-zero work.
 * Inputs erb [1, 1, win, n_erb] and spec [1, 2, win, df_bins], win = N + 2; outputs erb_mask [1, 1, N, n_erb] and,
 * unless mask_only, coefs [1, N, df_bins, df_order * 2] and alpha [1, 1, N, 1]. */
static void ainr_block_fill(const DFN2Grid *grid, const DFN2HopIO *hio, StreamWork *work)
{
    const unsigned int nn = (unsigned int)grid->frames_per_call, bins = (unsigned int)grid->df_bins;
    const unsigned int erb = (unsigned int)grid->n_erb, win = (unsigned int)grid->input_frames;

    memset(work, 0, sizeof(*work));
    work->action = hio->action;
    if (hio->action != STREAM_WORK_SUBMIT) return;
    stream_set_in(&work->inputs[0], hio->inputs.erb, 1u, 1u, win, erb);
    stream_set_in(&work->inputs[1], hio->inputs.spec, 1u, 2u, win, bins);
    work->input_count = 2;
    stream_set_out(&work->outputs[0], hio->outputs.erb_mask, 1u, 1u, nn, erb);
    work->output_count = 1;
    if (!grid->mask_only) {
        stream_set_out(&work->outputs[1], hio->outputs.coefs, 1u, nn, bins, (unsigned int)grid->df_order * 2u);
        stream_set_out(&work->outputs[2], hio->outputs.alpha, 1u, 1u, nn, 1u);
        work->output_count = 3;
    }
    work->state_generation = hio->state_generation;
}

/* Shared by both families: the sequence gate (AINR_ERR_SEQUENCE), the stream's pre_process / pre_process_freq
 * (non-finite or over-limit input: AINR_ERR_NONFINITE_INPUT before any state moves, no block opened), then the block
 * is open and `work` filled. N == 1 is the per-hop stream (BYPASS on the first mask_lookahead hops); N > 1 one job. */
static int ainr_prepare_work(AinrCore *c, const int16_t *pcm_in, const float *const spectra[4], StreamWork *work)
{
    DFN2HopIO hio;
    int rc;

    if (c->block_open) return AINR_ERR_SEQUENCE;
    if (pcm_in)
        rc = dfn2_stream_pre_process(c->inner, pcm_in, &hio);
    else
        rc = dfn2_stream_pre_process_freq(c->inner, spectra[0], spectra[1], spectra[2], spectra[3], &hio);
    if (rc == STREAM_ERR_RANGE) return AINR_ERR_NONFINITE_INPUT;
    if (rc != 1) return AINR_ERR_SEQUENCE;

    ainr_block_fill(&c->grid, &hio, work);
    c->block_open = 1;
    return AINR_OK;
}

int ainr_preprocess(AinrCtx *ctx, const int16_t *pcm_in, StreamWork *work)
{
    if (!ctx || !pcm_in || !work) return AINR_ERR_NULL;
    return ainr_prepare_work(&ctx->core, pcm_in, NULL, work);
}

int ainr_preprocess_freq(AinrFreqCtx *ctx, const float *est_re, const float *est_im,
                         const float *app_re, const float *app_im, StreamWork *work)
{
    const float *const spectra[4] = { est_re, est_im, app_re, app_im };

    if (!ctx || !est_re || !est_im || !app_re || !app_im || !work) return AINR_ERR_NULL;
    return ainr_prepare_work(&ctx->core, NULL, spectra, work);
}

/* pcm_out (PCM family) or out_re/out_im (_freq family); the unused outputs are NULL. */
static int ainr_core_postprocess(AinrCore *c, int run_status, int16_t *pcm_out, float *out_re, float *out_im)
{
    int rc;

    if (!c->block_open) return AINR_ERR_SEQUENCE;
    c->block_open = 0;
    rc = pcm_out ? dfn2_stream_post_process(c->inner, run_status, pcm_out)
                 : dfn2_stream_post_process_freq(c->inner, run_status, out_re, out_im);
    return rc == 1 ? AINR_OK : AINR_ERR_SEQUENCE;
}

int ainr_postprocess(AinrCtx *ctx, int run_status, int16_t *pcm_out)
{
    if (!ctx || !pcm_out) return AINR_ERR_NULL;
    return ainr_core_postprocess(&ctx->core, run_status, pcm_out, NULL, NULL);
}

int ainr_postprocess_freq(AinrFreqCtx *ctx, int run_status, float *out_re, float *out_im)
{
    if (!ctx || !out_re || !out_im) return AINR_ERR_NULL;
    return ainr_core_postprocess(&ctx->core, run_status, NULL, out_re, out_im);
}

const char *ainr_status_text(int code)
{
    switch (code) {
    case AINR_OK: return "ok";
    case AINR_ERR_NULL: return "NULL argument";
    case AINR_ERR_MODEL_ID: return "model id is 0 or not a model of this library";
    case AINR_ERR_GRID: return "no grid of the model at (sr, fft)";
    case AINR_ERR_IN_HOP: return "hop_in is not a positive multiple of the model hop";
    case AINR_ERR_FRAMES_PER_CALL: return "frames per call beyond the model's maximum";
    case AINR_ERR_POOL: return "pool too small or misaligned";
    case AINR_ERR_SEQUENCE: return "preprocess and postprocess not called in pairs";
    case AINR_ERR_NONFINITE_INPUT: return "non-finite or out-of-range input";
    case AINR_ERR_NO_GRAPH: return "no graph of the model at (sr, fft, N)";
    case AINR_ERR_FB_TABLES: return "filterbank tables missing, of another size or invalid";
    default: return "unknown status";
    }
}
