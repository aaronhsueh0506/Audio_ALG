/* aiaec.h implementation: a block-level (hop_in samples per call) wrapper over deepvqe_stream's and ulcnet_stream's
 * N-generic entries (N model hops per call). graph_io_<model>.h is the only place that knows the model's grids
 * (a (sample_rate, n_fft) with a row) and which N of a grid has a graph, with its ports: every entry refuses an N without
 * one, and aiaec_get_graph_info() reports the ports. Opening the graph and moving tensors are the sample's.
 *
 * One archive holds both models; cfg->model_id (AIAEC_MODEL_ID_*) picks the one a context runs, and every entry refuses
 * 0 or an unknown value with AIAEC_ERR_MODEL_ID before anything else. */

#include "aiaec.h"
#include "aiaec_internal.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "stream_mem.h"

#include "deepvqe_stream.h"
#include "graph_io_deepvqe.h"
#include "ulcnet_stream.h"
#include "graph_io_ulcnet.h"

#define AIAEC_ALIGNMENT 16u

/* The per-model facts: the input kind, the model stream's frames_per_call range and its graph table. */
typedef struct AiaecModelInfo {
    int               model_id;
    AiaecInputKind    input_kind;
    int               max_frames_per_call;
    const GraphIoRow *rows;
    int               row_count;
} AiaecModelInfo;

static const AiaecModelInfo AIAEC_MODELS[] = {
    { AIAEC_MODEL_ID_E2E,    AIAEC_INPUT_MIC_FAR,      DEEPVQE_MODEL_MAX_FRAMES_PER_CALL,
      GRAPH_IO_DEEPVQE_ROWS, GRAPH_IO_ROW_COUNT(GRAPH_IO_DEEPVQE_ROWS) },
    { AIAEC_MODEL_ID_HYBRID, AIAEC_INPUT_RESIDUAL_FAR, ULCNET_MODEL_MAX_FRAMES_PER_CALL,
      GRAPH_IO_ULCNET_ROWS, GRAPH_IO_ROW_COUNT(GRAPH_IO_ULCNET_ROWS) },
};
#define AIAEC_MODEL_ROWS ((int)(sizeof(AIAEC_MODELS) / sizeof(AIAEC_MODELS[0])))

/* The model of an id; NULL for model id 0 or an unknown value. */
static const AiaecModelInfo *aiaec_model_find(int model_id)
{
    int i;
    for (i = 0; i < AIAEC_MODEL_ROWS; ++i)
        if (AIAEC_MODELS[i].model_id == model_id) return &AIAEC_MODELS[i];
    return (const AiaecModelInfo *)0;
}

/* Physical delay span of every grid; D = ceil(0.5 s * sample_rate / hop): 32 at hop 256, 63 at hop 128, 47 at 48 kHz. */
#define AIAEC_MAX_DELAY_SECONDS 0.5f

/* ---------------------------------------------------------------------------------------------
 * Context
 * ------------------------------------------------------------------------------------------- */

/* One core serves both families; the public context types are thin wrappers so a pool or ctx of
 * one family cannot be handed to the other family's entry at compile time. */
typedef enum AiaecFamily { AIAEC_FAMILY_PCM = 0, AIAEC_FAMILY_FREQ = 1 } AiaecFamily;

typedef struct AiaecCore {
    AiaecConfig cfg;       /* cfg.model_id names the model */
    AiaecFamily family;
    int frames_per_call;   /* N */
    int hop;
    int n_bins;
    union {
        struct {
            DeepVqeStream *inner;
            DeepVqeGrid    grid;
        } deepvqe;
        struct {
            UlcnetStream *inner;
            UlcnetGrid    grid;
        } ulcnet;
    } u;
    int block_open;
} AiaecCore;

struct AiaecCtx { AiaecCore core; };
struct AiaecFreqCtx { AiaecCore core; };

/* A configuration resolved for one family: its model and graph row, N, the model's grid and the pool sizes. */
typedef struct AiaecPlan {
    const AiaecModelInfo  *model;
    const GraphIoRow      *graph;
    int                    frames_per_call;
    union {
        DeepVqeGrid deepvqe;
        UlcnetGrid  ulcnet;
    } grid;
    StreamPoolDesc inner;   /* the model stream's own pool, as its get_mem_size gave it */
    size_t total;           /* the AiaecCore header and the inner pool, as aiaec_layout() carves them */
} AiaecPlan;

/* The inner stream's config, the one sizing and init both use; the _freq family's stream carries no framing. No state
 * registration: the accelerator owns its own state copy. */
static void aiaec_deepvqe_stream_cfg(AiaecFamily family, const DeepVqeGrid *grid, DeepVqeStreamConfig *scfg)
{
    memset(scfg, 0, sizeof(*scfg));
    scfg->grid = *grid;
    scfg->freq_only = family == AIAEC_FAMILY_FREQ;
}

static void aiaec_ulcnet_stream_cfg(AiaecFamily family, const UlcnetGrid *grid, UlcnetStreamConfig *scfg)
{
    memset(scfg, 0, sizeof(*scfg));
    scfg->grid = *grid;
    scfg->freq_only = family == AIAEC_FAMILY_FREQ;
}

/* Carves (base != NULL) or sizes (base == NULL) the core header and the inner pool, in that order: the one walk of
 * both, so size and carve cannot disagree. plan->total is the walk's length. */
static int aiaec_layout(AiaecPlan *plan, unsigned char *base, AiaecCore **core_out, void **inner_pool_out)
{
    size_t cursor = 0;
    void *p;

    if (stream_carve(base, &cursor, sizeof(AiaecCore), &p) != 0) return -1;
    if (core_out) *core_out = (AiaecCore *)p;
    if (stream_carve(base, &cursor, (size_t)plan->inner.bytes, &p) != 0) return -1;
    if (inner_pool_out) *inner_pool_out = p;
    plan->total = cursor;
    return 0;
}

/* cfg to its plan for `family`, the checks in aiaec_get_mem_size()'s order: model_id names a model; a graph row of the
 * model at (sr, fft), any N; hop_in a positive multiple of fft / 2; N within the model stream's range; a graph for
 * (sr, fft, N); then the grid and the pool sizes. */
static int aiaec_plan(const AiaecConfig *cfg, AiaecFamily family, AiaecPlan *plan)
{
    int i, model_hop, delay_depth;

    if (!cfg) return AIAEC_ERR_NULL;
    memset(plan, 0, sizeof(*plan));
    plan->model = aiaec_model_find(cfg->model_id);
    if (!plan->model) return AIAEC_ERR_MODEL_ID;

    for (i = 0; i < plan->model->row_count; ++i)
        if (plan->model->rows[i].sample_rate == cfg->sr && plan->model->rows[i].fft == cfg->fft) break;
    if (i == plan->model->row_count) return AIAEC_ERR_GRID;

    model_hop = cfg->fft / 2;
    if (model_hop <= 0 || cfg->hop_in <= 0 || cfg->hop_in % model_hop != 0) return AIAEC_ERR_IN_HOP;
    plan->frames_per_call = cfg->hop_in / model_hop;
    if (plan->frames_per_call > plan->model->max_frames_per_call) return AIAEC_ERR_FRAMES_PER_CALL;
    plan->graph = graph_io_find(plan->model->rows, plan->model->row_count, cfg->sr, cfg->fft, plan->frames_per_call);
    if (!plan->graph) return AIAEC_ERR_NO_GRAPH;
    delay_depth = (int)ceilf(AIAEC_MAX_DELAY_SECONDS * (float)cfg->sr / (float)model_hop);

    switch (cfg->model_id) {
    case AIAEC_MODEL_ID_E2E: {
        DeepVqeGridSpec spec;
        DeepVqeStreamConfig scfg;

        memset(&spec, 0, sizeof(spec));
        spec.sample_rate = cfg->sr;
        spec.n_fft = cfg->fft;
        spec.delay_depth = delay_depth;
        spec.frames_per_call = plan->frames_per_call;
        if (deepvqe_grid_make(&spec, &plan->grid.deepvqe) != DEEPVQE_GRID_OK) return AIAEC_ERR_GRID;
        aiaec_deepvqe_stream_cfg(family, &plan->grid.deepvqe, &scfg);
        if (deepvqe_stream_get_mem_size(&scfg, &plan->inner) != 0) return AIAEC_ERR_POOL;
        break;
    }
    case AIAEC_MODEL_ID_HYBRID: {
        UlcnetGridSpec spec;
        UlcnetStreamConfig scfg;

        memset(&spec, 0, sizeof(spec));
        spec.sample_rate = cfg->sr;
        spec.n_fft = cfg->fft;
        spec.delay_depth = delay_depth;
        spec.frames_per_call = plan->frames_per_call;
        if (ulcnet_grid_make(&spec, &plan->grid.ulcnet) != ULCNET_GRID_OK) return AIAEC_ERR_GRID;
        aiaec_ulcnet_stream_cfg(family, &plan->grid.ulcnet, &scfg);
        if (ulcnet_stream_get_mem_size(&scfg, &plan->inner) != 0) return AIAEC_ERR_POOL;
        break;
    }
    default:
        return AIAEC_ERR_MODEL_ID;   /* a table row without a stream here */
    }
    if (aiaec_layout(plan, (unsigned char *)0, (AiaecCore **)0, (void **)0) != 0) return AIAEC_ERR_POOL;
    return AIAEC_OK;
}

static int aiaec_core_mem_size(const AiaecConfig *cfg, AiaecFamily family, StreamMemReq *req)
{
    AiaecPlan plan;
    int status;

    if (!req) return AIAEC_ERR_NULL;
    status = aiaec_plan(cfg, family, &plan);
    if (status != AIAEC_OK) return status;

    req->alignment = AIAEC_ALIGNMENT;
    req->bytes = (uint64_t)plan.total;
    return AIAEC_OK;
}

static int aiaec_core_init(const AiaecConfig *cfg, AiaecFamily family, void *pool, size_t pool_bytes,
                           AiaecCore **core_out)
{
    AiaecPlan plan;
    AiaecCore *core = (AiaecCore *)0;
    void *inner_pool = (void *)0;
    int status;

    status = aiaec_plan(cfg, family, &plan);   /* aiaec_get_mem_size()'s refusals, in its order */
    if (status != AIAEC_OK) return status;
    if (!pool) return AIAEC_ERR_NULL;
    if (pool_bytes < plan.total) return AIAEC_ERR_POOL;
    if (((uintptr_t)pool % (uintptr_t)AIAEC_ALIGNMENT) != 0u) return AIAEC_ERR_POOL;

    memset(pool, 0, plan.total);
    if (aiaec_layout(&plan, (unsigned char *)pool, &core, &inner_pool) != 0) return AIAEC_ERR_POOL;

    switch (cfg->model_id) {
    case AIAEC_MODEL_ID_E2E: {
        DeepVqeStreamConfig scfg;

        aiaec_deepvqe_stream_cfg(family, &plan.grid.deepvqe, &scfg);
        core->u.deepvqe.inner = deepvqe_stream_init(&scfg, inner_pool, (size_t)plan.inner.bytes, &plan.inner);
        if (!core->u.deepvqe.inner) return AIAEC_ERR_POOL;
        core->u.deepvqe.grid = plan.grid.deepvqe;
        core->hop = plan.grid.deepvqe.hop;
        core->n_bins = plan.grid.deepvqe.n_bins;
        break;
    }
    case AIAEC_MODEL_ID_HYBRID: {
        UlcnetStreamConfig scfg;

        aiaec_ulcnet_stream_cfg(family, &plan.grid.ulcnet, &scfg);
        core->u.ulcnet.inner = ulcnet_stream_init(&scfg, inner_pool, (size_t)plan.inner.bytes, &plan.inner);
        if (!core->u.ulcnet.inner) return AIAEC_ERR_POOL;
        core->u.ulcnet.grid = plan.grid.ulcnet;
        core->hop = plan.grid.ulcnet.hop;
        core->n_bins = plan.grid.ulcnet.n_bins;
        break;
    }
    default:
        return AIAEC_ERR_MODEL_ID;
    }

    core->cfg = *cfg;
    core->family = family;
    core->frames_per_call = plan.frames_per_call;
    core->block_open = 0;
    *core_out = core;
    return AIAEC_OK;
}

static void aiaec_core_reset(AiaecCore *core)
{
    if (!core) return;
    switch (core->cfg.model_id) {
    case AIAEC_MODEL_ID_E2E: deepvqe_stream_reset(core->u.deepvqe.inner); break;
    case AIAEC_MODEL_ID_HYBRID: ulcnet_stream_reset(core->u.ulcnet.inner); break;
    default: break;
    }
    core->block_open = 0;
}

static unsigned int aiaec_core_generation(const AiaecCore *core)
{
    if (!core) return 0u;
    switch (core->cfg.model_id) {
    case AIAEC_MODEL_ID_E2E: return deepvqe_stream_state_generation(core->u.deepvqe.inner);
    case AIAEC_MODEL_ID_HYBRID: return ulcnet_stream_state_generation(core->u.ulcnet.inner);
    default: return 0u;
    }
}

int aiaec_init(const AiaecConfig *cfg, void *pool, size_t pool_bytes, AiaecCtx **ctx)
{
    AiaecCore *core = (AiaecCore *)0;
    int rc;

    if (!ctx) return AIAEC_ERR_NULL;
    *ctx = (AiaecCtx *)0;
    rc = aiaec_core_init(cfg, AIAEC_FAMILY_PCM, pool, pool_bytes, &core);
    if (rc == AIAEC_OK) *ctx = (AiaecCtx *)core;
    return rc;
}

int aiaec_init_freq(const AiaecConfig *cfg, void *pool, size_t pool_bytes, AiaecFreqCtx **ctx)
{
    AiaecCore *core = (AiaecCore *)0;
    int rc;

    if (!ctx) return AIAEC_ERR_NULL;
    *ctx = (AiaecFreqCtx *)0;
    rc = aiaec_core_init(cfg, AIAEC_FAMILY_FREQ, pool, pool_bytes, &core);
    if (rc == AIAEC_OK) *ctx = (AiaecFreqCtx *)core;
    return rc;
}

int aiaec_get_mem_size(const AiaecConfig *cfg, StreamMemReq *req)
{
    return aiaec_core_mem_size(cfg, AIAEC_FAMILY_PCM, req);
}

int aiaec_get_mem_size_freq(const AiaecConfig *cfg, StreamMemReq *req)
{
    return aiaec_core_mem_size(cfg, AIAEC_FAMILY_FREQ, req);
}

int aiaec_get_graph_info(const AiaecConfig *cfg, AiaecGraphInfo *info)
{
    AiaecPlan plan;
    int rc;

    if (!info) return AIAEC_ERR_NULL;
    memset(info, 0, sizeof *info);
    rc = aiaec_plan(cfg, AIAEC_FAMILY_PCM, &plan);   /* the sizing call's refusals, in its order */
    if (rc != AIAEC_OK) return rc;
    if (graph_io_expand(plan.graph, &info->ports) != GRAPH_IO_OK) return AIAEC_ERR_NO_GRAPH;
    info->model_id = cfg->model_id;
    info->frames = plan.frames_per_call;
    info->input_kind = plan.model->input_kind;
    return AIAEC_OK;
}

void aiaec_reset(AiaecCtx *ctx) { if (ctx) aiaec_core_reset(&ctx->core); }
void aiaec_reset_freq(AiaecFreqCtx *ctx) { if (ctx) aiaec_core_reset(&ctx->core); }

unsigned int aiaec_state_generation(const AiaecCtx *ctx) { return ctx ? aiaec_core_generation(&ctx->core) : 0u; }
unsigned int aiaec_state_generation_freq(const AiaecFreqCtx *ctx) { return ctx ? aiaec_core_generation(&ctx->core) : 0u; }

/* ---------------------------------------------------------------------------------------------
 * StreamWork views: the per-hop signal and head tensors, in graph order.
 * ------------------------------------------------------------------------------------------- */

/* mic/far are [1, 2 (real plane, imaginary plane), N, n_bins]; the CCM taps are
 * [1, N, n_bins, TIME_ORDER * FREQ_TAPS * 2], oldest frame first along the second axis. */
static void aiaec_block_fill_deepvqe(const DeepVqeGrid *grid, const DeepVqeHopIO *io, StreamWork *work)
{
    const unsigned int nn = (unsigned int)grid->frames_per_call, bins = (unsigned int)grid->n_bins;

    memset(work, 0, sizeof(*work));
    work->action = STREAM_WORK_SUBMIT;
    stream_set_in(&work->inputs[0], io->inputs.mic, 1u, 2u, nn, bins);
    stream_set_in(&work->inputs[1], io->inputs.far, 1u, 2u, nn, bins);
    work->input_count = 2;
    stream_set_out(&work->outputs[0], io->outputs.taps, 1u, nn, bins, (unsigned int)(DEEPVQE_TIME_ORDER * DEEPVQE_FREQ_TAPS * 2));
    work->output_count = 1;
    work->state_generation = io->state_generation;
}

/* Four signals [1, 1, N, n_bins] (error_mag, far_mag, error_cos, error_sin; N frames, oldest first); at N > 1 a
 * fifth, frame_reset [1, 1, 1, N], the last signal; one head, the complex mask planar [1, 2, N, n_bins] (the real
 * plane of all N frames, then the imaginary). A BYPASS hop (N = 1 event) is an all-zero work. */
static void aiaec_block_fill_ulcnet(const UlcnetGrid *grid, const UlcnetHopIO *io, StreamWork *work)
{
    const unsigned int nn = (unsigned int)grid->frames_per_call, bins = (unsigned int)grid->n_bins;

    memset(work, 0, sizeof(*work));
    if (io->action == STREAM_WORK_BYPASS) return;
    work->action = STREAM_WORK_SUBMIT;
    stream_set_in(&work->inputs[0], io->inputs.error_mag, 1u, 1u, nn, bins);
    stream_set_in(&work->inputs[1], io->inputs.far_mag, 1u, 1u, nn, bins);
    stream_set_in(&work->inputs[2], io->inputs.error_cos, 1u, 1u, nn, bins);
    stream_set_in(&work->inputs[3], io->inputs.error_sin, 1u, 1u, nn, bins);
    work->input_count = 4;
    if (nn > 1u) stream_set_in(&work->inputs[work->input_count++], io->inputs.frame_reset, 1u, 1u, 1u, nn);
    stream_set_out(&work->outputs[0], io->outputs.output, 1u, 2u, nn, bins);
    work->output_count = 1;
    work->state_generation = io->state_generation;
}

/* ---------------------------------------------------------------------------------------------
 * Block entries
 * ------------------------------------------------------------------------------------------- */

/* The per-model open helpers: `pin` (PCM in) or `fin` (spectra in) is non-NULL, the other NULL. The kind, size and NULL
 * gates run here; the stream refuses a non-finite or over-limit input (STREAM_ERR_RANGE) before it moves. On AIAEC_OK
 * the stream's call is open and `work` is filled. */
static int aiaec_open_deepvqe(AiaecCore *c, const AiaecInput *pin, const AiaecFreqInput *fin, StreamWork *work)
{
    const AiaecInputKind kind = pin ? pin->kind : fin->kind;
    const int count = pin ? pin->samples : fin->frames;
    const int want = pin ? c->cfg.hop_in : c->frames_per_call;
    DeepVqeHopIO hio;
    int rc;

    if (kind != AIAEC_INPUT_MIC_FAR) return AIAEC_ERR_INPUT_KIND;
    if (count != want) return AIAEC_ERR_INPUT_SIZE;
    if (pin ? (!pin->u.mic_far.mic_in || !pin->u.mic_far.far_in)
            : (!fin->u.mic_far.mic_re || !fin->u.mic_far.mic_im || !fin->u.mic_far.far_re || !fin->u.mic_far.far_im))
        return AIAEC_ERR_NULL;

    if (pin)
        rc = deepvqe_stream_pre_process(c->u.deepvqe.inner, pin->u.mic_far.mic_in, pin->u.mic_far.far_in, &hio);
    else
        rc = deepvqe_stream_pre_process_freq(c->u.deepvqe.inner, fin->u.mic_far.mic_re, fin->u.mic_far.mic_im,
                                             fin->u.mic_far.far_re, fin->u.mic_far.far_im, &hio);
    if (rc == STREAM_ERR_RANGE) return AIAEC_ERR_NONFINITE_INPUT;
    if (rc != 1) return AIAEC_ERR_SEQUENCE;

    aiaec_block_fill_deepvqe(&c->u.deepvqe.grid, &hio, work);
    return AIAEC_OK;
}

static int aiaec_open_ulcnet(AiaecCore *c, const AiaecInput *pin, const AiaecFreqInput *fin, StreamWork *work)
{
    const AiaecInputKind kind = pin ? pin->kind : fin->kind;
    const int count = pin ? pin->samples : fin->frames;
    const int want = pin ? c->cfg.hop_in : c->frames_per_call;
    const AiaecAlignEvent *events = pin ? pin->u.residual_far.events : fin->u.residual_far.events;
    const int event_count = pin ? pin->u.residual_far.event_count : fin->u.residual_far.event_count;
    UlcnetStreamEvent stream_events[ULCNET_MODEL_MAX_FRAMES_PER_CALL];
    UlcnetHopIO hio;
    int k, rc;

    if (kind != AIAEC_INPUT_RESIDUAL_FAR) return AIAEC_ERR_INPUT_KIND;
    if (count != want) return AIAEC_ERR_INPUT_SIZE;
    if (event_count != c->frames_per_call) return AIAEC_ERR_INPUT_SIZE;
    if (!events) return AIAEC_ERR_NULL;
    if (pin ? (!pin->u.residual_far.residual_in || !pin->u.residual_far.far_in)
            : (!fin->u.residual_far.err_re || !fin->u.residual_far.err_im || !fin->u.residual_far.far_re ||
               !fin->u.residual_far.far_im))
        return AIAEC_ERR_NULL;

    for (k = 0; k < event_count; ++k) {
        stream_events[k].changed = events[k].changed;
        stream_events[k].solid = events[k].solid;
    }
    if (pin)
        rc = ulcnet_stream_pre_process(c->u.ulcnet.inner, pin->u.residual_far.residual_in, pin->u.residual_far.far_in,
                                       stream_events, &hio);
    else
        rc = ulcnet_stream_pre_process_freq(c->u.ulcnet.inner, fin->u.residual_far.err_re, fin->u.residual_far.err_im,
                                            fin->u.residual_far.far_re, fin->u.residual_far.far_im, stream_events, &hio);
    if (rc == STREAM_ERR_RANGE) return AIAEC_ERR_NONFINITE_INPUT;
    if (rc != 1) return AIAEC_ERR_SEQUENCE;

    aiaec_block_fill_ulcnet(&c->u.ulcnet.grid, &hio, work);
    return AIAEC_OK;
}

/* Shared by both families: the sequence gate, the model's open helper, then the block is open. */
static int aiaec_prepare_work(AiaecCore *c, const AiaecInput *pin, const AiaecFreqInput *fin, StreamWork *work)
{
    int rc;

    if (c->block_open) return AIAEC_ERR_SEQUENCE;
    switch (c->cfg.model_id) {
    case AIAEC_MODEL_ID_E2E: rc = aiaec_open_deepvqe(c, pin, fin, work); break;
    case AIAEC_MODEL_ID_HYBRID: rc = aiaec_open_ulcnet(c, pin, fin, work); break;
    default: return AIAEC_ERR_MODEL_ID;   /* init admits no other model */
    }
    if (rc == AIAEC_OK) c->block_open = 1;
    return rc;
}

int aiaec_precheck(const AiaecCtx *ctx, AiaecInputKind kind, int samples, int event_count)
{
    const AiaecCore *c;
    const AiaecModelInfo *model;

    if (!ctx) return AIAEC_ERR_NULL;
    c = &ctx->core;
    model = aiaec_model_find(c->cfg.model_id);
    if (c->block_open) return AIAEC_ERR_SEQUENCE;
    if (!model || kind != model->input_kind) return AIAEC_ERR_INPUT_KIND;
    if (samples != c->cfg.hop_in) return AIAEC_ERR_INPUT_SIZE;
    if (kind == AIAEC_INPUT_RESIDUAL_FAR && event_count != c->frames_per_call) return AIAEC_ERR_INPUT_SIZE;
    return AIAEC_OK;
}

int aiaec_preprocess(AiaecCtx *ctx, const AiaecInput *input, StreamWork *work)
{
    if (!ctx || !input || !work) return AIAEC_ERR_NULL;
    return aiaec_prepare_work(&ctx->core, input, (const AiaecFreqInput *)0, work);
}

int aiaec_preprocess_freq(AiaecFreqCtx *ctx, const AiaecFreqInput *input, StreamWork *work)
{
    if (!ctx || !input || !work) return AIAEC_ERR_NULL;
    return aiaec_prepare_work(&ctx->core, (const AiaecInput *)0, input, work);
}

/* pcm_out (PCM family) or out_re/out_im (_freq family); the unused outputs are NULL. */
static int aiaec_core_postprocess(AiaecCore *c, int run_status, int16_t *pcm_out, float *out_re, float *out_im)
{
    int rc;

    if (!c->block_open) return AIAEC_ERR_SEQUENCE;
    c->block_open = 0;

    switch (c->cfg.model_id) {
    case AIAEC_MODEL_ID_E2E:
        rc = pcm_out ? deepvqe_stream_post_process(c->u.deepvqe.inner, run_status, pcm_out)
                     : deepvqe_stream_post_process_freq(c->u.deepvqe.inner, run_status, out_re, out_im);
        break;
    case AIAEC_MODEL_ID_HYBRID:   /* the stream ignores run_status on a BYPASS block */
        rc = pcm_out ? ulcnet_stream_post_process(c->u.ulcnet.inner, run_status, pcm_out)
                     : ulcnet_stream_post_process_freq(c->u.ulcnet.inner, run_status, out_re, out_im);
        break;
    default:
        return AIAEC_ERR_MODEL_ID;
    }
    return rc == 1 ? AIAEC_OK : AIAEC_ERR_SEQUENCE;
}

int aiaec_postprocess(AiaecCtx *ctx, int run_status, int16_t *pcm_out)
{
    if (!ctx || !pcm_out) return AIAEC_ERR_NULL;
    return aiaec_core_postprocess(&ctx->core, run_status, pcm_out, (float *)0, (float *)0);
}

int aiaec_postprocess_freq(AiaecFreqCtx *ctx, int run_status, float *out_re, float *out_im)
{
    if (!ctx || !out_re || !out_im) return AIAEC_ERR_NULL;
    return aiaec_core_postprocess(&ctx->core, run_status, (int16_t *)0, out_re, out_im);
}

const char *aiaec_status_text(int code)
{
    switch (code) {
    case AIAEC_OK: return "ok";
    case AIAEC_ERR_NULL: return "NULL argument";
    case AIAEC_ERR_MODEL_ID: return "model id is NONE or not a model of this library";
    case AIAEC_ERR_GRID: return "no grid of the model at (sr, fft)";
    case AIAEC_ERR_IN_HOP: return "hop_in is not a positive multiple of the model hop";
    case AIAEC_ERR_FRAMES_PER_CALL: return "frames per call beyond the model's maximum";
    case AIAEC_ERR_POOL: return "pool too small or misaligned";
    case AIAEC_ERR_SEQUENCE: return "preprocess and postprocess not called in pairs";
    case AIAEC_ERR_INPUT_KIND: return "input kind does not match the model";
    case AIAEC_ERR_INPUT_SIZE: return "input samples or event count do not match the configuration";
    case AIAEC_ERR_NONFINITE_INPUT: return "non-finite or out-of-range input";
    case AIAEC_ERR_NO_GRAPH: return "no graph of the model at (sr, fft, N)";
    default: return "unknown status";
    }
}
