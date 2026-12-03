/* aiaec.h implementation: a block-level (hop_in samples per call) wrapper over deepvqe_stream's and
 * ulcnet_stream's packet APIs (N model hops per call). The catalog below is the only place that knows which
 * (model, sample_rate, n_fft) grids exist; graph_io_<model>.h holds which (grid, N) has a graph and its ports, which
 * aiaec_get_graph_info() reports. Opening the file and moving tensors are the sample's.
 *
 * One archive holds both models; cfg->model_id (AIAEC_MODEL_ID_*) picks the one a context runs, and every entry refuses
 * AIAEC_MODEL_ID_NONE or an unknown value with AIAEC_ERR_MODEL_ID before anything else. */

#include "aiaec.h"
#include "aiaec_internal.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "stream_mem.h"

#include "deepvqe_stream.h"
#include "deepvqe_prepost.h"
#include "graph_io_deepvqes.h"
#include "ulcnet_stream.h"
#include "graph_io_alignulcnet.h"

/* The per-model facts: the input kind, the model stream's frames_per_call range and its graph table. */
typedef struct AiaecModelInfo {
    int            model_id;
    AiaecInputKind input_kind;
    int            max_frames_per_call;
    int          (*graph_find)(int sr, int fft, int n, GraphIoConfig *g);
} AiaecModelInfo;

static const AiaecModelInfo AIAEC_MODELS[] = {
    { AIAEC_MODEL_ID_E2E,    AIAEC_INPUT_MIC_FAR,      DEEPVQE_MODEL_MAX_FRAMES_PER_CALL,   graph_io_deepvqes_find },
    { AIAEC_MODEL_ID_HYBRID, AIAEC_INPUT_RESIDUAL_FAR, ULCNET_MODEL_IO_MAX_FRAMES_PER_CALL, graph_io_alignulcnet_find },
};
#define AIAEC_MODEL_ROWS ((int)(sizeof(AIAEC_MODELS) / sizeof(AIAEC_MODELS[0])))

/* The model of an id; NULL for AIAEC_MODEL_ID_NONE or an unknown value. */
static const AiaecModelInfo *aiaec_model_find(int model_id)
{
    int i;
    for (i = 0; i < AIAEC_MODEL_ROWS; ++i)
        if (AIAEC_MODELS[i].model_id == model_id) return &AIAEC_MODELS[i];
    return (const AiaecModelInfo *)0;
}

typedef struct AiaecModelEntry {
    int model_id;
    int sample_rate, n_fft;
} AiaecModelEntry;

/* Physical delay span of every grid; D = ceil(0.5 s * sample_rate / hop): 32 at hop 256, 63 at hop 128, 47 at 48 kHz. */
#define AIAEC_MAX_DELAY_SECONDS 0.5f

static const AiaecModelEntry AIAEC_CATALOG[] = {
    { AIAEC_MODEL_ID_E2E,    16000, 256 },
    { AIAEC_MODEL_ID_E2E,    16000, 512 },
    { AIAEC_MODEL_ID_E2E,    48000, 1024 },
    { AIAEC_MODEL_ID_HYBRID, 16000, 256 },
    { AIAEC_MODEL_ID_HYBRID, 16000, 512 },
    { AIAEC_MODEL_ID_HYBRID, 48000, 1024 },
};
#define AIAEC_CATALOG_ROWS ((int)(sizeof(AIAEC_CATALOG) / sizeof(AIAEC_CATALOG[0])))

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
        } align;
    } u;
    int block_open;
} AiaecCore;

struct AiaecCtx { AiaecCore core; };
struct AiaecFreqCtx { AiaecCore core; };

/* A configuration resolved for one family: its model and catalog row, N, the model's grid and the pool sizes. */
typedef struct AiaecPlan {
    const AiaecModelInfo  *model;
    const AiaecModelEntry *entry;
    int                    n;
    union {
        DeepVqeGrid deepvqe;
        UlcnetGrid  align;
    } grid;
    size_t inner_bytes;   /* the model stream's own pool */
    size_t total;         /* the AiaecCore header and the inner pool, as aiaec_layout() carves them */
} AiaecPlan;

/* The inner stream's config, the one sizing and init both use; the _freq family's stream carries no framing. */
static void aiaec_deepvqe_stream_cfg(AiaecFamily family, const DeepVqeGrid *grid, DeepVqeStreamConfig *scfg)
{
    memset(scfg, 0, sizeof(*scfg));
    scfg->grid = *grid;
    scfg->freq_only = family == AIAEC_FAMILY_FREQ;
}

/* As aiaec_deepvqe_stream_cfg(); no state registration: the accelerator owns its own state copy. */
static void aiaec_ulcnet_stream_cfg(AiaecFamily family, const UlcnetGrid *grid, int n, UlcnetStreamConfig *ucfg)
{
    memset(ucfg, 0, sizeof(*ucfg));
    ucfg->grid = *grid;
    ucfg->frames_per_call = n;
    ucfg->freq_only = family == AIAEC_FAMILY_FREQ;
}

/* Carves (base != NULL) or sizes (base == NULL) the core header and the inner pool, in that order: the one walk of
 * both, so size and carve cannot disagree. plan->total is the walk's length. */
static int aiaec_layout(AiaecPlan *plan, unsigned char *base, AiaecCore **core_out, void **inner_pool_out)
{
    size_t cursor = 0;
    void *p;

    if (stream_carve(base, &cursor, sizeof(AiaecCore), &p) != 0) return -1;
    if (core_out) *core_out = (AiaecCore *)p;
    if (stream_carve(base, &cursor, plan->inner_bytes, &p) != 0) return -1;
    if (inner_pool_out) *inner_pool_out = p;
    plan->total = cursor;
    return 0;
}

/* cfg to its plan for `family`, the checks in aiaec_get_mem_size()'s order: model_id names a model; a (model, sr, fft)
 * row; hop_in a positive multiple of fft / 2; N within the model stream's range; then the grid and the pool sizes. */
static int aiaec_plan(const AiaecConfig *cfg, AiaecFamily family, AiaecPlan *plan)
{
    int i, model_hop, delay_depth;

    if (!cfg) return AIAEC_ERR_NULL;
    memset(plan, 0, sizeof(*plan));
    plan->model = aiaec_model_find(cfg->model_id);
    if (!plan->model) return AIAEC_ERR_MODEL_ID;

    for (i = 0; i < AIAEC_CATALOG_ROWS; ++i) {
        if (AIAEC_CATALOG[i].model_id == cfg->model_id &&
            AIAEC_CATALOG[i].sample_rate == cfg->sr && AIAEC_CATALOG[i].n_fft == cfg->fft) {
            plan->entry = &AIAEC_CATALOG[i];
            break;
        }
    }
    if (!plan->entry) return AIAEC_ERR_GRID;

    model_hop = cfg->fft / 2;
    if (model_hop <= 0 || cfg->hop_in <= 0 || cfg->hop_in % model_hop != 0) return AIAEC_ERR_IN_HOP;
    plan->n = cfg->hop_in / model_hop;
    if (plan->n > plan->model->max_frames_per_call) return AIAEC_ERR_FRAMES_PER_CALL;
    delay_depth = (int)ceilf(AIAEC_MAX_DELAY_SECONDS * (float)plan->entry->sample_rate / (float)model_hop);

    if (cfg->model_id == AIAEC_MODEL_ID_E2E) {
        DeepVqeGridSpec spec;
        DeepVqeStreamConfig scfg;
        DeepVqeStreamMemReq sreq;

        memset(&spec, 0, sizeof(spec));
        spec.sample_rate = plan->entry->sample_rate;
        spec.n_fft = plan->entry->n_fft;
        spec.delay_depth = delay_depth;
        spec.frames_per_call = plan->n;
        if (deepvqe_grid_make(&plan->grid.deepvqe, &spec) != DEEPVQE_GRID_OK) return AIAEC_ERR_GRID;
        aiaec_deepvqe_stream_cfg(family, &plan->grid.deepvqe, &scfg);
        if (deepvqe_stream_get_mem_size(&scfg, &sreq) != 0) return AIAEC_ERR_POOL;
        plan->inner_bytes = (size_t)sreq.bytes;
    } else if (cfg->model_id == AIAEC_MODEL_ID_HYBRID) {
        /* UlcnetGrid has no frames_per_call: N is purely a block concept of this layer for this model. */
        UlcnetGridSpec spec;
        UlcnetStreamConfig ucfg;
        UlcnetStreamMemReq ureq;

        memset(&spec, 0, sizeof(spec));
        spec.sample_rate = plan->entry->sample_rate;
        spec.n_fft = plan->entry->n_fft;
        spec.delay_depth = delay_depth;
        if (ulcnet_grid_make(&plan->grid.align, &spec) != ULCNET_GRID_OK) return AIAEC_ERR_GRID;
        aiaec_ulcnet_stream_cfg(family, &plan->grid.align, plan->n, &ucfg);
        if (ulcnet_stream_get_mem_size(&ucfg, &ureq) != 0) return AIAEC_ERR_POOL;
        plan->inner_bytes = (size_t)ureq.bytes;
    } else {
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

    status = aiaec_plan(cfg, family, &plan);   /* NULL cfg, the model, the grid, hop_in, N: as aiaec_get_mem_size() */
    if (status != AIAEC_OK) return status;
    if (!pool) return AIAEC_ERR_NULL;
    if (pool_bytes < plan.total) return AIAEC_ERR_POOL;
    if (((uintptr_t)pool % (uintptr_t)AIAEC_ALIGNMENT) != 0u) return AIAEC_ERR_POOL;

    memset(pool, 0, plan.total);
    if (aiaec_layout(&plan, (unsigned char *)pool, &core, &inner_pool) != 0) return AIAEC_ERR_POOL;

    if (cfg->model_id == AIAEC_MODEL_ID_E2E) {
        DeepVqeStreamConfig scfg;

        aiaec_deepvqe_stream_cfg(family, &plan.grid.deepvqe, &scfg);
        core->u.deepvqe.inner = deepvqe_stream_init(&scfg, inner_pool, plan.inner_bytes);
        if (!core->u.deepvqe.inner) return AIAEC_ERR_POOL;
        core->u.deepvqe.grid = plan.grid.deepvqe;
        core->hop = plan.grid.deepvqe.hop;
        core->n_bins = plan.grid.deepvqe.n_bins;
    } else {   /* AIAEC_MODEL_ID_HYBRID: the plan admits no other model */
        UlcnetStreamConfig ucfg;

        aiaec_ulcnet_stream_cfg(family, &plan.grid.align, plan.n, &ucfg);
        core->u.align.inner = ulcnet_stream_init(&ucfg, inner_pool, plan.inner_bytes);
        if (!core->u.align.inner) return AIAEC_ERR_POOL;
        core->u.align.grid = plan.grid.align;
        core->hop = plan.grid.align.hop;
        core->n_bins = plan.grid.align.n_bins;
    }

    core->cfg = *cfg;
    core->family = family;
    core->frames_per_call = plan.n;
    core->block_open = 0;
    *core_out = core;
    return AIAEC_OK;
}

static void aiaec_core_reset(AiaecCore *core)
{
    if (!core) return;
    if (core->cfg.model_id == AIAEC_MODEL_ID_E2E)
        deepvqe_stream_reset(core->u.deepvqe.inner);
    else
        ulcnet_stream_reset(core->u.align.inner);
    core->block_open = 0;
}

static unsigned int aiaec_core_generation(const AiaecCore *core)
{
    if (!core) return 0u;
    if (core->cfg.model_id == AIAEC_MODEL_ID_E2E) return deepvqe_stream_state_generation(core->u.deepvqe.inner);
    return (unsigned int)ulcnet_stream_state_generation(core->u.align.inner);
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
    GraphIoConfig g;
    int rc;

    if (!info) return AIAEC_ERR_NULL;
    memset(info, 0, sizeof *info);
    rc = aiaec_plan(cfg, AIAEC_FAMILY_PCM, &plan);   /* the sizing call's refusals, in its order */
    if (rc != AIAEC_OK) return rc;
    if (plan.model->graph_find(cfg->sr, cfg->fft, plan.n, &g) != GRAPH_IO_OK) return AIAEC_ERR_NO_GRAPH;
    info->file = g.file;
    info->model_id = cfg->model_id;
    info->frames = plan.n;
    info->input_kind = plan.model->input_kind;
    info->ports = g.wiring;
    return AIAEC_OK;
}

void aiaec_reset(AiaecCtx *ctx) { if (ctx) aiaec_core_reset(&ctx->core); }
void aiaec_reset_freq(AiaecFreqCtx *ctx) { if (ctx) aiaec_core_reset(&ctx->core); }

unsigned int aiaec_state_generation(const AiaecCtx *ctx) { return ctx ? aiaec_core_generation(&ctx->core) : 0u; }
unsigned int aiaec_state_generation_freq(const AiaecFreqCtx *ctx) { return ctx ? aiaec_core_generation(&ctx->core) : 0u; }

/* ---------------------------------------------------------------------------------------------
 * StreamWork views: the per-hop signal and head tensors, in graph order.
 * ------------------------------------------------------------------------------------------- */

static void aiaec_set_in(StreamTensorIn *t, const float *data, unsigned int b, unsigned int c, unsigned int h,
                         unsigned int w)
{
    t->data = data;
    t->elements = (size_t)b * c * h * w;
    t->b = b; t->c = c; t->h = h; t->w = w;
}

static void aiaec_set_out(StreamTensorOut *t, float *data, unsigned int b, unsigned int c, unsigned int h,
                          unsigned int w)
{
    t->data = data;
    t->elements = (size_t)b * c * h * w;
    t->b = b; t->c = c; t->h = h; t->w = w;
}

/* mic/far are [1, 2 (real plane, imaginary plane), N, n_bins]; the CCM taps are
 * [1, N, n_bins, TIME_ORDER * FREQ_TAPS * 2], oldest frame first along the second axis. */
static void aiaec_block_fill_deepvqe(const DeepVqeGrid *grid, const DeepVqePrepostInputs *in,
                                     const DeepVqePrepostOutputs *out, unsigned int generation,
                                     StreamWork *work)
{
    const unsigned int nn = (unsigned int)grid->frames_per_call, bins = (unsigned int)grid->n_bins;

    memset(work, 0, sizeof(*work));
    work->action = STREAM_WORK_SUBMIT;
    aiaec_set_in(&work->inputs[0], in->mic, 1u, 2u, nn, bins);
    aiaec_set_in(&work->inputs[1], in->far, 1u, 2u, nn, bins);
    work->input_count = 2;
    aiaec_set_out(&work->outputs[0], out->taps, 1u, nn, bins, (unsigned int)(DEEPVQE_TIME_ORDER * DEEPVQE_FREQ_TAPS * 2));
    work->output_count = 1;
    work->state_generation = generation;
}

/* Four signals [1, 1, N, n_bins] (error_mag, far_mag, error_cos, error_sin; N frames, oldest first); at N > 1 a
 * fifth, frame_reset [1, 1, 1, N], the last signal; one head, the complex mask planar [1, 2, N, n_bins] (the real
 * plane of all N frames, then the imaginary). */
static void aiaec_block_fill_align(const UlcnetGrid *grid, int n, const UlcnetModelIoInputs *in,
                                   const UlcnetModelIoOutputs *out, uint32_t generation,
                                   StreamWork *work)
{
    const unsigned int nn = (unsigned int)n, bins = (unsigned int)grid->n_bins;

    memset(work, 0, sizeof(*work));
    work->action = STREAM_WORK_SUBMIT;
    aiaec_set_in(&work->inputs[0], in->error_mag, 1u, 1u, nn, bins);
    aiaec_set_in(&work->inputs[1], in->far_mag, 1u, 1u, nn, bins);
    aiaec_set_in(&work->inputs[2], in->error_cos, 1u, 1u, nn, bins);
    aiaec_set_in(&work->inputs[3], in->error_sin, 1u, 1u, nn, bins);
    work->input_count = 4;
    if (n > 1) aiaec_set_in(&work->inputs[work->input_count++], in->frame_reset, 1u, 1u, 1u, nn);
    aiaec_set_out(&work->outputs[0], out->output, 1u, 2u, nn, bins);
    work->output_count = 1;
    work->state_generation = (unsigned int)generation;
}

/* ---------------------------------------------------------------------------------------------
 * Block entries
 * ------------------------------------------------------------------------------------------- */

/* Shared by both families. `pin` (PCM in) or `fin` (spectra in) is non-NULL, the other NULL;
 * the kind, size and NULL gates run here; the stream refuses a non-finite or over-limit input (-2) before it moves. */
static int aiaec_core_preprocess(AiaecCore *c, const AiaecInput *pin, const AiaecFreqInput *fin,
                                 StreamWork *work)
{
    const AiaecInputKind kind = pin ? pin->kind : fin->kind;
    const int count = pin ? pin->samples : fin->frames;
    const int want = pin ? c->cfg.hop_in : c->frames_per_call;

    if (c->block_open) return AIAEC_ERR_SEQUENCE;

    if (c->cfg.model_id == AIAEC_MODEL_ID_E2E) {
        DeepVqeHopIO hio;
        int rc;

        if (kind != AIAEC_INPUT_MIC_FAR) return AIAEC_ERR_INPUT_KIND;
        if (count != want) return AIAEC_ERR_INPUT_SIZE;
        if (pin ? (!pin->u.mic_far.mic_in || !pin->u.mic_far.far_in)
                : (!fin->u.mic_far.mic_re || !fin->u.mic_far.mic_im ||
                   !fin->u.mic_far.far_re || !fin->u.mic_far.far_im))
            return AIAEC_ERR_NULL;

        if (pin)
            rc = deepvqe_stream_pre_process_packet(c->u.deepvqe.inner, pin->u.mic_far.mic_in,
                                                   pin->u.mic_far.far_in, &hio);
        else
            rc = deepvqe_stream_pre_process_packet_freq(c->u.deepvqe.inner, fin->u.mic_far.mic_re,
                                                        fin->u.mic_far.mic_im, fin->u.mic_far.far_re,
                                                        fin->u.mic_far.far_im, &hio);
        if (rc == DEEPVQE_STREAM_ERR_RANGE) return AIAEC_ERR_NONFINITE_INPUT;
        if (rc != 1) return AIAEC_ERR_SEQUENCE;

        aiaec_block_fill_deepvqe(&c->u.deepvqe.grid, &hio.inputs, &hio.outputs, hio.state_generation, work);
        c->block_open = 1;
        return AIAEC_OK;
    }

    if (c->cfg.model_id != AIAEC_MODEL_ID_HYBRID) return AIAEC_ERR_MODEL_ID;   /* init admits no other model */
    {
        UlcnetStreamDelay delay;
        UlcnetHopIO hio;
        const AiaecAlignEvent *events = pin ? pin->u.residual_far.events : fin->u.residual_far.events;
        const int event_count = pin ? pin->u.residual_far.event_count : fin->u.residual_far.event_count;
        int rc;

        if (kind != AIAEC_INPUT_RESIDUAL_FAR) return AIAEC_ERR_INPUT_KIND;
        if (count != want) return AIAEC_ERR_INPUT_SIZE;
        if (event_count != c->frames_per_call) return AIAEC_ERR_INPUT_SIZE;
        if (!events) return AIAEC_ERR_NULL;
        if (pin ? (!pin->u.residual_far.residual_in || !pin->u.residual_far.far_in)
                : (!fin->u.residual_far.err_re || !fin->u.residual_far.err_im ||
                   !fin->u.residual_far.far_re || !fin->u.residual_far.far_im))
            return AIAEC_ERR_NULL;
        if (c->frames_per_call > 1) {
            /* A packet: one event per model hop, one job for all of them. The graph resets and bypasses an
             * event hop itself (no generation change; a failed job advances it instead). */
            UlcnetStreamDelay delays[ULCNET_MODEL_IO_MAX_FRAMES_PER_CALL];
            int k;

            for (k = 0; k < event_count; ++k) {
                delays[k].changed = events[k].changed;
                delays[k].solid = events[k].solid;
            }
            if (pin)
                rc = ulcnet_stream_pre_process_packet_f32(c->u.align.inner, pin->u.residual_far.residual_in,
                                                          pin->u.residual_far.far_in, delays, &hio);
            else
                rc = ulcnet_stream_pre_process_packet_freq(c->u.align.inner, fin->u.residual_far.err_re,
                                                           fin->u.residual_far.err_im, fin->u.residual_far.far_re,
                                                           fin->u.residual_far.far_im, delays, &hio);
            if (rc == ULCNET_STREAM_ERR_RANGE) return AIAEC_ERR_NONFINITE_INPUT;
            if (rc != 1) return AIAEC_ERR_SEQUENCE;
            aiaec_block_fill_align(&c->u.align.grid, c->frames_per_call, &hio.inputs, &hio.outputs,
                                   hio.state_generation, work);
            c->block_open = 1;
            return AIAEC_OK;
        }

        /* N == 1: exactly one event pairs with the one model hop in this block. */
        delay.changed = events[0].changed;
        delay.solid   = events[0].solid;

        if (pin)
            rc = ulcnet_stream_pre_process_f32(c->u.align.inner, pin->u.residual_far.residual_in,
                                               pin->u.residual_far.far_in, delay, &hio);
        else
            rc = ulcnet_stream_pre_process_freq(c->u.align.inner, fin->u.residual_far.err_re,
                                                fin->u.residual_far.err_im, fin->u.residual_far.far_re,
                                                fin->u.residual_far.far_im, delay, &hio);
        if (rc == ULCNET_STREAM_ERR_RANGE) return AIAEC_ERR_NONFINITE_INPUT;
        if (rc < 0) return AIAEC_ERR_SEQUENCE;

        if (rc == 0) {
            /* Realignment/event hop: no accelerator job. The zeroed work is also action BYPASS. */
            memset(work, 0, sizeof(*work));
        } else {
            aiaec_block_fill_align(&c->u.align.grid, 1, &hio.inputs, &hio.outputs, hio.state_generation, work);
        }
        c->block_open = 1;
        return AIAEC_OK;
    }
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
    return aiaec_core_preprocess(&ctx->core, input, (const AiaecFreqInput *)0, work);
}

int aiaec_preprocess_freq(AiaecFreqCtx *ctx, const AiaecFreqInput *input, StreamWork *work)
{
    if (!ctx || !input || !work) return AIAEC_ERR_NULL;
    return aiaec_core_preprocess(&ctx->core, (const AiaecInput *)0, input, work);
}

/* pcm_out (PCM family) or out_re/out_im (_freq family); the unused outputs are NULL. */
static int aiaec_core_postprocess(AiaecCore *c, int run_status, int16_t *pcm_out,
                                  float *out_re, float *out_im)
{
    int rc;

    if (!c->block_open) return AIAEC_ERR_SEQUENCE;
    c->block_open = 0;

    if (c->cfg.model_id == AIAEC_MODEL_ID_E2E) {
        rc = pcm_out ? deepvqe_stream_post_process_packet(c->u.deepvqe.inner, run_status, pcm_out)
                     : deepvqe_stream_post_process_packet_freq(c->u.deepvqe.inner, run_status, out_re, out_im);
        return rc == 1 ? AIAEC_OK : AIAEC_ERR_SEQUENCE;
    }

    /* Align-ULCNet: the stream itself ignores run_status when the block was a bypass; it returns 1
     * on success. */
    if (c->cfg.model_id != AIAEC_MODEL_ID_HYBRID) return AIAEC_ERR_MODEL_ID;
    rc = pcm_out ? ulcnet_stream_post_process(c->u.align.inner, run_status, pcm_out)
                 : ulcnet_stream_post_process_freq(c->u.align.inner, run_status, out_re, out_im);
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
    case AIAEC_ERR_NULL: return "null argument";
    case AIAEC_ERR_MODEL_ID: return "model_id is AIAEC_MODEL_ID_NONE or no model of this library";
    case AIAEC_ERR_GRID: return "no catalog entry for (model, sr, fft)";
    case AIAEC_ERR_IN_HOP: return "hop_in is not a positive multiple of model_hop";
    case AIAEC_ERR_FRAMES_PER_CALL: return "frames per call (hop_in / model_hop) outside the model stream's range";
    case AIAEC_ERR_POOL: return "pool too small or misaligned";
    case AIAEC_ERR_SEQUENCE: return "preprocess/postprocess called out of sequence";
    case AIAEC_ERR_INPUT_KIND: return "block input kind does not match the configured model";
    case AIAEC_ERR_INPUT_SIZE: return "block input sample/event count does not match this ctx";
    case AIAEC_ERR_NONFINITE_INPUT: return "non-finite input (NaN/Inf spectrum bin, or a residual or far sample that is NaN/Inf or beyond AIAEC_PCM_LIMIT_BITS); refused, state untouched";
    case AIAEC_ERR_NO_GRAPH: return "no graph registered for this configuration";
    default: return "unknown aiaec status";
    }
}
