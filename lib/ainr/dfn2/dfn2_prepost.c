/* DeepFilterNet2 per-frame functions (contract: dfn2_prepost.h): combines dfn2_process.c and
 * dfn2_model_io.c behind one object with the pool carve. Requires -ffp-contract=off. No heap in _init, no globals, no stdio. */

#include "dfn2_prepost.h"

#include "utility/mem_align.h"
#include "utility/simd_kernel_nn.h"

#include <math.h>
#include <string.h>

#define PP_ALIGN ((size_t)DFN2_PREPOST_ALIGNMENT)

/* 0 for the mask-only model (df_order 0). */
#define PP_FRAME_COEFS(grid)  ((size_t)(grid)->df_bins * (size_t)(grid)->df_order * 2u)

struct DFN2Prepost {
    DFN2State        *dsp;
    DFN2ModelIoState *io;
    DFN2Grid          grid;

    float atten_lim_db;

    float *feat_erb;    /* [n_erb]                                          */
    float *feat_spec;   /* [2][df_bins], two contiguous segments            */

    /* accelerator-writable heads (the ERB mask alone for the mask-only model: coefs / alpha NULL) */
    float *head_erb_mask;   /* [N][n_erb]                                   */
    float *head_coefs;      /* [N][df_bins][df_order][2]                    */
    float *head_alpha;      /* [N]                                          */

    /* Identity heads of post_frame_identity (unit band mask, zero coefficients; one frame, used for
     * every frame), written once at init: the enhance stage refuses NULL heads. */
    float *skip_mask;       /* [n_erb], all 1.0f                            */
    float *skip_coefs;      /* [df_bins * df_order * 2], all 0.0f; NULL for the mask-only model */

    long long output_frame;  /* source frame of the last emission, -1 none  */
};

typedef struct PpBlocks {
    void  *state;        /* DFN2State arrays */
    size_t state_bytes;
    void  *io;           /* DFN2ModelIoState windows */
    size_t io_bytes;
} PpBlocks;

/* One region of the pool: `count` elements of `type` into `dest`; a zero count (the deep-filter heads and identity coefficients of
 * the mask-only model) is not carved and leaves `dest` NULL. A region of opaque bytes is (bytes, unsigned char). */
#define CARVE(dest, count, type)                                                         \
    do {                                                                                 \
        void *ptr = NULL;                                                                \
        if ((count) != 0u && ck_carve(base, &cursor, (count), sizeof(type), &ptr) != 0)  \
            return -1;                                                                   \
        (dest) = (type *)ptr;                                                            \
    } while (0)

/* The layout walk shared by get_mem_size and init so their order agrees: base==NULL sizes
 * it, otherwise it also carves (sub-blocks returned via blocks). */
static int pp_layout(DFN2Prepost *p, unsigned char *base,
                     const DFN2PrepostConfig *cfg, size_t *total,
                     PpBlocks *blocks) {
    const DFN2Grid *g = &cfg->grid;
    DFN2Prepost sizing;
    DFN2Prepost *q = p ? p : &sizing;
    DFN2Prepost *self;
    size_t cursor = 0;

    blocks->state_bytes = dfn2_state_mem_size(g);
    blocks->io_bytes = dfn2_model_io_mem_size(g);
    if (blocks->state_bytes == 0u || blocks->io_bytes == 0u) return -1;

    CARVE(self, 1u, DFN2Prepost);
    (void)self;
    CARVE(q->dsp, 1u, DFN2State);
    CARVE(blocks->state, blocks->state_bytes, unsigned char);
    CARVE(q->io, 1u, DFN2ModelIoState);
    CARVE(blocks->io, blocks->io_bytes, unsigned char);
    CARVE(q->feat_erb, (size_t)g->n_erb, float);
    CARVE(q->feat_spec, 2u * (size_t)g->df_bins, float);
    CARVE(q->head_erb_mask, dfn2_prepost_erb_mask_elements(g), float);
    CARVE(q->head_coefs, dfn2_prepost_coefs_elements(g), float);
    CARVE(q->head_alpha, dfn2_prepost_alpha_elements(g), float);
    CARVE(q->skip_mask, (size_t)g->n_erb, float);
    CARVE(q->skip_coefs, PP_FRAME_COEFS(g), float);

    *total = ck_align16_size(cursor);
    return MEM_SIZE_INVALID(*total) ? -1 : 0;
}
#undef CARVE

int dfn2_prepost_config_defaults(DFN2PrepostConfig *cfg, const DFN2Grid *grid) {
    if (!cfg) return DFN2_PREPOST_ERR_ARG;
    if (dfn2_grid_validate(grid) != DFN2_GRID_OK) return DFN2_PREPOST_ERR_ARG;
    memset(cfg, 0, sizeof(*cfg));
    cfg->grid = *grid;
    cfg->atten_lim_db = 0.0f;
    return DFN2_PREPOST_OK;
}

static int pp_check_config(const DFN2PrepostConfig *cfg) {
    if (!cfg) return -1;
    if (dfn2_grid_validate(&cfg->grid) != DFN2_GRID_OK) return -1;
    /* Mask expansion and the ERB feature branch run on the spectrum side. */
    if (!cfg->erb_fwd || !cfg->erb_inv) return -1;
    if (!isfinite(cfg->atten_lim_db)) return -1;
    if (dfn2_registration_check(cfg->grid.mask_only, cfg->h_gru, cfg->h_gru_elements,
                                cfg->df_convp_history,
                                cfg->df_convp_history_elements) != 0)
        return -1;
    return 0;
}

size_t dfn2_prepost_get_mem_size(const DFN2PrepostConfig *cfg) {
    size_t total = 0;
    PpBlocks blocks;

    if (pp_check_config(cfg) != 0) return 0;
    if (pp_layout(NULL, NULL, cfg, &total, &blocks) != 0) return 0;
    return total;
}

DFN2Prepost *dfn2_prepost_init(const DFN2PrepostConfig *cfg, void *pool, size_t bytes) {
    DFN2Prepost *p;
    size_t need;
    size_t total = 0;
    PpBlocks blocks;
    int i;

    need = dfn2_prepost_get_mem_size(cfg);
    if (!pool || need == 0u || bytes < need) return NULL;
    if (((uintptr_t)pool % (uintptr_t)PP_ALIGN) != 0u) return NULL;
    if (!dfn2_erb_tables_valid(&cfg->grid, cfg->erb_fwd, cfg->erb_inv)) return NULL;

    /* Zero the whole pool first, the control region included. */
    memset(pool, 0, need);
    p = (DFN2Prepost *)pool;
    p->grid = cfg->grid;
    p->atten_lim_db = cfg->atten_lim_db;

    if (pp_layout(p, (unsigned char *)pool, cfg, &total, &blocks) != 0)
        return NULL;
    if (total != need) return NULL;   /* sizing/carve agreement */

    for (i = 0; i < cfg->grid.n_erb; ++i) p->skip_mask[i] = 1.0f;
    if (p->skip_coefs) memset(p->skip_coefs, 0, PP_FRAME_COEFS(&cfg->grid) * sizeof(float));

    if (dfn2_state_init(p->dsp, blocks.state, blocks.state_bytes, &p->grid) != 0 ||
        dfn2_model_io_init(p->io, blocks.io, blocks.io_bytes, &p->grid, cfg->h_gru,
                           cfg->h_gru_elements, cfg->df_convp_history,
                           cfg->df_convp_history_elements) != 0)
        return NULL;
    dfn2_set_erb_matrices(p->dsp, cfg->erb_fwd, cfg->erb_inv);
    p->output_frame = -1;
    return p;
}

void dfn2_prepost_reset(DFN2Prepost *p) {
    if (!p) return;
    dfn2_state_reset(p->dsp);   /* the DSP state keeps the borrowed ERB matrices */
    dfn2_model_io_reset(p->io);
    p->output_frame = -1;
}

void dfn2_prepost_zero_state(DFN2Prepost *p) {
    if (p) dfn2_model_io_zero_recurrent(p->io);
}

unsigned int dfn2_prepost_state_generation(const DFN2Prepost *p) {
    return p ? dfn2_model_io_state_generation(p->io) : 0u;
}

const DFN2Grid *dfn2_prepost_grid(const DFN2Prepost *p) {
    return p ? &p->grid : NULL;
}

int dfn2_prepost_set_erb_matrices(DFN2Prepost *p, const float *erb_fwd,
                                  const float *erb_inv) {
    if (!p || !erb_fwd || !erb_inv) return DFN2_PREPOST_ERR_ARG;
    if (!dfn2_erb_tables_valid(&p->grid, erb_fwd, erb_inv)) return DFN2_PREPOST_ERR_ARG;
    dfn2_set_erb_matrices(p->dsp, erb_fwd, erb_inv);
    return DFN2_PREPOST_OK;
}

int dfn2_prepost_set_atten_lim(DFN2Prepost *p, float atten_lim_db) {
    if (!p || !isfinite(atten_lim_db)) return DFN2_PREPOST_ERR_ARG;
    p->atten_lim_db = atten_lim_db;
    return DFN2_PREPOST_OK;
}

/* ---- per-frame stages ------------------------------------------------ */

int dfn2_prepost_pre_frame(DFN2Prepost *p, const float *est_re, const float *est_im) {
    if (!p || !est_re || !est_im) return DFN2_PREPOST_ERR_ARG;
    dfn2_compute_features(p->dsp, est_re, est_im, p->feat_erb, p->feat_spec);
    return dfn2_model_io_push_features(p->io, p->feat_erb, p->feat_spec);
}

int dfn2_prepost_views(DFN2Prepost *p, DFN2PrepostInputs *inputs, DFN2PrepostOutputs *outputs) {
    if (!p || !inputs || !outputs) return DFN2_PREPOST_ERR_ARG;

    memset(inputs, 0, sizeof(*inputs));
    memset(outputs, 0, sizeof(*outputs));
    inputs->erb = p->io->erb;
    inputs->spec = p->io->spec;
    inputs->h_gru = p->io->h_gru;
    inputs->h_gru_elements = p->io->h_gru_elements;
    inputs->df_convp_history = p->io->df_convp_history;   /* NULL / 0 for the mask-only model */
    inputs->df_convp_history_elements = p->io->df_convp_history_elements;
    inputs->erb_elements = dfn2_prepost_erb_elements(&p->grid);
    inputs->spec_elements = dfn2_prepost_spec_elements(&p->grid);

    /* NaN-fill the heads so a partial accelerator write fails validate_run; the recurrent state is
     * the accelerator's input too and is left as is. */
    skn_fill_f32(p->head_erb_mask, dfn2_prepost_erb_mask_elements(&p->grid), NAN);
    skn_fill_f32(p->head_coefs, dfn2_prepost_coefs_elements(&p->grid), NAN);   /* 0 elements: mask-only */
    skn_fill_f32(p->head_alpha, dfn2_prepost_alpha_elements(&p->grid), NAN);

    outputs->erb_mask = p->head_erb_mask;
    outputs->h_gru_out = p->io->h_gru;
    outputs->erb_mask_elements = dfn2_prepost_erb_mask_elements(&p->grid);
    outputs->h_gru_elements = p->io->h_gru_elements;
    /* the mask-only model: NULL / 0 */
    outputs->coefs = p->head_coefs;
    outputs->alpha = p->head_alpha;
    outputs->df_convp_history_out = p->io->df_convp_history;
    outputs->coefs_elements = dfn2_prepost_coefs_elements(&p->grid);
    outputs->alpha_elements = dfn2_prepost_alpha_elements(&p->grid);
    outputs->df_convp_history_elements = p->io->df_convp_history_elements;
    return DFN2_PREPOST_OK;
}

int dfn2_prepost_validate_run(DFN2Prepost *p) {
    int heads_finite;
    int state_finite;
    if (!p) return DFN2_PREPOST_ERR_ARG;

    /* The accelerator overwrote the recurrent state in place: a non-finite head or state element
     * zeroes both registered tensors and advances the state generation once. */
    heads_finite = skn_all_within_f32(p->head_erb_mask, dfn2_prepost_erb_mask_elements(&p->grid),
                                      DFN2_PREPOST_HEAD_LIMIT) &&
        skn_all_within_f32(p->head_coefs, dfn2_prepost_coefs_elements(&p->grid), DFN2_PREPOST_HEAD_LIMIT) &&
        skn_all_finite_f32(p->head_alpha, dfn2_prepost_alpha_elements(&p->grid));   /* 0 elements pass */
    state_finite = dfn2_model_io_validate_state(p->io) == 0;
    if (!heads_finite || !state_finite) {
        dfn2_model_io_zero_recurrent(p->io);
        return DFN2_PREPOST_ERR_NONFINITE;
    }
    return DFN2_PREPOST_OK;
}

/* The enhance stage for one frame: heads_valid 0 (clock below L) or the given heads. A NOT_READY return writes zeros to out. */
static int pp_post(DFN2Prepost *p, const float *app_re, const float *app_im, const float *erb_mask,
                   const float *coefs, float alpha, float *out_re, float *out_im) {
    const int heads_valid = p->dsp->stream_frame_index >= (long long)p->grid.mask_lookahead;
    long long frame = 0;
    int emitted;

    /* the mask-only model has no deep filter: its coefs are NULL and the enhance stage ignores coefs and alpha */
    emitted = dfn2_enhance_spectrum_stream(p->dsp, app_re, app_im, heads_valid,
                                           heads_valid ? erb_mask : NULL, heads_valid ? coefs : NULL, alpha,
                                           p->atten_lim_db, out_re, out_im, &frame);
    if (emitted < 0) return DFN2_PREPOST_ERR_ARG;
    if (emitted) {
        p->output_frame = frame;
        return DFN2_PREPOST_READY;
    }
    memset(out_re, 0, (size_t)p->grid.n_bins * sizeof(float));
    memset(out_im, 0, (size_t)p->grid.n_bins * sizeof(float));
    return DFN2_PREPOST_NOT_READY;
}

int dfn2_prepost_post_frame(DFN2Prepost *p, int slot, const float *app_re, const float *app_im,
                            float *out_re, float *out_im) {
    if (!p || !app_re || !app_im || !out_re || !out_im || slot < 0 || slot >= p->grid.frames_per_call)
        return DFN2_PREPOST_ERR_ARG;
    return pp_post(p, app_re, app_im, p->head_erb_mask + (size_t)slot * (size_t)p->grid.n_erb,
                   p->head_coefs ? p->head_coefs + (size_t)slot * PP_FRAME_COEFS(&p->grid) : NULL,
                   p->head_alpha ? p->head_alpha[slot] : 0.0f, out_re, out_im);
}

int dfn2_prepost_post_frame_identity(DFN2Prepost *p, const float *app_re, const float *app_im,
                                     float *out_re, float *out_im) {
    if (!p || !app_re || !app_im || !out_re || !out_im) return DFN2_PREPOST_ERR_ARG;
    /* A unit band mask expands to unit bin gain through the partition-of-unity erb_inv and alpha 0
     * selects the masked residual; the clock still advances. */
    return pp_post(p, app_re, app_im, p->skip_mask, p->skip_coefs, 0.0f, out_re, out_im);
}

int dfn2_prepost_output_frame_index(const DFN2Prepost *p, long long *frame) {
    if (!p || !frame || p->output_frame < 0) return -1;
    *frame = p->output_frame;
    return 0;
}
