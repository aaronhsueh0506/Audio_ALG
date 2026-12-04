/* DeepVQE-S pre/post class (contract: deepvqe_prepost.h): lifecycle, pool carve, accelerator
 * views and the per-frame functions over the CCM kernel of deepvqe_process.c.
 * Requires -ffp-contract=off. No heap in _init, no globals, no stdio. */

#include "deepvqe_prepost.h"

#include "utility/mem_align.h"
#include "utility/simd_kernel_nn.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#define PP_ALIGN ((size_t)DEEPVQE_PREPOST_ALIGNMENT)

struct DeepVqePrepost {
    DeepVqeGrid grid;

    /* Registered state (borrowed; all NULL/0 when none): one buffer per tensor, input and _out. */
    float *state[DEEPVQE_STATE_COUNT];
    size_t state_elements[DEEPVQE_STATE_COUNT];

    float *taps;        /* [frames_per_call * n_bins * TIME_ORDER * FREQ_TAPS * 2] */
    float *mic_ri;      /* [2 * frames_per_call * n_bins] real plane, imaginary plane */
    float *far_ri;      /* [2 * frames_per_call * n_bins] real plane, imaginary plane */

    /* Raw-microphone spectrum ring the CCM taps convolve over (arrays carved from the pool). */
    DeepVqeCcmState ccm;

    unsigned int state_generation;  /* advances whenever the state is zeroed */
};

#define CARVE(dest, count, type)                                                        \
    do {                                                                                \
        void *ptr = NULL;                                                               \
        if ((count) != 0u && ck_carve(base, &cursor, (count), sizeof(type), &ptr) != 0) \
            return -1;                                                                  \
        if (base) (dest) = (type *)ptr;                                                 \
    } while (0)

/* One walk for sizing (base == NULL) and carving, so get_mem_size and init agree. */
static int pp_layout(DeepVqePrepost *p, unsigned char *base, const DeepVqeGrid *grid, size_t *total) {
    const size_t signal = deepvqe_prepost_mic_elements(grid);
    const size_t ring = (size_t)DEEPVQE_TIME_ORDER * (size_t)grid->n_bins;
    DeepVqePrepost *self = NULL;
    size_t cursor = 0;

    CARVE(self, 1u, DeepVqePrepost);
    (void)self;
    CARVE(p->taps, deepvqe_prepost_taps_elements(grid), float);
    CARVE(p->mic_ri, signal, float);
    CARVE(p->far_ri, deepvqe_prepost_far_elements(grid), float);
    CARVE(p->ccm.spectrum_re, ring, float);
    CARVE(p->ccm.spectrum_im, ring, float);

    *total = ck_align16_size(cursor);
    return MEM_SIZE_INVALID(*total) ? -1 : 0;
}
#undef CARVE

int deepvqe_prepost_config_defaults(DeepVqePrepostConfig *cfg, const DeepVqeGrid *grid) {
    if (!cfg || deepvqe_grid_validate(grid) != DEEPVQE_GRID_OK) return DEEPVQE_PREPOST_ERR_ARG;
    memset(cfg, 0, sizeof(*cfg));
    cfg->grid = *grid;
    return DEEPVQE_PREPOST_OK;
}

static int pp_check_config(const DeepVqePrepostConfig *cfg) {
    if (!cfg) return -1;
    if (deepvqe_grid_validate(&cfg->grid) != DEEPVQE_GRID_OK) return -1;
    return deepvqe_registration_check(cfg->state, cfg->state_elements);
}

size_t deepvqe_prepost_get_mem_size(const DeepVqePrepostConfig *cfg) {
    size_t total = 0;

    if (pp_check_config(cfg) != 0) return 0u;
    if (pp_layout(NULL, NULL, &cfg->grid, &total) != 0) return 0u;
    return total;
}

/* Unregistered (NULL) entries are skipped. */
static void pp_zero_registered(DeepVqePrepost *p) {
    int id;
    for (id = 0; id < DEEPVQE_STATE_COUNT; ++id)
        if (p->state[id])
            memset(p->state[id], 0, p->state_elements[id] * sizeof(float));
}

/* Whole state buffers, older frames included: the accelerator overwrote them in place, so a non-finite value anywhere
 * would reach a later frame. */
static int pp_registered_all_finite(const DeepVqePrepost *p) {
    int id;
    for (id = 0; id < DEEPVQE_STATE_COUNT; ++id)
        if (p->state[id] && !skn_all_finite_f32(p->state[id], p->state_elements[id])) return 0;
    return 1;
}

DeepVqePrepost *deepvqe_prepost_init(const DeepVqePrepostConfig *cfg, void *pool, size_t bytes) {
    const size_t want = deepvqe_prepost_get_mem_size(cfg);
    DeepVqePrepost *p;
    size_t total = 0;
    int id;

    if (!pool || want == 0u || bytes < want) return NULL;
    if (((uintptr_t)pool % (uintptr_t)PP_ALIGN) != 0u) return NULL;

    /* Zero the control region first so a poisoned pool initialises like a zeroed one. */
    memset(pool, 0, want);
    p = (DeepVqePrepost *)pool;
    if (pp_layout(p, (unsigned char *)pool, &cfg->grid, &total) != 0) return NULL;
    if (total != want) return NULL;   /* sizing/carve agreement */

    p->grid = cfg->grid;
    for (id = 0; id < DEEPVQE_STATE_COUNT; ++id) {
        p->state[id] = cfg->state[id];
        p->state_elements[id] = cfg->state_elements[id];
    }
    if (deepvqe_ccm_init(&p->ccm, p->grid.n_bins, p->ccm.spectrum_re, p->ccm.spectrum_im) != 0)
        return NULL;
    pp_zero_registered(p);
    p->state_generation = 1u;
    return p;
}

void deepvqe_prepost_zero_state(DeepVqePrepost *p) {
    if (!p) return;
    pp_zero_registered(p);
    deepvqe_ccm_reset(&p->ccm);
    ++p->state_generation;
}

void deepvqe_prepost_reset(DeepVqePrepost *p) {
    if (!p) return;
    deepvqe_prepost_zero_state(p);
    memset(p->taps, 0, deepvqe_prepost_taps_elements(&p->grid) * sizeof(float));
    memset(p->mic_ri, 0, deepvqe_prepost_mic_elements(&p->grid) * sizeof(float));
    memset(p->far_ri, 0, deepvqe_prepost_far_elements(&p->grid) * sizeof(float));
}

unsigned int deepvqe_prepost_state_generation(const DeepVqePrepost *p) {
    return p ? p->state_generation : 0u;
}

const DeepVqeGrid *deepvqe_prepost_grid(const DeepVqePrepost *p) {
    return p ? &p->grid : NULL;
}

int deepvqe_prepost_pre_frame(DeepVqePrepost *p, int slot,
                              const float *mic_re, const float *mic_im,
                              const float *far_re, const float *far_im) {
    size_t at, plane;
    if (!p || !mic_re || !mic_im || !far_re || !far_im) return DEEPVQE_PREPOST_ERR_ARG;
    if (slot < 0 || slot >= p->grid.frames_per_call) return DEEPVQE_PREPOST_ERR_ARG;

    /* Planar packing: the first N * n_bins floats of mic_ri are the real plane (one frame's n_bins at a
     * time, oldest first), the next N * n_bins the imaginary plane, as the exporter's [1,2,N,BINS]
     * mic/far inputs trace to. */
    at = (size_t)slot * (size_t)p->grid.n_bins;
    plane = (size_t)p->grid.frames_per_call * (size_t)p->grid.n_bins;
    deepvqe_compress_planar(mic_re, mic_im, p->mic_ri + at, p->mic_ri + plane + at, p->grid.n_bins);
    deepvqe_compress_planar(far_re, far_im, p->far_ri + at, p->far_ri + plane + at, p->grid.n_bins);
    return DEEPVQE_PREPOST_OK;
}

int deepvqe_prepost_views(DeepVqePrepost *p, DeepVqePrepostInputs *inputs,
                          DeepVqePrepostOutputs *outputs) {
    int id;
    if (!p || !inputs || !outputs) return DEEPVQE_PREPOST_ERR_ARG;

    memset(inputs, 0, sizeof(*inputs));
    memset(outputs, 0, sizeof(*outputs));

    /* NaN-fill the head only: the state tensors are the accelerator's input too. */
    skn_fill_f32(p->taps, deepvqe_prepost_taps_elements(&p->grid), NAN);
    inputs->mic = p->mic_ri;
    inputs->far = p->far_ri;
    inputs->spectrum_ri_elements = deepvqe_prepost_mic_elements(&p->grid);
    outputs->taps = p->taps;
    outputs->taps_elements = deepvqe_prepost_taps_elements(&p->grid);
    for (id = 0; id < DEEPVQE_STATE_COUNT; ++id) {
        inputs->state[id] = p->state[id];
        inputs->state_elements[id] = p->state_elements[id];
        outputs->state_out[id] = p->state[id];
        outputs->state_elements[id] = p->state_elements[id];
    }
    return DEEPVQE_PREPOST_OK;
}

int deepvqe_prepost_validate_run(DeepVqePrepost *p) {
    if (!p) return DEEPVQE_PREPOST_ERR_ARG;

    /* Taps cover all N frames of the call. */
    if (skn_all_finite_f32(p->taps, deepvqe_prepost_taps_elements(&p->grid)) && pp_registered_all_finite(p))
        return DEEPVQE_PREPOST_OK;
    deepvqe_prepost_zero_state(p);
    return DEEPVQE_PREPOST_ERR_NONFINITE;
}

int deepvqe_prepost_post_frame(DeepVqePrepost *p, int slot,
                               const float *mic_re, const float *mic_im,
                               float *out_re, float *out_im) {
    size_t taps_per_frame;
    if (!p || !mic_re || !mic_im || !out_re || !out_im) return DEEPVQE_PREPOST_ERR_ARG;
    if (slot < 0 || slot >= p->grid.frames_per_call) return DEEPVQE_PREPOST_ERR_ARG;

    /* Pushes the raw mic spectrum of the frame and convolves its taps over (t, t-1, t-2). */
    taps_per_frame = deepvqe_prepost_taps_elements(&p->grid) / (size_t)p->grid.frames_per_call;
    deepvqe_ccm_process(&p->ccm, mic_re, mic_im, p->taps + (size_t)slot * taps_per_frame,
                        out_re, out_im);
    /* Finite taps can still overflow the convolution, and a huge finite mic bin passes through it. */
    if (!skn_all_finite_f32(out_re, (size_t)p->grid.n_bins) || !skn_all_finite_f32(out_im, (size_t)p->grid.n_bins))
        return DEEPVQE_PREPOST_ERR_NONFINITE;
    return DEEPVQE_PREPOST_OK;
}
