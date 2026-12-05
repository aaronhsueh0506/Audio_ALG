#include "deepvqe_process.h"

#include "utility/mem_align.h"
#include "utility/simd_kernel_nn.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

int deepvqe_ccm_init(DeepVqeCcmState *state, int n_bins,
                     float *spectrum_re, float *spectrum_im) {
    if (!state || n_bins < 3 || !spectrum_re || !spectrum_im) return -1;
    state->n_bins = n_bins;
    state->spectrum_re = spectrum_re;
    state->spectrum_im = spectrum_im;
    deepvqe_ccm_reset(state);
    return 0;
}

void deepvqe_ccm_reset(DeepVqeCcmState *state) {
    size_t bytes;
    if (!state || !state->spectrum_re || !state->spectrum_im) return;
    bytes = (size_t)DEEPVQE_TIME_ORDER * (size_t)state->n_bins * sizeof(float);
    memset(state->spectrum_re, 0, bytes);
    memset(state->spectrum_im, 0, bytes);
}

/* Edge bins: out-of-range taps are skipped, not multiplied by zero (non-finite times zero is NaN). */
static void ccm_edge_bin(const DeepVqeCcmState *state, int bin, const float *taps,
                         float *out_re, float *out_im) {
    float sum_re = 0.0f;
    float sum_im = 0.0f;
    int delay, freq_tap;
    for (delay = 0; delay < DEEPVQE_TIME_ORDER; ++delay) {
        for (freq_tap = 0; freq_tap < DEEPVQE_FREQ_TAPS; ++freq_tap) {
            const int source_bin = bin + freq_tap - 1;
            if (source_bin >= 0 && source_bin < state->n_bins) {
                const size_t row = (size_t)delay * (size_t)state->n_bins;
                const float xr = state->spectrum_re[row + (size_t)source_bin];
                const float xi = state->spectrum_im[row + (size_t)source_bin];
                const float tr = taps[(delay * DEEPVQE_FREQ_TAPS + freq_tap) * 2];
                const float ti = taps[(delay * DEEPVQE_FREQ_TAPS + freq_tap) * 2 + 1];
                sum_re += xr * tr - xi * ti;
                sum_im += xi * tr + xr * ti;
            }
        }
    }
    *out_re = sum_re;
    *out_im = sum_im;
}

void deepvqe_ccm_process(DeepVqeCcmState *state,
                         const float *input_re, const float *input_im,
                         const float *taps,
                         float *output_re, float *output_im) {
    enum { N_TAPS = DEEPVQE_TIME_ORDER * DEEPVQE_FREQ_TAPS };
    const float *src_re[N_TAPS];
    const float *src_im[N_TAPS];
    size_t n;
    int delay, freq_tap;
    if (!state || !state->spectrum_re || !state->spectrum_im || !input_re ||
        !input_im || !taps || !output_re || !output_im) return;
    n = (size_t)state->n_bins;
    memmove(state->spectrum_re + n, state->spectrum_re,
            (DEEPVQE_TIME_ORDER - 1) * n * sizeof(float));
    memmove(state->spectrum_im + n, state->spectrum_im,
            (DEEPVQE_TIME_ORDER - 1) * n * sizeof(float));
    memcpy(state->spectrum_re, input_re, n * sizeof(float));
    memcpy(state->spectrum_im, input_im, n * sizeof(float));
    /* Bins 1..n-2 see every tap in range: one source row per tap, shifted one bin per freq tap. */
    for (delay = 0; delay < DEEPVQE_TIME_ORDER; ++delay) {
        for (freq_tap = 0; freq_tap < DEEPVQE_FREQ_TAPS; ++freq_tap) {
            src_re[delay * DEEPVQE_FREQ_TAPS + freq_tap] =
                state->spectrum_re + (size_t)delay * n + (size_t)freq_tap;
            src_im[delay * DEEPVQE_FREQ_TAPS + freq_tap] =
                state->spectrum_im + (size_t)delay * n + (size_t)freq_tap;
        }
    }
    skn_ctaps_mac_f32(output_re + 1, output_im + 1, n - 2, N_TAPS,
                      src_re, src_im, taps + (size_t)N_TAPS * 2u);
    ccm_edge_bin(state, 0, taps, &output_re[0], &output_im[0]);
    ccm_edge_bin(state, state->n_bins - 1, taps + (n - 1) * (size_t)N_TAPS * 2u,
                 &output_re[n - 1], &output_im[n - 1]);
}

void deepvqe_compress_planar(const float *re, const float *im,
                             float *out_re, float *out_im, int n_bins) {
    const float exponent = DEEPVQE_COMPRESSION_EXP - 1.0f;
    int k;

    skn_mag_eps_f32(out_im, re, im, (size_t)n_bins, 1e-12f);
    for (k = 0; k < n_bins; ++k)
        out_im[k] = powf(out_im[k], exponent);
    skn_mul_f32(out_re, re, out_im, (size_t)n_bins);
    skn_mul_f32(out_im, im, out_im, (size_t)n_bins);
}

/* ---- DeepVQE-S pre/post class: lifecycle, pool carve, accelerator views and the per-frame functions over the CCM
 * kernel above. Requires -ffp-contract=off. No heap in _init, no globals, no stdio. */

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

    /* Zero the whole pool first, so a poisoned pool initialises like a zeroed one. */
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

    /* Planar [1,2,N,BINS]: the real plane (N * n_bins, oldest frame first), then the imaginary plane. */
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

    taps_per_frame = deepvqe_prepost_taps_elements(&p->grid) / (size_t)p->grid.frames_per_call;
    deepvqe_ccm_process(&p->ccm, mic_re, mic_im, p->taps + (size_t)slot * taps_per_frame,
                        out_re, out_im);
    /* Finite taps can still overflow the convolution, and a huge finite mic bin passes through it. */
    if (!skn_all_finite_f32(out_re, (size_t)p->grid.n_bins) || !skn_all_finite_f32(out_im, (size_t)p->grid.n_bins))
        return DEEPVQE_PREPOST_ERR_NONFINITE;
    return DEEPVQE_PREPOST_OK;
}
