#include "ulcnet_process.h"

#include "utility/mem_align.h"
#include "utility/simd_kernel_nn.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

/* Scalar twin of a NEON kernel; it is the whole kernel in a SIMD=0 build. */
#define ULCNET_TWIN static inline __attribute__((unused))

/* Front end: signed-power compression, magnitudes and compressed-domain phase direction (cos/sin of atan2); hypotf
 * avoids underflow, a zero vector gives cos 1, sin 0. */
ULCNET_TWIN void front_end_scalar(int n_bins, const float *error_re, const float *error_im,
                                  const float *far_re, const float *far_im, float *error_mag,
                                  float *far_mag, float *error_cos, float *error_sin, float *error_ri) {
    int bin;

    for (bin = 0; bin < n_bins; ++bin) {
        float c_re = ulcnet_signed_pow(error_re[bin], ULCNET_COMPRESSION_EXP);
        float c_im = ulcnet_signed_pow(error_im[bin], ULCNET_COMPRESSION_EXP);
        float f_re = ulcnet_signed_pow(far_re[bin], ULCNET_COMPRESSION_EXP);
        float f_im = ulcnet_signed_pow(far_im[bin], ULCNET_COMPRESSION_EXP);
        float norm = hypotf(c_re, c_im);
        error_mag[bin] = sqrtf(c_re * c_re + c_im * c_im + 1e-12f);
        far_mag[bin] = sqrtf(f_re * f_re + f_im * f_im + 1e-12f);
        error_cos[bin] = norm > 0.0f ? c_re / norm : 1.0f;
        error_sin[bin] = norm > 0.0f ? c_im / norm : 0.0f;
        error_ri[2 * bin] = c_re;
        error_ri[2 * bin + 1] = c_im;
    }
}

#if SK_HAVE_NEON
/* Two-pass front end: libm calls run per bin into planes the frame owns, then
 * sqrt, divide and direction run four bins at a time. */
static inline void front_end_tail_one(float *error_mag, float *error_cos, float *error_sin,
                                      const float *error_ri, int bin) {
    const float c_re = error_ri[2 * bin];
    const float c_im = error_ri[2 * bin + 1];
    const float norm = error_cos[bin];
    error_mag[bin] = sqrtf(c_re * c_re + c_im * c_im + 1e-12f);
    error_cos[bin] = norm > 0.0f ? c_re / norm : 1.0f;
    error_sin[bin] = norm > 0.0f ? c_im / norm : 0.0f;
}

static inline void front_end_neon(int n_bins, const float *error_re, const float *error_im,
                                  const float *far_re, const float *far_im, float *error_mag,
                                  float *far_mag, float *error_cos, float *error_sin, float *error_ri,
                                  float *far_stage) {
    float *far_plane_re = far_stage;
    float *far_plane_im = far_stage + n_bins;
    const float32x4_t eps = vdupq_n_f32(1e-12f);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    int bin;

    for (bin = 0; bin < n_bins; ++bin) {
        float c_re = ulcnet_signed_pow(error_re[bin], ULCNET_COMPRESSION_EXP);
        float c_im = ulcnet_signed_pow(error_im[bin], ULCNET_COMPRESSION_EXP);
        far_plane_re[bin] = ulcnet_signed_pow(far_re[bin], ULCNET_COMPRESSION_EXP);
        far_plane_im[bin] = ulcnet_signed_pow(far_im[bin], ULCNET_COMPRESSION_EXP);
        error_cos[bin] = hypotf(c_re, c_im);
        error_ri[2 * bin] = c_re;
        error_ri[2 * bin + 1] = c_im;
    }
    for (bin = 0; bin + 4 <= n_bins; bin += 4) {
        const float32x4x2_t c = vld2q_f32(error_ri + 2 * bin);
        const float32x4_t norm = vld1q_f32(error_cos + bin);
        const uint32x4_t positive = vcgtq_f32(norm, zero);
        vst1q_f32(error_mag + bin, vsqrtq_f32(vaddq_f32(
            vaddq_f32(vmulq_f32(c.val[0], c.val[0]),
                      vmulq_f32(c.val[1], c.val[1])), eps)));
        vst1q_f32(error_cos + bin,
                  vbslq_f32(positive, vdivq_f32(c.val[0], norm), one));
        vst1q_f32(error_sin + bin,
                  vbslq_f32(positive, vdivq_f32(c.val[1], norm), zero));
    }
    for (; bin < n_bins; ++bin) front_end_tail_one(error_mag, error_cos, error_sin, error_ri, bin);
    skn_mag_eps_f32(far_mag, far_plane_re, far_plane_im, (size_t)n_bins, 1e-12f);
}
#endif

void ulcnet_front_end(int n_bins, const float *error_re, const float *error_im, const float *far_re,
                      const float *far_im, float *error_mag, float *far_mag, float *error_cos,
                      float *error_sin, float *error_ri, float *far_stage) {
#if SK_HAVE_NEON
    front_end_neon(n_bins, error_re, error_im, far_re, far_im, error_mag, far_mag, error_cos, error_sin,
                   error_ri, far_stage);
#else
    (void)far_stage;
    front_end_scalar(n_bins, error_re, error_im, far_re, far_im, error_mag, far_mag, error_cos, error_sin,
                     error_ri);
#endif
}

ULCNET_TWIN void back_end_scalar(int n_bins, const float *error_ri, const float *mask_re,
                                 const float *mask_im, float *enhanced_re, float *enhanced_im) {
    const float inverse_exponent = 1.0f / ULCNET_COMPRESSION_EXP;
    int bin;

    for (bin = 0; bin < n_bins; ++bin) {
        const float err_re = error_ri[2 * bin];
        const float err_im = error_ri[2 * bin + 1];
        enhanced_re[bin] = ulcnet_signed_pow(
            err_re * mask_re[bin] - err_im * mask_im[bin], inverse_exponent);
        enhanced_im[bin] = ulcnet_signed_pow(
            err_re * mask_im[bin] + err_im * mask_re[bin], inverse_exponent);
    }
}

#if SK_HAVE_NEON
/* Complex products four bins at a time, then the libm pass in place. */
static inline void back_end_neon(int n_bins, const float *error_ri, const float *mask_re,
                                 const float *mask_im, float *enhanced_re, float *enhanced_im) {
    const float inverse_exponent = 1.0f / ULCNET_COMPRESSION_EXP;
    int bin;

    for (bin = 0; bin + 4 <= n_bins; bin += 4) {
        const float32x4x2_t err = vld2q_f32(error_ri + 2 * bin);
        const float32x4_t m_re = vld1q_f32(mask_re + bin);
        const float32x4_t m_im = vld1q_f32(mask_im + bin);
        vst1q_f32(enhanced_re + bin,
                  vsubq_f32(vmulq_f32(err.val[0], m_re),
                            vmulq_f32(err.val[1], m_im)));
        vst1q_f32(enhanced_im + bin,
                  vaddq_f32(vmulq_f32(err.val[0], m_im),
                            vmulq_f32(err.val[1], m_re)));
    }
    for (; bin < n_bins; ++bin) {
        const float err_re = error_ri[2 * bin];
        const float err_im = error_ri[2 * bin + 1];
        enhanced_re[bin] = err_re * mask_re[bin] - err_im * mask_im[bin];
        enhanced_im[bin] = err_re * mask_im[bin] + err_im * mask_re[bin];
    }
    for (bin = 0; bin < n_bins; ++bin) {
        enhanced_re[bin] = ulcnet_signed_pow(enhanced_re[bin], inverse_exponent);
        enhanced_im[bin] = ulcnet_signed_pow(enhanced_im[bin], inverse_exponent);
    }
}
#endif

void ulcnet_back_end(int n_bins, const float *error_ri, const float *mask_re, const float *mask_im,
                     float *enhanced_re, float *enhanced_im) {
#if SK_HAVE_NEON
    back_end_neon(n_bins, error_ri, mask_re, mask_im, enhanced_re, enhanced_im);
#else
    back_end_scalar(n_bins, error_ri, mask_re, mask_im, enhanced_re, enhanced_im);
#endif
}

/* ---- Align-ULCNet pre/post class: lifecycle, pool carve, accelerator views and the per-frame functions over the math
 * above. Requires -ffp-contract=off. No heap in _init, no globals, no stdio. */

#define PP_ALIGN ((size_t)ULCNET_PREPOST_ALIGNMENT)

/* The registered recurrent tensors, in the order of the state arrays below. */
enum { PP_KEY_HISTORY, PP_VALUE_HISTORY, PP_LOGIT_HISTORY, PP_H_GRU, PP_STATE_COUNT };

struct UlcnetPrepost {
    UlcnetGrid grid;

    float *output;

    /* The application's recurrent state, borrowed: NULL and 0 when none is registered. */
    float *state[PP_STATE_COUNT];
    size_t state_elements[PP_STATE_COUNT];

    /* Feature tensors computed by pre_frame(), and the compressed error spectrum kept for post_frame(). */
    float *error_mag;
    float *far_mag;
    float *error_cos;
    float *error_sin;
    float *error_ri;
    float *frame_reset;   /* [frames]; packet boundary only, NULL otherwise */

    unsigned int state_generation;
};

#define CARVE(dest, count, type)                                                        \
    do {                                                                                \
        void *ptr = NULL;                                                               \
        if ((count) != 0u && ck_carve(base, &cursor, (count), sizeof(type), &ptr) != 0) \
            return -1;                                                                  \
        if (base) (dest) = (type *)ptr;                                                 \
    } while (0)

/* One walk for sizing (base == NULL) and carving, so get_mem_size and init agree. */
static int pp_layout(UlcnetPrepost *p, unsigned char *base, const UlcnetGrid *grid, size_t *total) {
    const size_t spectrum = ulcnet_prepost_spectrum_elements(grid);
    const size_t spectrum_ri = ulcnet_prepost_spectrum_ri_elements(grid);
    UlcnetPrepost *self = NULL;
    size_t cursor = 0;

    CARVE(self, 1u, UlcnetPrepost);
    (void)self;
    CARVE(p->error_mag, spectrum, float);
    CARVE(p->far_mag, spectrum, float);
    CARVE(p->error_cos, spectrum, float);
    CARVE(p->error_sin, spectrum, float);
    CARVE(p->error_ri, spectrum_ri, float);
    CARVE(p->output, spectrum_ri, float);
    CARVE(p->frame_reset, ulcnet_prepost_frame_reset_elements(grid), float);

    *total = ck_align16_size(cursor);
    return MEM_SIZE_INVALID(*total) ? -1 : 0;
}
#undef CARVE

int ulcnet_prepost_config_defaults(UlcnetPrepostConfig *cfg, const UlcnetGrid *grid) {
    if (!cfg || ulcnet_grid_validate(grid) != ULCNET_GRID_OK) return ULCNET_PREPOST_ERR_ARG;
    memset(cfg, 0, sizeof(*cfg));
    cfg->grid = *grid;
    return ULCNET_PREPOST_OK;
}

static int pp_check_config(const UlcnetPrepostConfig *cfg) {
    if (!cfg) return -1;
    if (ulcnet_grid_validate(&cfg->grid) != ULCNET_GRID_OK) return -1;
    return ulcnet_registration_check(cfg->key_history, cfg->key_history_elements, cfg->value_history,
                                     cfg->value_history_elements, cfg->logit_history,
                                     cfg->logit_history_elements, cfg->h_gru, cfg->h_gru_elements);
}

size_t ulcnet_prepost_get_mem_size(const UlcnetPrepostConfig *cfg) {
    size_t total = 0;

    if (pp_check_config(cfg) != 0) return 0u;
    if (pp_layout(NULL, NULL, &cfg->grid, &total) != 0) return 0u;
    return total;
}

/* Zero the registered tensors; unregistered (NULL) ones are skipped. */
static void pp_zero_registered(UlcnetPrepost *p) {
    int id;
    for (id = 0; id < PP_STATE_COUNT; ++id)
        if (p->state[id]) memset(p->state[id], 0, p->state_elements[id] * sizeof(float));
}

/* Whole state buffers: a non-finite value anywhere in a window would reach `output` on a later frame. */
static int pp_registered_all_finite(const UlcnetPrepost *p) {
    int id;
    for (id = 0; id < PP_STATE_COUNT; ++id)
        if (p->state[id] && !skn_all_finite_f32(p->state[id], p->state_elements[id])) return 0;
    return 1;
}

UlcnetPrepost *ulcnet_prepost_init(const UlcnetPrepostConfig *cfg, void *pool, size_t bytes) {
    const size_t want = ulcnet_prepost_get_mem_size(cfg);
    UlcnetPrepost *p;
    size_t total = 0;

    if (!pool || want == 0u || bytes < want) return NULL;
    if (((uintptr_t)pool % (uintptr_t)PP_ALIGN) != 0u) return NULL;

    /* Zero the whole pool first, so a poisoned pool initialises like a zeroed one. */
    memset(pool, 0, want);
    p = (UlcnetPrepost *)pool;
    if (pp_layout(p, (unsigned char *)pool, &cfg->grid, &total) != 0) return NULL;
    if (total != want) return NULL;   /* sizing/carve agreement */

    p->grid = cfg->grid;
    p->state[PP_KEY_HISTORY] = cfg->key_history;
    p->state[PP_VALUE_HISTORY] = cfg->value_history;
    p->state[PP_LOGIT_HISTORY] = cfg->logit_history;
    p->state[PP_H_GRU] = cfg->h_gru;
    p->state_elements[PP_KEY_HISTORY] = cfg->key_history_elements;
    p->state_elements[PP_VALUE_HISTORY] = cfg->value_history_elements;
    p->state_elements[PP_LOGIT_HISTORY] = cfg->logit_history_elements;
    p->state_elements[PP_H_GRU] = cfg->h_gru_elements;
    pp_zero_registered(p);
    p->state_generation = 1u;
    return p;
}

void ulcnet_prepost_zero_state(UlcnetPrepost *p) {
    if (!p) return;
    pp_zero_registered(p);
    ++p->state_generation;
}

void ulcnet_prepost_reset(UlcnetPrepost *p) {
    if (!p) return;
    ulcnet_prepost_zero_state(p);
    memset(p->error_mag, 0, ulcnet_prepost_spectrum_elements(&p->grid) * sizeof(float));
    memset(p->far_mag, 0, ulcnet_prepost_spectrum_elements(&p->grid) * sizeof(float));
    memset(p->error_cos, 0, ulcnet_prepost_spectrum_elements(&p->grid) * sizeof(float));
    memset(p->error_sin, 0, ulcnet_prepost_spectrum_elements(&p->grid) * sizeof(float));
    memset(p->error_ri, 0, ulcnet_prepost_spectrum_ri_elements(&p->grid) * sizeof(float));
    memset(p->output, 0, ulcnet_prepost_spectrum_ri_elements(&p->grid) * sizeof(float));
    if (p->frame_reset) memset(p->frame_reset, 0, ulcnet_prepost_frame_reset_elements(&p->grid) * sizeof(float));
}

unsigned int ulcnet_prepost_state_generation(const UlcnetPrepost *p) {
    return p ? p->state_generation : 0u;
}

const UlcnetGrid *ulcnet_prepost_grid(const UlcnetPrepost *p) {
    return p ? &p->grid : NULL;
}

int ulcnet_prepost_pre_frame(UlcnetPrepost *p, int slot, const float *error_re, const float *error_im,
                             const float *far_re, const float *far_im, int event) {
    size_t bins, at;

    if (!p || !error_re || !error_im || !far_re || !far_im || slot < 0 || slot >= p->grid.frames_per_call ||
        (event != 0 && !p->frame_reset)) {
        return ULCNET_PREPOST_ERR_ARG;
    }
    bins = (size_t)p->grid.n_bins;
    at = (size_t)slot * bins;
    /* The NEON build stages the far planes in the start of `output`, which views() NaN-fills only after every frame's
     * front end. */
    ulcnet_front_end(p->grid.n_bins, error_re, error_im, far_re, far_im, p->error_mag + at, p->far_mag + at,
                     p->error_cos + at, p->error_sin + at, p->error_ri + 2u * at, p->output);
    if (p->frame_reset) p->frame_reset[slot] = event != 0 ? 1.0f : 0.0f;
    return ULCNET_PREPOST_OK;
}

int ulcnet_prepost_views(UlcnetPrepost *p, UlcnetPrepostInputs *inputs, UlcnetPrepostOutputs *outputs) {
    if (!p || !inputs || !outputs) return ULCNET_PREPOST_ERR_ARG;

    memset(inputs, 0, sizeof(*inputs));
    memset(outputs, 0, sizeof(*outputs));

    skn_fill_f32(p->output, ulcnet_prepost_spectrum_ri_elements(&p->grid), NAN);
    inputs->error_mag = p->error_mag;
    inputs->far_mag = p->far_mag;
    inputs->error_cos = p->error_cos;
    inputs->error_sin = p->error_sin;
    inputs->key_history = p->state[PP_KEY_HISTORY];
    inputs->value_history = p->state[PP_VALUE_HISTORY];
    inputs->logit_history = p->state[PP_LOGIT_HISTORY];
    inputs->h_gru = p->state[PP_H_GRU];
    inputs->spectrum_bins_elements = ulcnet_prepost_spectrum_elements(&p->grid);
    inputs->key_history_elements = p->state_elements[PP_KEY_HISTORY];
    inputs->value_history_elements = p->state_elements[PP_VALUE_HISTORY];
    inputs->logit_history_elements = p->state_elements[PP_LOGIT_HISTORY];
    inputs->h_gru_elements = p->state_elements[PP_H_GRU];
    inputs->frame_reset = p->frame_reset;
    inputs->frame_reset_elements = ulcnet_prepost_frame_reset_elements(&p->grid);

    outputs->output = p->output;
    outputs->key_history_out = p->state[PP_KEY_HISTORY];
    outputs->value_history_out = p->state[PP_VALUE_HISTORY];
    outputs->logit_history_out = p->state[PP_LOGIT_HISTORY];
    outputs->h_gru_out = p->state[PP_H_GRU];
    outputs->spectrum_ri_elements = ulcnet_prepost_spectrum_ri_elements(&p->grid);
    outputs->key_history_elements = p->state_elements[PP_KEY_HISTORY];
    outputs->value_history_elements = p->state_elements[PP_VALUE_HISTORY];
    outputs->logit_history_elements = p->state_elements[PP_LOGIT_HISTORY];
    outputs->h_gru_elements = p->state_elements[PP_H_GRU];
    return ULCNET_PREPOST_OK;
}

/* State is updated in place by the accelerator, so a bad run cannot be rolled back: restart the recurrent state (the
 * registered buffers; a runtime that holds the state itself sees the generation). */
int ulcnet_prepost_validate_run(UlcnetPrepost *p) {
    if (!p) return ULCNET_PREPOST_ERR_ARG;
    if (skn_all_finite_f32(p->output, ulcnet_prepost_spectrum_ri_elements(&p->grid)) && pp_registered_all_finite(p))
        return ULCNET_PREPOST_OK;
    ulcnet_prepost_zero_state(p);
    return ULCNET_PREPOST_ERR_NONFINITE;
}

int ulcnet_prepost_post_frame(const UlcnetPrepost *p, int slot, float *out_re, float *out_im) {
    size_t bins, at;

    if (!p || !out_re || !out_im || slot < 0 || slot >= p->grid.frames_per_call) return ULCNET_PREPOST_ERR_ARG;
    bins = (size_t)p->grid.n_bins;
    at = (size_t)slot * bins;
    /* The mask of `slot` is its window in the real plane and in the imaginary plane of `output`. */
    ulcnet_back_end(p->grid.n_bins, p->error_ri + 2u * at, p->output + at,
                    p->output + (size_t)p->grid.frames_per_call * bins + at, out_re, out_im);
    /* A finite mask can still overflow the inverse power, and a non-finite error bin passes straight through it. */
    return skn_all_finite_f32(out_re, bins) && skn_all_finite_f32(out_im, bins) ? ULCNET_PREPOST_OK
                                                                                 : ULCNET_PREPOST_ERR_NONFINITE;
}
