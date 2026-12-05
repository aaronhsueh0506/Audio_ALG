/* DeepFilterNet2 signal path outside the network (contract: dfn2_process.h): the ERB
 * and complex features, mask expansion, the deep filter and the attenuation limit, on spectra.
 * The framing is audiolib's, built by the application. */

#include "dfn2_process.h"

#include "utility/mem_align.h"
#include "utility/simd_kernel_nn.h"

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if SK_HAVE_NEON
#include <arm_neon.h>
#endif

/* Nonzero span [first, past-the-last) of each of `lines` matrix lines: line i holds m[i*line_step +
 * j*elem_step], j < len (all-zero line: [0, 0); no matrix: full). Rows of [rows][cols]:
 * (rows, cols, cols, 1); columns: (cols, rows, 1, cols). */
static void erb_spans(const float *m, int lines, int len, int line_step,
                      int elem_step, uint16_t *lo, uint16_t *hi) {
    for (int i = 0; i < lines; ++i) {
        int first = 0, last = len;
        if (m) {
            const float *line = m + (size_t)i * line_step;
            while (first < last && line[(size_t)first * elem_step] == 0.0f)
                ++first;
            while (last > first && line[(size_t)(last - 1) * elem_step] == 0.0f)
                --last;
            if (first == last) first = last = 0;
        }
        lo[i] = (uint16_t)first;
        hi[i] = (uint16_t)last;
    }
}

/* A state is usable once dfn2_state_init() recorded a grid. */
static int state_ready(const DFN2State *st) {
    return st && st->grid.n_bins > 0;
}

#define CARVE(dest, count, type)                                                        \
    do {                                                                                \
        void *ptr = NULL;                                                               \
        if ((count) != 0u && ck_carve(base, &cursor, (count), sizeof(type), &ptr) != 0) \
            return -1;                                                                  \
        if (base) (dest) = (type *)ptr;                                                 \
    } while (0)

/* The block's one walk: dfn2_state_mem_size() runs it with base==NULL, dfn2_state_init()
 * with the block and the header, so size and carve cannot disagree. */
static int state_layout(DFN2State *st, unsigned char *base, const DFN2Grid *g, size_t *total) {
    const size_t n_bins = (size_t)g->n_bins;
    const size_t n_erb = (size_t)g->n_erb;
    const size_t ring_bins = (size_t)g->ring * n_bins;
    size_t cursor = 0;

    CARVE(st->erb_norm_state, n_erb, float);
    CARVE(st->spec_norm_state, (size_t)g->df_bins, float);
    if (!g->mask_only) {   /* the deep filter's rings; the mask-only model keeps the noisy ring alone */
        CARVE(st->masked_re, ring_bins, float);
        CARVE(st->masked_im, ring_bins, float);
        CARVE(st->coef_ring, (size_t)g->ring * (size_t)g->df_bins * (size_t)g->df_order * 2u, float);
        CARVE(st->alpha_ring, (size_t)g->ring, float);
        CARVE(st->df_zero_row, (size_t)g->df_bins, float);
        CARVE(st->src_re, (size_t)g->df_order, const float *);
        CARVE(st->src_im, (size_t)g->df_order, const float *);
    }
    CARVE(st->noisy_ring_re, ring_bins, float);
    CARVE(st->noisy_ring_im, ring_bins, float);
    CARVE(st->scratch_power, n_bins, float);
    CARVE(st->scratch_erb_db, n_erb, float);
    CARVE(st->scratch_bin_gain, n_bins, float);
    CARVE(st->erb_fwd_lo, n_bins, uint16_t);
    CARVE(st->erb_fwd_hi, n_bins, uint16_t);
    CARVE(st->erb_fwd_k0, n_erb, uint16_t);
    CARVE(st->erb_fwd_k1, n_erb, uint16_t);
    CARVE(st->erb_inv_lo, n_erb, uint16_t);
    CARVE(st->erb_inv_hi, n_erb, uint16_t);

    *total = ck_align16_size(cursor);
    return MEM_SIZE_INVALID(*total) ? -1 : 0;
}
#undef CARVE

size_t dfn2_state_mem_size(const DFN2Grid *grid) {
    size_t total = 0;
    if (dfn2_grid_validate(grid) != DFN2_GRID_OK) return 0;
    if (state_layout(NULL, NULL, grid, &total) != 0) return 0;
    return total;
}

void dfn2_set_erb_matrices(DFN2State *st,
                             const float *erb_fwd,
                             const float *erb_inv) {
    int n_bins;
    int n_erb;
    if (!state_ready(st)) return;
    n_bins = st->grid.n_bins;
    n_erb = st->grid.n_erb;
    st->erb_fwd = erb_fwd;
    st->erb_inv = erb_inv;
    erb_spans(erb_fwd, n_bins, n_erb, n_erb, 1,
              st->erb_fwd_lo, st->erb_fwd_hi);
    erb_spans(erb_fwd, n_erb, n_bins, 1, n_erb,
              st->erb_fwd_k0, st->erb_fwd_k1);
    erb_spans(erb_inv, n_erb, n_bins, n_bins, 1,
              st->erb_inv_lo, st->erb_inv_hi);
}

int dfn2_erb_tables_valid(const DFN2Grid *grid, const float *erb_fwd, const float *erb_inv) {
    const size_t n_bins = grid ? (size_t)grid->n_bins : 0u;
    const size_t n_erb = grid ? (size_t)grid->n_erb : 0u;
    size_t i, bin;
    if (!grid || !erb_fwd || !erb_inv) return 0;
    for (i = 0; i < n_bins * n_erb; ++i)
        if (!(erb_fwd[i] >= 0.0f && erb_fwd[i] <= FLT_MAX)) return 0;
    for (i = 0; i < n_bins * n_erb; ++i)
        if (!(erb_inv[i] >= 0.0f && erb_inv[i] <= 1.0f)) return 0;
    for (bin = 0; bin < n_bins; ++bin) {
        float gain = 0.0f;
        for (i = 0; i < n_erb; ++i) gain += erb_inv[i * n_bins + bin];
        if (gain != 1.0f) return 0;
    }
    return 1;
}

/* The linspace seed of one bin: a line from lo to hi held between the two ends, so a span wide enough to
 * cancel in float (lo + (hi - lo) rounding to 0) cannot drop the last bin below its configured end. */
static float norm_seed_linear(float lo, float hi, float position) {
    float v = lo + position * (hi - lo);
    float vmin = lo < hi ? lo : hi, vmax = lo < hi ? hi : lo;
    return v < vmin ? vmin : (v > vmax ? vmax : v);
}

/* The state at its start: normalisers at their linspace initial values, ERB spans derived from
 * the matrices the state holds (none after init: spans full; a reset keeps the pointers). */
static void state_begin(DFN2State *st) {
    const DFN2Grid *grid = &st->grid;
    dfn2_set_erb_matrices(st, st->erb_fwd, st->erb_inv);
    for (int b = 0; b < grid->n_erb; ++b) {
        float position = (float)b / (float)(grid->n_erb - 1);
        st->erb_norm_state[b] = DFN2_ERB_NORM_INIT_LO_DB + position *
            (DFN2_ERB_NORM_INIT_HI_DB - DFN2_ERB_NORM_INIT_LO_DB);
    }
    for (int k = 0; k < grid->df_bins; ++k) {
        float position = (float)k / (float)(grid->df_bins - 1);
        st->spec_norm_state[k] = norm_seed_linear(DFN2_SPEC_NORM_INIT_LO, DFN2_SPEC_NORM_INIT_HI, position);
    }
}

int dfn2_state_init(DFN2State *st, void *block, size_t bytes, const DFN2Grid *grid) {
    size_t need;
    size_t total = 0;
    if (!st) return -1;
    memset(st, 0, sizeof(*st));
    need = dfn2_state_mem_size(grid);
    if (need == 0 || !block || bytes < need || !MEM_IS_ALIGNED16(block)) return -1;
    memset(block, 0, need);
    st->grid = *grid;
    if (state_layout(st, (unsigned char *)block, grid, &total) != 0 || total != need) {
        memset(st, 0, sizeof(*st));
        return -1;
    }
    st->block = block;
    st->block_bytes = need;
    state_begin(st);
    return 0;
}

void dfn2_state_reset(DFN2State *st) {
    if (!state_ready(st)) return;
    memset(st->block, 0, st->block_bytes);
    st->stream_frame_index = 0;
    state_begin(st);
}

/* ERB and complex features of one spectrum. The ERB matrix is the caller-loaded raw float32,
 * bin-major [n_bins][n_bands]. */
#if defined(__GNUC__) && !defined(__clang__)
/* gcc on 32-bit ARM warns that the scalar tail after the NEON loop cannot reach iteration
 * 2^30 (an error under -Werror); the tail is correct for every df_bins. */
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Waggressive-loop-optimizations"
#endif
void dfn2_compute_features(DFN2State *st,
                           const float *spec_re, const float *spec_im,
                           float *feat_erb, float *feat_spec) {
    if (!state_ready(st) || !spec_re || !spec_im || !feat_erb || !feat_spec)
        return;
    const int n_bins = st->grid.n_bins;
    const int n_bands = st->grid.n_erb;
    const int df_bins = st->grid.df_bins;
    const float analysis_scale = dfn2_stft_scale(st->grid.n_fft);
    const float scale2 = analysis_scale * analysis_scale;
    const float erb_alpha = st->grid.erb_norm_alpha;
    const float spec_alpha = st->grid.spec_norm_alpha;
    float *power = st->scratch_power;
    float *erb_work = st->scratch_erb_db;
    float *erb_state = st->erb_norm_state;
    float *spec_state = st->spec_norm_state;

    memset(erb_work, 0, (size_t)n_bands * sizeof(float));
    skn_power_scale_f32(power, spec_re, spec_im, (size_t)n_bins, scale2);
    /* Each band accumulates its bins in ascending k over its nonzero range; a non-finite power
     * takes its whole row (Inf/NaN times 0 is NaN), walked bin by bin. */
    if (skn_all_finite_f32(power, (size_t)n_bins)) {
        /* n_bands is a multiple of 4 (dfn2_grid_make): the kernel runs bands in fours. */
        skn_erb_forward_banded_f32(power, st->erb_fwd, st->erb_fwd_k0, st->erb_fwd_k1, n_bands,
                                   erb_work);
    } else {
        for (int k = 0; k < n_bins; ++k) {
            float p = power[k];
            const float *row = st->erb_fwd + (size_t)k * n_bands;
            int finite = isfinite(p);
            int hi = finite ? st->erb_fwd_hi[k] : n_bands;
            for (int b = finite ? st->erb_fwd_lo[k] : 0; b < hi; ++b)
                erb_work[b] += p * row[b];
        }
    }
    for (int b = 0; b < n_bands; ++b) {
        float db = 10.0f * log10f(erb_work[b] + DFN2_ERB_LOG_FLOOR);
        float mean = erb_alpha * erb_state[b] + (1.0f - erb_alpha) * db;
        erb_state[b] = mean;
        feat_erb[b] = (db - mean) / DFN2_ERB_NORM_SCALE_DB;
    }
    {
        int k = 0;
#if SK_HAVE_NEON
        float32x4_t va = vdupq_n_f32(spec_alpha);
        float32x4_t vb = vdupq_n_f32(1.0f - spec_alpha);
        float32x4_t veps = vdupq_n_f32(DFN2_SPEC_NORM_EPS);
        float32x4_t vscale = vdupq_n_f32(analysis_scale);
        for (; k + 4 <= df_bins; k += 4) {
            float32x4_t magnitude = vsqrtq_f32(vld1q_f32(power + k));
            float32x4_t state = vaddq_f32(
                vmulq_f32(va, vld1q_f32(spec_state + k)),
                vmulq_f32(vb, magnitude));
            float32x4_t denom = vsqrtq_f32(vaddq_f32(state, veps));
            vst1q_f32(spec_state + k, state);
            vst1q_f32(feat_spec + k,
                      vdivq_f32(vmulq_f32(vld1q_f32(spec_re + k), vscale),
                                denom));
            vst1q_f32(feat_spec + df_bins + k,
                      vdivq_f32(vmulq_f32(vld1q_f32(spec_im + k), vscale),
                                denom));
        }
#endif
        for (; k < df_bins; ++k) {
            float state = spec_alpha * spec_state[k] +
                (1.0f - spec_alpha) * sqrtf(power[k]);
            float denom = sqrtf(state + DFN2_SPEC_NORM_EPS);
            spec_state[k] = state;
            feat_spec[k] = spec_re[k] * analysis_scale / denom;
            feat_spec[df_bins + k] = spec_im[k] * analysis_scale / denom;
        }
    }
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

/* enh = noisy*lim + enh*mix, expressed as sk_ema_f32 (state=enh, x=noisy, alpha=mix, beta=lim). */
void dfn2_apply_atten_lim(int n_bins,
                          const float *noisy_re, const float *noisy_im,
                          float *enh_re, float *enh_im,
                          float atten_lim_db) {
    float lim, mix;
    if (n_bins <= 0 || !noisy_re || !noisy_im || !enh_re || !enh_im ||
        !isfinite(atten_lim_db) || atten_lim_db == 0.0f) return;
    lim = powf(10.0f, -fabsf(atten_lim_db) / 20.0f);
    mix = 1.0f - lim;
    sk_ema_f32(enh_re, noisy_re, mix, lim, n_bins);
    sk_ema_f32(enh_im, noisy_im, mix, lim, n_bins);
}

/* Stage 1 (the mask-only model): out = in * (mask expanded over the full band). */
static void df_mask_spectrum(DFN2State *st, const float *erb_mask,
                             const float *in_re, const float *in_im,
                             float *out_re, float *out_im) {
    const int n_bins = st->grid.n_bins;
    skn_erb_expand_mask_f32(erb_mask, st->erb_inv, st->erb_inv_lo,
                            st->erb_inv_hi, n_bins, st->grid.n_erb,
                            st->scratch_bin_gain);
    skn_mul_f32(out_re, in_re, st->scratch_bin_gain, (size_t)n_bins);
    skn_mul_f32(out_im, in_im, st->scratch_bin_gain, (size_t)n_bins);
}

int dfn2_enhance_spectrum_stream(DFN2State *st,
                        const float *current_spec_re,
                        const float *current_spec_im,
                        int heads_valid,
                        const float *erb_mask,
                        const float *coefs,
                        float alpha,
                        float atten_lim_db,
                        float *out_re,
                        float *out_im,
                        long long *output_frame_index) {
    long long current;
    long long head_frame;
    int current_slot;
    int head_slot;

    if (!state_ready(st) || !current_spec_re || !current_spec_im || !out_re ||
        !out_im)
        return -1;
    const int n_bins = st->grid.n_bins;
    const int ring = st->grid.ring;
    const int mask_lookahead = st->grid.mask_lookahead;
    const int mask_only = st->grid.mask_only;
    const size_t row = (size_t)n_bins;

    /* Frame 0's heads arrive with input frame mask_lookahead; a misaligned mask would still be
     * finite, so the timing is enforced here. */
    current = st->stream_frame_index;
    if (current < mask_lookahead) {
        if (heads_valid) return -1;
    } else if (!heads_valid || !erb_mask || !isfinite(atten_lim_db) ||
               (!mask_only && (!coefs || !isfinite(alpha)))) {
        return -1;
    }
    ++st->stream_frame_index;
    current_slot = (int)(current % ring);
    memcpy(st->noisy_ring_re + (size_t)current_slot * row, current_spec_re,
           row * sizeof(float));
    memcpy(st->noisy_ring_im + (size_t)current_slot * row, current_spec_im,
           row * sizeof(float));
    if (current < mask_lookahead) return 0;

    head_frame = current - mask_lookahead;
    head_slot = (int)(head_frame % ring);
    if (mask_only) {
        df_mask_spectrum(st, erb_mask, st->noisy_ring_re + (size_t)head_slot * row,
                         st->noisy_ring_im + (size_t)head_slot * row, out_re, out_im);
        dfn2_apply_atten_lim(n_bins, st->noisy_ring_re + (size_t)head_slot * row,
                             st->noisy_ring_im + (size_t)head_slot * row,
                             out_re, out_im, atten_lim_db);
        if (output_frame_index) *output_frame_index = head_frame;
        return 1;
    }

    long long target_frame;
    int target_slot;
    const int df_bins = st->grid.df_bins;
    const int df_order = st->grid.df_order;
    const int df_lookahead = st->grid.df_lookahead;
    const int df_history = st->grid.df_history;
    const size_t frame_coefs = (size_t)df_bins * (size_t)df_order * 2u;

    df_mask_spectrum(st, erb_mask, st->noisy_ring_re + (size_t)head_slot * row,
                     st->noisy_ring_im + (size_t)head_slot * row,
                     st->masked_re + (size_t)head_slot * row,
                     st->masked_im + (size_t)head_slot * row);
    memcpy(st->coef_ring + (size_t)head_slot * frame_coefs, coefs,
           frame_coefs * sizeof(float));
    st->alpha_ring[head_slot] = alpha;

    /* cascade: the newest masked source is head_frame, the output target is df_lookahead behind */
    target_frame = head_frame - df_lookahead;
    if (target_frame < 0) return 0;
    target_slot = (int)(target_frame % ring);
    alpha = st->alpha_ring[target_slot];
    if (alpha < 0.0f) alpha = 0.0f;
    if (alpha > 1.0f) alpha = 1.0f;

    /* the taps' source rows are per frame: resolve once; before the stream start a row of 0.0f */
    for (int tap = 0; tap < df_order; ++tap) {
        long long source_frame = target_frame - df_history + tap;
        int slot = source_frame >= 0 ? (int)(source_frame % ring) : -1;
        st->src_re[tap] = slot >= 0 ? st->masked_re + (size_t)slot * row
                                    : st->df_zero_row;
        st->src_im[tap] = slot >= 0 ? st->masked_im + (size_t)slot * row
                                    : st->df_zero_row;
    }
    {
        /* One frame of the deep filter on bins [0, df_bins): each bin sums df_order complex taps over
         * the source rows, then mixes with the unfiltered target frame by alpha. out_* must not alias
         * a source row or the coefficients. */
        const float *target_re = st->masked_re + (size_t)target_slot * row;
        const float *target_im = st->masked_im + (size_t)target_slot * row;
        const float beta = 1.0f - alpha;
        skn_ctaps_mac_f32(out_re, out_im, (size_t)df_bins, (size_t)df_order,
                          st->src_re, st->src_im,
                          st->coef_ring + (size_t)target_slot * frame_coefs);
        sk_ema_f32(out_re, target_re, alpha, beta, df_bins);
        sk_ema_f32(out_im, target_im, alpha, beta, df_bins);
        for (int k = df_bins; k < n_bins; ++k) {
            out_re[k] = target_re[k];
            out_im[k] = target_im[k];
        }
    }
    dfn2_apply_atten_lim(n_bins, st->noisy_ring_re + (size_t)target_slot * row,
                         st->noisy_ring_im + (size_t)target_slot * row,
                         out_re, out_im, atten_lim_db);
    if (output_frame_index) *output_frame_index = target_frame;
    return 1;
}

/* ---- Model I/O: the graph's feature windows and the registered recurrent state. */

#define CARVE(dest, count, type)                                                        \
    do {                                                                                \
        void *ptr = NULL;                                                               \
        if ((count) != 0u && ck_carve(base, &cursor, (count), sizeof(type), &ptr) != 0) \
            return -1;                                                                  \
        if (base) (dest) = (type *)ptr;                                                 \
    } while (0)

/* The block's one walk, shared by dfn2_model_io_mem_size() (base==NULL) and dfn2_model_io_init(). */
static int io_layout(DFN2ModelIoState *state, unsigned char *base, const DFN2Grid *g, size_t *total) {
    size_t cursor = 0;

    CARVE(state->erb, (size_t)g->input_frames * (size_t)g->n_erb, float);
    CARVE(state->spec, (size_t)2 * (size_t)g->input_frames * (size_t)g->df_bins, float);

    *total = ck_align16_size(cursor);
    return MEM_SIZE_INVALID(*total) ? -1 : 0;
}
#undef CARVE

size_t dfn2_model_io_mem_size(const DFN2Grid *grid) {
    size_t total = 0;
    if (dfn2_grid_validate(grid) != DFN2_GRID_OK) return 0;
    if (io_layout(NULL, NULL, grid, &total) != 0) return 0;
    return total;
}

/* Zero the registered arrays (none: no-op). */
static void io_zero_registered(DFN2ModelIoState *state) {
    if (state->h_gru) memset(state->h_gru, 0, state->h_gru_elements * sizeof(float));
    if (state->df_convp_history) memset(state->df_convp_history, 0, state->df_convp_history_elements * sizeof(float));
}

int dfn2_model_io_init(DFN2ModelIoState *state, void *block, size_t bytes, const DFN2Grid *grid, float *h_gru,
                       size_t h_gru_elements, float *df_convp_history, size_t df_convp_history_elements) {
    size_t want;
    size_t total = 0;

    if (!state) return -1;
    memset(state, 0, sizeof(*state));
    want = dfn2_model_io_mem_size(grid);
    if (want == 0u || !block || bytes < want || !MEM_IS_ALIGNED16(block)) return -1;
    if (dfn2_registration_check(grid->mask_only, h_gru, h_gru_elements, df_convp_history,
                                df_convp_history_elements) != 0)
        return -1;
    memset(block, 0, want);
    if (io_layout(state, (unsigned char *)block, grid, &total) != 0 || total != want) {
        memset(state, 0, sizeof(*state));
        return -1;
    }
    state->block = block;
    state->block_bytes = want;
    state->n_erb = grid->n_erb;
    state->df_bins = grid->df_bins;
    state->mask_lookahead = grid->mask_lookahead;
    state->frames_per_call = grid->frames_per_call;
    state->input_frames = grid->input_frames;
    state->state_generation = 1u;
    state->h_gru = h_gru;
    state->h_gru_elements = h_gru_elements;
    state->df_convp_history = df_convp_history;   /* NULL / 0 for the mask-only model (registration_check) */
    state->df_convp_history_elements = df_convp_history_elements;
    io_zero_registered(state);
    return 0;
}

unsigned int dfn2_model_io_ready_frames(const DFN2ModelIoState *state) {
    if (!state || state->n_erb == 0) return 0u;
    if (state->frames_per_call > 1) return (unsigned int)state->frames_per_call;
    return (unsigned int)state->mask_lookahead + 1u;
}

/* Slide a feature window by one frame, the newest in the last slot: `window` is [window_frames][n_erb]. */
static void io_push_erb(float *window, const float *frame, int n_erb, int window_frames) {
    if (!window || !frame || n_erb <= 0 || window_frames <= 0) return;
    memmove(window, window + n_erb, (size_t)(window_frames - 1) * (size_t)n_erb * sizeof(float));
    memcpy(window + (size_t)(window_frames - 1) * (size_t)n_erb, frame, (size_t)n_erb * sizeof(float));
}

/* As io_push_erb for [2][window_frames][df_bins]; frame is [2][df_bins]. */
static void io_push_spec(float *window, const float *frame, int df_bins, int window_frames) {
    if (!window || !frame || df_bins <= 0 || window_frames <= 0) return;
    for (int channel = 0; channel < 2; ++channel) {
        float *plane = window + (size_t)channel * (size_t)window_frames * (size_t)df_bins;
        memmove(plane, plane + df_bins, (size_t)(window_frames - 1) * (size_t)df_bins * sizeof(float));
        memcpy(plane + (size_t)(window_frames - 1) * (size_t)df_bins, frame + (size_t)channel * df_bins,
               (size_t)df_bins * sizeof(float));
    }
}

int dfn2_model_io_push_features(DFN2ModelIoState *state, const float *erb, const float *spec) {
    const unsigned int ready = dfn2_model_io_ready_frames(state);

    if (!state || !erb || !spec || ready == 0u) return -1;
    io_push_erb(state->erb, erb, state->n_erb, state->input_frames);
    io_push_spec(state->spec, spec, state->df_bins, state->input_frames);
    /* Counts up to ready_frames(), then steps back by N after each complete call. */
    if (state->feature_frames_seen == ready)
        state->feature_frames_seen -= (unsigned int)state->frames_per_call;
    if (state->feature_frames_seen < ready)
        ++state->feature_frames_seen;
    return state->feature_frames_seen == ready ? 1 : 0;
}

int dfn2_model_io_validate_state(const DFN2ModelIoState *state) {
    if (!state) return -1;
    if (!state->h_gru) return 0;   /* nothing registered: nothing to scan */
    return skn_all_finite_f32(state->h_gru, state->h_gru_elements) &&
           (!state->df_convp_history ||
            skn_all_finite_f32(state->df_convp_history, state->df_convp_history_elements))
               ? 0 : -1;
}

void dfn2_model_io_reset(DFN2ModelIoState *state) {
    if (!state) return;
    if (state->block) memset(state->block, 0, state->block_bytes);
    io_zero_registered(state);
    state->feature_frames_seen = 0u;
    ++state->state_generation;
}

void dfn2_model_io_zero_recurrent(DFN2ModelIoState *state) {
    if (!state) return;
    io_zero_registered(state);
    ++state->state_generation;
}

unsigned int dfn2_model_io_state_generation(const DFN2ModelIoState *state) {
    return state ? state->state_generation : 0u;
}

/* ---- DeepFilterNet2 per-frame functions: the signal path and the model I/O windows above behind one object with the
 * pool carve. Requires -ffp-contract=off. No heap in _init, no globals, no stdio. */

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

/* One region of the pool: `count` elements of `type` into `dest`; a zero count (the mask-only model's
 * deep-filter heads and identity coefficients) is not carved and leaves `dest` NULL. */
#define CARVE(dest, count, type)                                                        \
    do {                                                                                \
        void *ptr = NULL;                                                               \
        if ((count) != 0u && ck_carve(base, &cursor, (count), sizeof(type), &ptr) != 0) \
            return -1;                                                                  \
        if (base) (dest) = (type *)ptr;                                                 \
    } while (0)

/* The layout walk shared by get_mem_size and init so their order agrees: base==NULL sizes
 * it, otherwise it also carves (sub-blocks returned via blocks). */
static int pp_layout(DFN2Prepost *p, unsigned char *base, const DFN2Grid *grid, size_t *total, PpBlocks *blocks) {
    DFN2Prepost *self = NULL;
    size_t cursor = 0;

    blocks->state_bytes = dfn2_state_mem_size(grid);
    blocks->io_bytes = dfn2_model_io_mem_size(grid);
    if (blocks->state_bytes == 0u || blocks->io_bytes == 0u) return -1;

    CARVE(self, 1u, DFN2Prepost);
    (void)self;
    CARVE(p->dsp, 1u, DFN2State);
    CARVE(blocks->state, blocks->state_bytes, unsigned char);
    CARVE(p->io, 1u, DFN2ModelIoState);
    CARVE(blocks->io, blocks->io_bytes, unsigned char);
    CARVE(p->feat_erb, (size_t)grid->n_erb, float);
    CARVE(p->feat_spec, 2u * (size_t)grid->df_bins, float);
    CARVE(p->head_erb_mask, dfn2_prepost_erb_mask_elements(grid), float);
    CARVE(p->head_coefs, dfn2_prepost_coefs_elements(grid), float);
    CARVE(p->head_alpha, dfn2_prepost_alpha_elements(grid), float);
    CARVE(p->skip_mask, (size_t)grid->n_erb, float);
    CARVE(p->skip_coefs, PP_FRAME_COEFS(grid), float);

    *total = ck_align16_size(cursor);
    return MEM_SIZE_INVALID(*total) ? -1 : 0;
}
#undef CARVE

int dfn2_prepost_config_defaults(DFN2PrepostConfig *cfg, const DFN2Grid *grid) {
    if (!cfg || dfn2_grid_validate(grid) != DFN2_GRID_OK) return DFN2_PREPOST_ERR_ARG;
    memset(cfg, 0, sizeof(*cfg));
    cfg->grid = *grid;
    cfg->atten_lim_db = 0.0f;
    return DFN2_PREPOST_OK;
}

static int pp_check_config(const DFN2PrepostConfig *cfg) {
    if (!cfg) return -1;
    if (dfn2_grid_validate(&cfg->grid) != DFN2_GRID_OK) return -1;
    /* Both ERB matrices are required (features and mask expansion). */
    if (!cfg->erb_fwd || !cfg->erb_inv) return -1;
    if (!isfinite(cfg->atten_lim_db)) return -1;
    return dfn2_registration_check(cfg->grid.mask_only, cfg->h_gru, cfg->h_gru_elements, cfg->df_convp_history,
                                   cfg->df_convp_history_elements);
}

size_t dfn2_prepost_get_mem_size(const DFN2PrepostConfig *cfg) {
    size_t total = 0;
    PpBlocks blocks;

    if (pp_check_config(cfg) != 0) return 0u;
    if (pp_layout(NULL, NULL, &cfg->grid, &total, &blocks) != 0) return 0u;
    return total;
}

DFN2Prepost *dfn2_prepost_init(const DFN2PrepostConfig *cfg, void *pool, size_t bytes) {
    const size_t want = dfn2_prepost_get_mem_size(cfg);
    DFN2Prepost *p;
    size_t total = 0;
    PpBlocks blocks;
    int i;

    if (!pool || want == 0u || bytes < want) return NULL;
    if (((uintptr_t)pool % (uintptr_t)PP_ALIGN) != 0u) return NULL;
    if (!dfn2_erb_tables_valid(&cfg->grid, cfg->erb_fwd, cfg->erb_inv)) return NULL;

    /* Zero the whole pool first, so a poisoned pool initialises like a zeroed one. */
    memset(pool, 0, want);
    p = (DFN2Prepost *)pool;
    if (pp_layout(p, (unsigned char *)pool, &cfg->grid, &total, &blocks) != 0) return NULL;
    if (total != want) return NULL;   /* sizing/carve agreement */

    p->grid = cfg->grid;
    p->atten_lim_db = cfg->atten_lim_db;
    for (i = 0; i < cfg->grid.n_erb; ++i) p->skip_mask[i] = 1.0f;
    if (p->skip_coefs) memset(p->skip_coefs, 0, PP_FRAME_COEFS(&cfg->grid) * sizeof(float));

    if (dfn2_state_init(p->dsp, blocks.state, blocks.state_bytes, &p->grid) != 0 ||
        dfn2_model_io_init(p->io, blocks.io, blocks.io_bytes, &p->grid, cfg->h_gru, cfg->h_gru_elements,
                           cfg->df_convp_history, cfg->df_convp_history_elements) != 0)
        return NULL;
    dfn2_set_erb_matrices(p->dsp, cfg->erb_fwd, cfg->erb_inv);
    p->output_frame = -1;
    return p;
}

void dfn2_prepost_zero_state(DFN2Prepost *p) {
    if (p) dfn2_model_io_zero_recurrent(p->io);
}

void dfn2_prepost_reset(DFN2Prepost *p) {
    if (!p) return;
    dfn2_state_reset(p->dsp);   /* the DSP state keeps the borrowed ERB matrices */
    dfn2_model_io_reset(p->io);
    p->output_frame = -1;
}

unsigned int dfn2_prepost_state_generation(const DFN2Prepost *p) {
    return p ? dfn2_model_io_state_generation(p->io) : 0u;
}

const DFN2Grid *dfn2_prepost_grid(const DFN2Prepost *p) {
    return p ? &p->grid : NULL;
}

int dfn2_prepost_set_erb_matrices(DFN2Prepost *p, const float *erb_fwd, const float *erb_inv) {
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

int dfn2_prepost_pre_frame(DFN2Prepost *p, const float *est_re, const float *est_im) {
    if (!p || !est_re || !est_im) return DFN2_PREPOST_ERR_ARG;
    dfn2_compute_features(p->dsp, est_re, est_im, p->feat_erb, p->feat_spec);
    return dfn2_model_io_push_features(p->io, p->feat_erb, p->feat_spec);
}

int dfn2_prepost_views(DFN2Prepost *p, DFN2PrepostInputs *inputs, DFN2PrepostOutputs *outputs) {
    if (!p || !inputs || !outputs) return DFN2_PREPOST_ERR_ARG;

    memset(inputs, 0, sizeof(*inputs));
    memset(outputs, 0, sizeof(*outputs));

    /* NaN-fill the heads so a partial accelerator write fails validate_run; the recurrent state is
     * the accelerator's input too and is left as is. */
    skn_fill_f32(p->head_erb_mask, dfn2_prepost_erb_mask_elements(&p->grid), NAN);
    skn_fill_f32(p->head_coefs, dfn2_prepost_coefs_elements(&p->grid), NAN);   /* 0 elements: mask-only */
    skn_fill_f32(p->head_alpha, dfn2_prepost_alpha_elements(&p->grid), NAN);

    inputs->erb = p->io->erb;
    inputs->spec = p->io->spec;
    inputs->h_gru = p->io->h_gru;
    inputs->h_gru_elements = p->io->h_gru_elements;
    inputs->df_convp_history = p->io->df_convp_history;   /* NULL / 0 for the mask-only model */
    inputs->df_convp_history_elements = p->io->df_convp_history_elements;
    inputs->erb_elements = dfn2_prepost_erb_elements(&p->grid);
    inputs->spec_elements = dfn2_prepost_spec_elements(&p->grid);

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
    int ok;
    if (!p) return DFN2_PREPOST_ERR_ARG;

    /* A non-finite head or state element (the accelerator overwrote the state in place) zeroes
     * both registered tensors and advances the state generation once. */
    ok = skn_all_within_f32(p->head_erb_mask, dfn2_prepost_erb_mask_elements(&p->grid), DFN2_PREPOST_HEAD_LIMIT) &&
        skn_all_within_f32(p->head_coefs, dfn2_prepost_coefs_elements(&p->grid), DFN2_PREPOST_HEAD_LIMIT) &&
        skn_all_finite_f32(p->head_alpha, dfn2_prepost_alpha_elements(&p->grid)) &&   /* 0 elements pass */
        dfn2_model_io_validate_state(p->io) == 0;
    if (ok) return DFN2_PREPOST_OK;
    dfn2_prepost_zero_state(p);
    return DFN2_PREPOST_ERR_NONFINITE;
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
