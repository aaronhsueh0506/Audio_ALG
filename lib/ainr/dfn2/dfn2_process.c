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
#define DF_COMMON_HAVE_NEON SK_HAVE_NEON

/* ERB and complex features of one spectrum. erb_fwd: caller-loaded matrix, raw float32,
 * bin-major [n_bins][n_bands]. */
#if defined(__GNUC__) && !defined(__clang__)
/* gcc on 32-bit ARM warns that the scalar tail after the NEON loop cannot reach iteration
 * 2^30 (an error under -Werror); the tail is correct for every df_bins. */
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Waggressive-loop-optimizations"
#endif
static inline void df_common_features(
    const float *spec_re, const float *spec_im,
    const float *erb_fwd, const uint16_t *fwd_lo, const uint16_t *fwd_hi,
    const uint16_t *band_k0, const uint16_t *band_k1,
    int n_bins, int n_bands, int df_bins,
    float analysis_scale, float log_floor,
    float erb_alpha, float erb_scale, float *erb_state,
    float spec_alpha, float spec_eps, float *spec_state,
    float *power, float *erb_work, float *feat_erb, float *feat_spec) {
    float scale2 = analysis_scale * analysis_scale;
    memset(erb_work, 0, (size_t)n_bands * sizeof(float));
    skn_power_scale_f32(power, spec_re, spec_im, (size_t)n_bins, scale2);
    /* Each band accumulates its bins in ascending k over its nonzero range. A
     * non-finite power takes its whole row (Inf/NaN times 0 is NaN), walked bin by
     * bin; other frames run band by band with accumulators in registers. */
    if (skn_all_finite_f32(power, (size_t)n_bins)) {
        /* n_bands is a multiple of 4 (dfn2_grid_make): the kernel runs bands in fours. */
        skn_erb_forward_banded_f32(power, erb_fwd, band_k0, band_k1, n_bands,
                                   erb_work);
    } else {
        for (int k = 0; k < n_bins; ++k) {
            float p = power[k];
            const float *row = erb_fwd + (size_t)k * n_bands;
            int finite = isfinite(p);
            int hi = finite ? fwd_hi[k] : n_bands;
            for (int b = finite ? fwd_lo[k] : 0; b < hi; ++b)
                erb_work[b] += p * row[b];
        }
    }
    for (int b = 0; b < n_bands; ++b) {
        float db = 10.0f * log10f(erb_work[b] + log_floor);
        float mean = erb_alpha * erb_state[b] + (1.0f - erb_alpha) * db;
        erb_state[b] = mean;
        feat_erb[b] = (db - mean) / erb_scale;
    }
    {
        int k = 0;
#if DF_COMMON_HAVE_NEON
        float32x4_t va = vdupq_n_f32(spec_alpha);
        float32x4_t vb = vdupq_n_f32(1.0f - spec_alpha);
        float32x4_t veps = vdupq_n_f32(spec_eps);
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
            float denom = sqrtf(state + spec_eps);
            spec_state[k] = state;
            feat_spec[k] = spec_re[k] * analysis_scale / denom;
            feat_spec[df_bins + k] = spec_im[k] * analysis_scale / denom;
        }
    }
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

/* enh = noisy*lim + enh*mix, expressed as sk_ema_f32 (state=enh, x=noisy,
 * alpha=mix, beta=lim). */
static inline void df_common_atten_lim(const float *noisy_re,
                                       const float *noisy_im,
                                       float *enh_re, float *enh_im, int bins,
                                       float atten_lim_db) {
    float lim, mix;
    if (atten_lim_db == 0.0f) return;
    lim = powf(10.0f, -fabsf(atten_lim_db) / 20.0f);
    mix = 1.0f - lim;
    sk_ema_f32(enh_re, noisy_re, mix, lim, bins);
    sk_ema_f32(enh_im, noisy_im, mix, lim, bins);
}

/* One frame of the deep filter on bins [0, df_bins): each bin sums `taps` complex taps over the
 * source rows (one per tap, oldest first), then mixes with the unfiltered `mix` frame by alpha.
 * out_ *must not alias a source row or the coefficients. */
static inline void df_common_deep_filter(
    const float *const *src_re, const float *const *src_im, int taps,
    const float *coefs, float alpha,
    const float *mix_re, const float *mix_im,
    float *out_re, float *out_im, int df_bins) {
    const float beta = 1.0f - alpha;
    skn_ctaps_mac_f32(out_re, out_im, (size_t)df_bins, (size_t)taps,
                      src_re, src_im, coefs);
    sk_ema_f32(out_re, mix_re, alpha, beta, df_bins);
    sk_ema_f32(out_im, mix_im, alpha, beta, df_bins);
}

/* Nonzero span of each of `lines` matrix lines: line i holds
 * m[i*line_step + j*elem_step] for j < len; the span is the first nonzero j to one
 * past the last (all-zero line: [0, 0); no matrix: full). Rows of [rows][cols]:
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

/* ---- State ---- */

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

void dfn2_compute_features(DFN2State *st,
                           const float *spec_re, const float *spec_im,
                           float *feat_erb, float *feat_spec) {
    if (!state_ready(st) || !spec_re || !spec_im || !feat_erb || !feat_spec)
        return;
    df_common_features(
        spec_re, spec_im, st->erb_fwd, st->erb_fwd_lo, st->erb_fwd_hi,
        st->erb_fwd_k0, st->erb_fwd_k1, st->grid.n_bins, st->grid.n_erb,
        st->grid.df_bins,
        dfn2_stft_scale(st->grid.n_fft), DFN2_ERB_LOG_FLOOR,
        st->grid.erb_norm_alpha, DFN2_ERB_NORM_SCALE_DB,
        st->erb_norm_state,
        st->grid.spec_norm_alpha, DFN2_SPEC_NORM_EPS,
        st->spec_norm_state,
        st->scratch_power, st->scratch_erb_db, feat_erb, feat_spec);
}

void dfn2_apply_atten_lim(int n_bins,
                          const float *noisy_re, const float *noisy_im,
                          float *enh_re, float *enh_im,
                          float atten_lim_db) {
    if (n_bins <= 0 || !noisy_re || !noisy_im || !enh_re || !enh_im ||
        !isfinite(atten_lim_db) || atten_lim_db == 0.0f) return;
    df_common_atten_lim(noisy_re, noisy_im, enh_re, enh_im,
                        n_bins, atten_lim_db);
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
    const size_t row = (size_t)n_bins;
    if (st->grid.mask_only) {
        current = st->stream_frame_index;
        if (current < mask_lookahead) {
            if (heads_valid) return -1;
        } else if (!heads_valid || !erb_mask || !isfinite(atten_lim_db)) {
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

    current = st->stream_frame_index;
    if (current < mask_lookahead) {
        if (heads_valid) return -1;
    } else if (!heads_valid || !erb_mask || !coefs || !isfinite(alpha) ||
               !isfinite(atten_lim_db)) {
        return -1;
    }
    ++st->stream_frame_index;
    current_slot = (int)(current % ring);
    memcpy(st->noisy_ring_re + (size_t)current_slot * row, current_spec_re,
           row * sizeof(float));
    memcpy(st->noisy_ring_im + (size_t)current_slot * row, current_spec_im,
           row * sizeof(float));

    /* The heads of frame 0 cannot arrive before input frame mask_lookahead; a misaligned mask is
     * audible but finite, so the alignment is enforced. */
    if (current < mask_lookahead) {
        return 0;
    }

    head_frame = current - mask_lookahead;
    head_slot = (int)(head_frame % ring);
    skn_erb_expand_mask_f32(erb_mask, st->erb_inv,
                            st->erb_inv_lo, st->erb_inv_hi,
                            n_bins, st->grid.n_erb,
                            st->scratch_bin_gain);
    skn_mul_f32(st->masked_re + (size_t)head_slot * row,
                st->noisy_ring_re + (size_t)head_slot * row,
                st->scratch_bin_gain, (size_t)n_bins);
    skn_mul_f32(st->masked_im + (size_t)head_slot * row,
                st->noisy_ring_im + (size_t)head_slot * row,
                st->scratch_bin_gain, (size_t)n_bins);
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
        const float *target_re = st->masked_re + (size_t)target_slot * row;
        const float *target_im = st->masked_im + (size_t)target_slot * row;
        df_common_deep_filter(st->src_re, st->src_im, df_order,
                              st->coef_ring + (size_t)target_slot * frame_coefs,
                              alpha, target_re, target_im, out_re, out_im, df_bins);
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
