/* DeepFilterNet2 grid (contract: dfn2_grid.h): the spec to grid derivation, its validation and the status texts, and
 * the graph contract: descriptor and state registration. */

#include "dfn2_grid.h"

#include "audio_stft.h"            /* ac_stft_get_mem_size(): the n_fft rule is audiolib's */
#include "utility/mem_align.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

/* Python's round(x, digits) for 0 < x < 1: the decimal nearest the exact binary value of x, a tie
 * to the even last digit, returned as the nearest double. The sign of x * scale - (t + 1/2) comes
 * from fma(), which rounds once (x * scale alone is already rounded). */
static double gr_round_decimals(double x, int digits) {
    double scale = 1.0;
    double t;
    double diff;
    for (int i = 0; i < digits; ++i) scale *= 10.0;   /* exact up to 1e22 */
    t = floor(x * scale);
    if (fma(x, scale, -t) < 0.0) t -= 1.0;
    else if (fma(x, scale, -(t + 1.0)) >= 0.0) t += 1.0;
    diff = fma(x, scale, -(t + 0.5));
    if (diff > 0.0 || (diff == 0.0 && fmod(t, 2.0) != 0.0)) t += 1.0;
    return t / scale;
}

float dfn2_norm_alpha(int sample_rate, int hop, float tau_sec) {
    /* train.py make_norm_alpha; the loop is bounded at 17 digits. */
    double exact;
    double alpha = 1.0;
    if (sample_rate <= 0 || hop <= 0 || !(tau_sec > 0.0f)) return 0.0f;
    exact = exp(-((double)hop / (double)sample_rate) / (double)tau_sec);
    for (int digits = 3; alpha >= 1.0 && digits <= 17; ++digits)
        alpha = gr_round_decimals(exact, digits);
    return (float)alpha;
}

/* An EMA coefficient of 0 or 1 is a tau (or a rate) the filter cannot run. */
static int gr_norm_alpha_ok(float alpha) {
    return alpha > 0.0f && alpha < 1.0f;
}

int dfn2_grid_make(const DFN2GridSpec *spec, DFN2Grid *grid) {
    DFN2Grid g;
    AcStftConfig framing;
    int n_bins;
    int noisy_ring;
    int df_order;
    if (!grid || !spec) return DFN2_GRID_ERR_NULL;
    if (spec->sample_rate <= 0) return DFN2_GRID_ERR_SAMPLE_RATE;
    /* a size the framing cannot build has no memory size; the state's ERB spans are 16-bit */
    ac_stft_config_default(&framing, spec->n_fft);
    if (ac_stft_get_mem_size(&framing) == 0u) return DFN2_GRID_ERR_N_FFT;
    n_bins = spec->n_fft / 2 + 1;
    if (n_bins > UINT16_MAX) return DFN2_GRID_ERR_N_FFT;
    if (spec->n_erb <= 0 || spec->n_erb % 4 != 0 ||
        spec->n_erb > n_bins / 2)   /* 2 * n_erb <= n_bins */
        return DFN2_GRID_ERR_N_ERB;
    if (spec->mask_only != 0 && spec->mask_only != 1) return DFN2_GRID_ERR_MASK_ONLY;
    if (spec->mask_only) {
        if (spec->df_bins < 2 || spec->df_bins > n_bins) return DFN2_GRID_ERR_DF_BINS;
        if (spec->df_order < 0 || spec->df_order > DFN2_GRID_DF_ORDER_MAX)
            return DFN2_GRID_ERR_DF_ORDER;
        df_order = 0;   /* no deep filter to size */
    } else {
        if (spec->df_bins < 2 || spec->df_bins >= n_bins) return DFN2_GRID_ERR_DF_BINS;
        if (spec->df_order < 1 || spec->df_order > DFN2_GRID_DF_ORDER_MAX)
            return DFN2_GRID_ERR_DF_ORDER;
        df_order = spec->df_order;
    }
    if (spec->mask_lookahead < 0 || spec->mask_lookahead > DFN2_GRID_MASK_LOOKAHEAD_MAX)
        return DFN2_GRID_ERR_MASK_LOOKAHEAD;
    if (spec->mask_only) {
        if (spec->df_lookahead != 0) return DFN2_GRID_ERR_DF_LOOKAHEAD;
    } else if (spec->df_lookahead < 0 || spec->df_lookahead > df_order - 1) {
        return DFN2_GRID_ERR_DF_LOOKAHEAD;
    }
    if (spec->frames_per_call < 1 ||
        spec->frames_per_call > DFN2_MODEL_MAX_FRAMES_PER_CALL)
        return DFN2_GRID_ERR_FRAMES_PER_CALL;

    memset(&g, 0, sizeof(g));
    g.sample_rate = spec->sample_rate;
    g.n_fft = spec->n_fft;
    g.hop = spec->n_fft / 2;
    g.n_bins = n_bins;
    g.n_erb = spec->n_erb;
    g.df_bins = spec->df_bins;
    g.df_order = df_order;
    g.mask_lookahead = spec->mask_lookahead;
    g.df_lookahead = spec->df_lookahead;
    g.frames_per_call = spec->frames_per_call;
    g.input_frames = DFN2_MODEL_INPUT_FRAMES - 1 + spec->frames_per_call;
    g.mask_only = spec->mask_only;
    noisy_ring = spec->mask_lookahead + spec->df_lookahead + 1;
    if (spec->mask_only) {
        g.df_history = 0;
        g.ring = noisy_ring;   /* only the noisy ring is kept */
    } else {
        g.df_history = df_order - spec->df_lookahead - 1;
        g.ring = df_order > noisy_ring ? df_order : noisy_ring;
    }

    /* The taus are fixed (dfn2_grid.h): only the sample rate and hop can push an alpha to 0 or 1. */
    g.erb_norm_alpha = dfn2_norm_alpha(spec->sample_rate, g.hop, DFN2_ERB_NORM_TAU_SEC);
    if (!gr_norm_alpha_ok(g.erb_norm_alpha)) return DFN2_GRID_ERR_NORM_ALPHA;
    g.spec_norm_alpha = dfn2_norm_alpha(spec->sample_rate, g.hop, DFN2_SPEC_NORM_TAU_SEC);
    if (!gr_norm_alpha_ok(g.spec_norm_alpha)) return DFN2_GRID_ERR_NORM_ALPHA;

    *grid = g;
    return DFN2_GRID_OK;
}

int dfn2_grid_validate(const DFN2Grid *grid) {
    DFN2GridSpec spec;
    DFN2Grid want;
    int status;
    if (!grid) return DFN2_GRID_ERR_NULL;
    spec.sample_rate = grid->sample_rate;
    spec.n_fft = grid->n_fft;
    spec.n_erb = grid->n_erb;
    spec.df_bins = grid->df_bins;
    spec.df_order = grid->df_order;
    spec.mask_lookahead = grid->mask_lookahead;
    spec.df_lookahead = grid->df_lookahead;
    spec.frames_per_call = grid->frames_per_call;
    spec.mask_only = grid->mask_only;
    status = dfn2_grid_make(&spec, &want);
    if (status != DFN2_GRID_OK) return status;
    if (grid->hop != want.hop || grid->n_bins != want.n_bins ||
        grid->df_order != want.df_order ||
        grid->df_history != want.df_history || grid->ring != want.ring ||
        grid->input_frames != want.input_frames ||
        grid->erb_norm_alpha != want.erb_norm_alpha ||
        grid->spec_norm_alpha != want.spec_norm_alpha)
        return DFN2_GRID_ERR_INCONSISTENT;
    return DFN2_GRID_OK;
}

const char *dfn2_grid_status_text(int status) {
    switch (status) {
    case DFN2_GRID_OK:                  return "ok";
    case DFN2_GRID_ERR_NULL:            return "null pointer";
    case DFN2_GRID_ERR_SAMPLE_RATE:     return "sample rate must be positive";
    case DFN2_GRID_ERR_N_FFT:           return "n_fft is not a size the audiolib framing builds (or has too many bins for the 16-bit ERB spans)";
    case DFN2_GRID_ERR_N_ERB:           return "n_erb must be a positive multiple of 4 with at least two bins per band";
    case DFN2_GRID_ERR_DF_BINS:         return "df_bins must be in [2, n_fft/2 + 1) (up to n_fft/2 + 1 when mask-only)";
    case DFN2_GRID_ERR_DF_ORDER:        return "df_order must be in [1, 16] (any value in [0, 16] when mask-only)";
    case DFN2_GRID_ERR_MASK_LOOKAHEAD:  return "mask_lookahead must be in [0, 2]";
    case DFN2_GRID_ERR_DF_LOOKAHEAD:    return "df_lookahead must be in [0, df_order - 1] (0 when mask-only)";
    case DFN2_GRID_ERR_FRAMES_PER_CALL: return "frames_per_call must be in [1, 64]";
    case DFN2_GRID_ERR_NORM_ALPHA:       return "a normaliser's fixed-tau ema alpha is not strictly in (0, 1) at this sample rate";
    case DFN2_GRID_ERR_MASK_ONLY:       return "mask_only must be 0 or 1";
    case DFN2_GRID_ERR_INCONSISTENT:    return "derived grid fields do not match the given ones";
    default:                            return "unknown status";
    }
}

int dfn2_registration_check(int mask_only, const float *h_gru, size_t h_gru_elements,
                            const float *df_convp_history, size_t df_convp_history_elements) {
    const int gru_set = h_gru != NULL || h_gru_elements != 0u;
    const int gru_ok = h_gru != NULL && h_gru_elements != 0u;
    const int convp_set = df_convp_history != NULL || df_convp_history_elements != 0u;
    const int convp_ok = df_convp_history != NULL && df_convp_history_elements != 0u;
    if (MEM_SIZE_INVALID(ck_mul_size(h_gru_elements, sizeof(float))) ||
        MEM_SIZE_INVALID(ck_mul_size(df_convp_history_elements, sizeof(float))))
        return -1;
    if (mask_only) return !convp_set && (!gru_set || gru_ok) ? 0 : -1;
    return (!gru_set && !convp_set) || (gru_ok && convp_ok) ? 0 : -1;
}

/* One list of (field, contract value) drives both the default and the validator,
 * so they cannot diverge. `g` is the grid. */
#define DFN2_MODEL_IO_DESCRIPTOR_FIELDS(X)             \
    X(layout_version, dfn2_model_io_layout_version(g)) \
    X(sample_rate, g->sample_rate)                     \
    X(fft_size, g->n_fft)                              \
    X(hop_size, g->hop)                                \
    X(spectrum_bins, g->n_bins)                        \
    X(erb_bands, g->n_erb)                             \
    X(df_bins, g->df_bins)                             \
    X(df_order, g->df_order)                           \
    X(mask_lookahead, g->mask_lookahead)               \
    X(df_lookahead, g->df_lookahead)                   \
    X(input_frames, g->input_frames)                   \
    X(state_tensor_count, g->mask_only ? 1 : 2)

int dfn2_model_io_descriptor_default(const DFN2Grid *g, DFN2ModelIoDescriptor *descriptor) {
    if (!descriptor) return -1;
    memset(descriptor, 0, sizeof(*descriptor));
    if (dfn2_grid_validate(g) != DFN2_GRID_OK) return -1;
#define DFN2_SET_FIELD(field, value) descriptor->field = (value);
    DFN2_MODEL_IO_DESCRIPTOR_FIELDS(DFN2_SET_FIELD)
#undef DFN2_SET_FIELD
    return 0;
}

int dfn2_model_io_descriptor_validate(const DFN2Grid *g, const DFN2ModelIoDescriptor *descriptor) {
    if (!descriptor || dfn2_grid_validate(g) != DFN2_GRID_OK) return -1;
#define DFN2_CHECK_FIELD(field, value) \
    if (descriptor->field != (value)) return -1;
    DFN2_MODEL_IO_DESCRIPTOR_FIELDS(DFN2_CHECK_FIELD)
#undef DFN2_CHECK_FIELD
    return 0;
}
