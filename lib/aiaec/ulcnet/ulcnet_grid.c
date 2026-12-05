#include "ulcnet_grid.h"

#include "audio_stft.h"            /* ac_stft_get_mem_size(): the n_fft rule is audiolib's */
#include "utility/mem_align.h"

#include <string.h>

int ulcnet_grid_make(const UlcnetGridSpec *spec, UlcnetGrid *grid) {
    AcStftConfig framing;
    if (!grid || !spec) return ULCNET_GRID_ERR_NULL;
    if (spec->sample_rate <= 0) return ULCNET_GRID_ERR_SAMPLE_RATE;
    ac_stft_config_default(&framing, spec->n_fft);
    if (ac_stft_get_mem_size(&framing) == 0u) return ULCNET_GRID_ERR_N_FFT;
    if (spec->delay_depth < ULCNET_GRID_MIN_D || spec->delay_depth > ULCNET_GRID_MAX_D)
        return ULCNET_GRID_ERR_DELAY_DEPTH;
    if (spec->frames_per_call < 1 || spec->frames_per_call > ULCNET_MODEL_MAX_FRAMES_PER_CALL)
        return ULCNET_GRID_ERR_FRAMES_PER_CALL;
    grid->sample_rate = spec->sample_rate;
    grid->n_fft = spec->n_fft;
    grid->hop = spec->n_fft / 2;
    grid->n_bins = spec->n_fft / 2 + 1;
    grid->delay_depth = spec->delay_depth;
    grid->frames_per_call = spec->frames_per_call;
    return ULCNET_GRID_OK;
}

int ulcnet_grid_validate(const UlcnetGrid *grid) {
    UlcnetGridSpec spec;
    UlcnetGrid want;
    int status;
    if (!grid) return ULCNET_GRID_ERR_NULL;
    spec.sample_rate = grid->sample_rate;
    spec.n_fft = grid->n_fft;
    spec.delay_depth = grid->delay_depth;
    spec.frames_per_call = grid->frames_per_call;
    status = ulcnet_grid_make(&spec, &want);
    if (status != ULCNET_GRID_OK) return status;
    return (grid->hop == want.hop && grid->n_bins == want.n_bins)
               ? ULCNET_GRID_OK : ULCNET_GRID_ERR_INCONSISTENT;
}

const char *ulcnet_grid_status_text(int status) {
    switch (status) {
    case ULCNET_GRID_OK:                  return "ok";
    case ULCNET_GRID_ERR_NULL:            return "null pointer";
    case ULCNET_GRID_ERR_SAMPLE_RATE:     return "sample rate must be positive";
    case ULCNET_GRID_ERR_N_FFT:           return "n_fft is not a size the audiolib framing builds";
    case ULCNET_GRID_ERR_DELAY_DEPTH:     return "delay_depth must be in [2, 64]";
    case ULCNET_GRID_ERR_INCONSISTENT:    return "derived grid fields do not match the given ones";
    case ULCNET_GRID_ERR_FRAMES_PER_CALL: return "frames_per_call must be in [1, 64]";
    default:                              return "unknown status";
    }
}

/* One list of (field, contract value) drives both the default and the validator, so they cannot diverge. `g` is the
 * grid. delay_depth is not in it: the default copies it, the validator range-checks it. */
#define ULCNET_MODEL_IO_DESCRIPTOR_FIELDS(X)             \
    X(layout_version, ulcnet_model_io_layout_version(g)) \
    X(sample_rate, g->sample_rate)                       \
    X(fft_size, g->n_fft)                                \
    X(hop_size, g->hop)                                  \
    X(spectrum_bins, g->n_bins)                          \
    X(frames_per_call, g->frames_per_call)

int ulcnet_model_io_descriptor_default(const UlcnetGrid *g, UlcnetModelIoDescriptor *descriptor) {
    if (!descriptor) return -1;
    memset(descriptor, 0, sizeof(*descriptor));
    if (ulcnet_grid_validate(g) != ULCNET_GRID_OK) return -1;
    descriptor->delay_depth = g->delay_depth;
#define ULCNET_SET_FIELD(field, value) descriptor->field = (value);
    ULCNET_MODEL_IO_DESCRIPTOR_FIELDS(ULCNET_SET_FIELD)
#undef ULCNET_SET_FIELD
    return 0;
}

int ulcnet_model_io_descriptor_validate(const UlcnetGrid *g, const UlcnetModelIoDescriptor *descriptor) {
    if (!descriptor || ulcnet_grid_validate(g) != ULCNET_GRID_OK) return -1;
    if (descriptor->delay_depth < ULCNET_GRID_MIN_D || descriptor->delay_depth > ULCNET_GRID_MAX_D) return -1;
#define ULCNET_CHECK_FIELD(field, value) \
    if (descriptor->field != (value)) return -1;
    ULCNET_MODEL_IO_DESCRIPTOR_FIELDS(ULCNET_CHECK_FIELD)
#undef ULCNET_CHECK_FIELD
    return 0;
}

int ulcnet_registration_check(const float *key_history, size_t key_history_elements, const float *value_history,
                              size_t value_history_elements, const float *logit_history,
                              size_t logit_history_elements, const float *h_gru, size_t h_gru_elements) {
    const float *const pointers[] = { key_history, value_history, logit_history, h_gru };
    const size_t counts[] = { key_history_elements, value_history_elements, logit_history_elements, h_gru_elements };
    int set = 0;
    size_t i;
    for (i = 0; i < 4u; ++i) {
        if ((pointers[i] != NULL) != (counts[i] != 0u)) return -1;
        if (MEM_SIZE_INVALID(ck_mul_size(counts[i], sizeof(float)))) return -1;
        set += pointers[i] != NULL;
    }
    return set == 0 || set == 4 ? 0 : -1;
}
