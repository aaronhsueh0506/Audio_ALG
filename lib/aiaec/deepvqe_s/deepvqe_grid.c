#include "deepvqe_grid.h"

#include "audio_stft.h"            /* ac_stft_get_mem_size(): the n_fft rule is audiolib's */
#include "utility/mem_align.h"

#include <string.h>

int deepvqe_grid_make(const DeepVqeGridSpec *spec, DeepVqeGrid *grid) {
    AcStftConfig framing;
    if (!grid || !spec) return DEEPVQE_GRID_ERR_NULL;
    if (spec->sample_rate <= 0) return DEEPVQE_GRID_ERR_SAMPLE_RATE;
    ac_stft_config_default(&framing, spec->n_fft);
    if (ac_stft_get_mem_size(&framing) == 0u) return DEEPVQE_GRID_ERR_N_FFT;
    if (spec->delay_depth < DEEPVQE_GRID_MIN_D || spec->delay_depth > DEEPVQE_GRID_MAX_D)
        return DEEPVQE_GRID_ERR_DELAY_DEPTH;
    if (spec->frames_per_call < 1 || spec->frames_per_call > DEEPVQE_MODEL_MAX_FRAMES_PER_CALL)
        return DEEPVQE_GRID_ERR_FRAMES_PER_CALL;
    grid->sample_rate = spec->sample_rate;
    grid->n_fft = spec->n_fft;
    grid->hop = spec->n_fft / 2;
    grid->n_bins = spec->n_fft / 2 + 1;
    grid->delay_depth = spec->delay_depth;
    grid->frames_per_call = spec->frames_per_call;
    return DEEPVQE_GRID_OK;
}

int deepvqe_grid_validate(const DeepVqeGrid *grid) {
    DeepVqeGridSpec spec;
    DeepVqeGrid want;
    int status;
    if (!grid) return DEEPVQE_GRID_ERR_NULL;
    spec.sample_rate = grid->sample_rate;
    spec.n_fft = grid->n_fft;
    spec.delay_depth = grid->delay_depth;
    spec.frames_per_call = grid->frames_per_call;
    status = deepvqe_grid_make(&spec, &want);
    if (status != DEEPVQE_GRID_OK) return status;
    return (grid->hop == want.hop && grid->n_bins == want.n_bins)
               ? DEEPVQE_GRID_OK : DEEPVQE_GRID_ERR_INCONSISTENT;
}

const char *deepvqe_grid_status_text(int status) {
    switch (status) {
    case DEEPVQE_GRID_OK:                  return "ok";
    case DEEPVQE_GRID_ERR_NULL:            return "null pointer";
    case DEEPVQE_GRID_ERR_SAMPLE_RATE:     return "sample rate must be positive";
    case DEEPVQE_GRID_ERR_N_FFT:           return "n_fft is not a size the audiolib framing builds";
    case DEEPVQE_GRID_ERR_DELAY_DEPTH:     return "delay_depth must be in [1, 256]";
    case DEEPVQE_GRID_ERR_INCONSISTENT:    return "derived grid fields do not match the given ones";
    case DEEPVQE_GRID_ERR_FRAMES_PER_CALL: return "frames_per_call must be in [1, 64]";
    default:                               return "unknown status";
    }
}

/* One list of (field, contract value) drives both the default and the validator, so they cannot diverge. `g` is the
 * grid. delay_depth is not in it: the default copies it, the validator range-checks it. */
#define DEEPVQE_MODEL_IO_DESCRIPTOR_FIELDS(X)          \
    X(layout_version, DEEPVQE_MODEL_IO_LAYOUT_VERSION) \
    X(sample_rate, g->sample_rate)                     \
    X(fft_size, g->n_fft)                              \
    X(hop_size, g->hop)                                \
    X(spectrum_bins, g->n_bins)                        \
    X(time_order, DEEPVQE_TIME_ORDER)                  \
    X(freq_taps, DEEPVQE_FREQ_TAPS)                    \
    X(state_tensor_count, DEEPVQE_STATE_COUNT)

int deepvqe_model_io_descriptor_default(const DeepVqeGrid *g, DeepVqeModelIoDescriptor *descriptor) {
    if (!descriptor) return -1;
    memset(descriptor, 0, sizeof(*descriptor));
    if (deepvqe_grid_validate(g) != DEEPVQE_GRID_OK) return -1;
    descriptor->delay_depth = g->delay_depth;
#define DEEPVQE_SET_FIELD(field, value) descriptor->field = (value);
    DEEPVQE_MODEL_IO_DESCRIPTOR_FIELDS(DEEPVQE_SET_FIELD)
#undef DEEPVQE_SET_FIELD
    return 0;
}

int deepvqe_model_io_descriptor_validate(const DeepVqeGrid *g, const DeepVqeModelIoDescriptor *descriptor) {
    if (!descriptor || deepvqe_grid_validate(g) != DEEPVQE_GRID_OK) return -1;
    if (descriptor->delay_depth < DEEPVQE_GRID_MIN_D || descriptor->delay_depth > DEEPVQE_GRID_MAX_D) return -1;
#define DEEPVQE_CHECK_FIELD(field, value) \
    if (descriptor->field != (value)) return -1;
    DEEPVQE_MODEL_IO_DESCRIPTOR_FIELDS(DEEPVQE_CHECK_FIELD)
#undef DEEPVQE_CHECK_FIELD
    return 0;
}

int deepvqe_registration_check(float *const state[DEEPVQE_STATE_COUNT],
                               const size_t state_elements[DEEPVQE_STATE_COUNT]) {
    int registered = 0;
    int id;
    for (id = 0; id < DEEPVQE_STATE_COUNT; ++id) {
        const int has_pointer = state[id] != NULL;
        const int has_count = state_elements[id] != 0u;
        if (has_pointer != has_count) return -1;
        if (MEM_SIZE_INVALID(ck_mul_size(state_elements[id], sizeof(float)))) return -1;
        registered += has_pointer;
    }
    return registered == 0 || registered == DEEPVQE_STATE_COUNT ? 0 : -1;
}
