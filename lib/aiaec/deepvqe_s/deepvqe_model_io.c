#include "deepvqe_model_io.h"

#include "deepvqe_process.h"   /* DEEPVQE_TIME_ORDER, DEEPVQE_FREQ_TAPS */
#include "utility/mem_align.h"

#include <string.h>

/* One list of (field, contract value) drives both the default and the validator, so they cannot diverge. `g` is the
 * grid. delay_depth is not in it: the default copies it, the validator range-checks it. */
#define DEEPVQE_MODEL_IO_DESCRIPTOR_EXTERNAL_FIELDS(X) \
    X(layout_version, DEEPVQE_MODEL_IO_LAYOUT_VERSION) \
    X(sample_rate, g->sample_rate)                     \
    X(fft_size, g->n_fft)                              \
    X(hop_size, g->hop)                                \
    X(spectrum_bins, g->n_bins)                        \
    X(time_order, DEEPVQE_TIME_ORDER)                  \
    X(freq_taps, DEEPVQE_FREQ_TAPS)                    \
    X(state_tensor_count, DEEPVQE_STATE_COUNT)

int deepvqe_model_io_descriptor_default(const DeepVqeGrid *g, DeepVqeModelIoDescriptor *descriptor) {
    if (!descriptor || deepvqe_grid_validate(g) != DEEPVQE_GRID_OK) return -1;
    memset(descriptor, 0, sizeof(*descriptor));
    descriptor->delay_depth = g->delay_depth;
#define DEEPVQE_SET_FIELD(field, value) descriptor->field = (value);
    DEEPVQE_MODEL_IO_DESCRIPTOR_EXTERNAL_FIELDS(DEEPVQE_SET_FIELD)
#undef DEEPVQE_SET_FIELD
    return 0;
}

int deepvqe_model_io_descriptor_validate(const DeepVqeGrid *g, const DeepVqeModelIoDescriptor *descriptor) {
    if (!descriptor || deepvqe_grid_validate(g) != DEEPVQE_GRID_OK) return -1;
    if (descriptor->delay_depth < DEEPVQE_GRID_MIN_D || descriptor->delay_depth > DEEPVQE_GRID_MAX_D) return -1;
#define DEEPVQE_CHECK_FIELD(field, value) \
    if (descriptor->field != (value)) return -1;
    DEEPVQE_MODEL_IO_DESCRIPTOR_EXTERNAL_FIELDS(DEEPVQE_CHECK_FIELD)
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
