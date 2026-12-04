#include "ulcnet_model_io.h"

#include "utility/mem_align.h"

#include <string.h>

uint32_t ulcnet_model_io_layout_version(const UlcnetGrid *g) {
    return g->frames_per_call > 1 ? ULCNET_MODEL_IO_PACKET_LAYOUT_VERSION : ULCNET_MODEL_IO_LAYOUT_VERSION;
}

/* One list of (field, contract value) drives both the default and the validator, so they cannot diverge. `g` is the
 * grid. delay_depth is not in it: the default copies it, the validator range-checks it. */
#define ULCNET_MODEL_IO_DESCRIPTOR_EXTERNAL_FIELDS(X) \
    X(layout_version, ulcnet_model_io_layout_version(g)) \
    X(sample_rate, g->sample_rate)                       \
    X(fft_size, g->n_fft)                                \
    X(hop_size, g->hop)                                  \
    X(spectrum_bins, g->n_bins)                          \
    X(frames_per_call, g->frames_per_call)

int ulcnet_model_io_descriptor_default(const UlcnetGrid *g, UlcnetModelIoDescriptor *descriptor) {
    if (!descriptor || ulcnet_grid_validate(g) != ULCNET_GRID_OK) return -1;
    memset(descriptor, 0, sizeof(*descriptor));
    descriptor->delay_depth = g->delay_depth;
#define ULCNET_SET_FIELD(field, value) descriptor->field = (value);
    ULCNET_MODEL_IO_DESCRIPTOR_EXTERNAL_FIELDS(ULCNET_SET_FIELD)
#undef ULCNET_SET_FIELD
    return 0;
}

int ulcnet_model_io_descriptor_validate(const UlcnetGrid *g, const UlcnetModelIoDescriptor *descriptor) {
    if (!descriptor || ulcnet_grid_validate(g) != ULCNET_GRID_OK) return -1;
    if (descriptor->delay_depth < ULCNET_GRID_MIN_D || descriptor->delay_depth > ULCNET_GRID_MAX_D) return -1;
#define ULCNET_CHECK_FIELD(field, value) \
    if (descriptor->field != (value)) return -1;
    ULCNET_MODEL_IO_DESCRIPTOR_EXTERNAL_FIELDS(ULCNET_CHECK_FIELD)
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
