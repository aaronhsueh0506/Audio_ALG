#include "dfn2_model_io.h"

#include "utility/mem_align.h"
#include "utility/simd_kernel_nn.h"

#include <string.h>

#define CARVE(field, count, type)                                                       \
    do {                                                                                \
        void *ptr = NULL;                                                               \
        if ((count) != 0u && ck_carve(base, &cursor, (count), sizeof(type), &ptr) != 0) \
            return -1;                                                                  \
        if (state) state->field = (type *)ptr;                                          \
    } while (0)

/* The block's one walk, shared by dfn2_model_io_mem_size() (base==NULL) and
 * dfn2_model_io_init(). */
static int io_layout(DFN2ModelIoState *state, unsigned char *base, const DFN2Grid *g,
                     size_t *total) {
    size_t cursor = 0;
    CARVE(erb, (size_t)g->input_frames * (size_t)g->n_erb, float);
    CARVE(spec, (size_t)2 * (size_t)g->input_frames * (size_t)g->df_bins, float);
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

/* Zero the registered arrays (none: no-op). */
static void io_zero_registered(DFN2ModelIoState *state) {
    if (state->h_gru)
        memset(state->h_gru, 0, state->h_gru_elements * sizeof(float));
    if (state->df_convp_history)
        memset(state->df_convp_history, 0,
               state->df_convp_history_elements * sizeof(float));
}

int dfn2_model_io_init(DFN2ModelIoState *state, void *block, size_t bytes,
                       const DFN2Grid *grid, float *h_gru,
                       size_t h_gru_elements, float *df_convp_history,
                       size_t df_convp_history_elements) {
    size_t need;
    size_t total = 0;
    if (state == NULL) return -1;
    memset(state, 0, sizeof(*state));
    need = dfn2_model_io_mem_size(grid);
    if (need == 0 || block == NULL || bytes < need || !MEM_IS_ALIGNED16(block)) return -1;
    if (dfn2_registration_check(grid->mask_only, h_gru, h_gru_elements, df_convp_history,
                                df_convp_history_elements) != 0)
        return -1;
    memset(block, 0, need);
    if (io_layout(state, (unsigned char *)block, grid, &total) != 0 || total != need) {
        memset(state, 0, sizeof(*state));
        return -1;
    }
    state->block = block;
    state->block_bytes = need;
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
    if (state == NULL || state->n_erb == 0) return 0u;
    if (state->frames_per_call > 1) return (unsigned int)state->frames_per_call;
    return (unsigned int)state->mask_lookahead + 1u;
}

/* One list of (field, contract value) drives both the default and the validator,
 * so they cannot diverge. `g` is the grid. */
#define DFN2_MODEL_IO_DESCRIPTOR_FIELDS(X)                            \
    X(layout_version, dfn2_model_io_layout_version(g))                \
    X(sample_rate, g->sample_rate)                                    \
    X(fft_size, g->n_fft)                                             \
    X(hop_size, g->hop)                                               \
    X(spectrum_bins, g->n_bins)                                       \
    X(erb_bands, g->n_erb)                                            \
    X(df_bins, g->df_bins)                                            \
    X(df_order, g->df_order)                                          \
    X(mask_lookahead, g->mask_lookahead)                              \
    X(df_lookahead, g->df_lookahead)                                  \
    X(input_frames, g->input_frames)                                  \
    X(state_tensor_count, g->mask_only ? 1 : 2)

int dfn2_model_io_descriptor_default(const DFN2Grid *g,
                                     DFN2ModelIoDescriptor *descriptor) {
    if (descriptor == NULL) return -1;
    memset(descriptor, 0, sizeof(*descriptor));
    if (dfn2_grid_validate(g) != DFN2_GRID_OK) return -1;
#define DFN2_SET_FIELD(field, value) descriptor->field = (value);
    DFN2_MODEL_IO_DESCRIPTOR_FIELDS(DFN2_SET_FIELD)
#undef DFN2_SET_FIELD
    return 0;
}

int dfn2_model_io_descriptor_validate(const DFN2Grid *g,
                                      const DFN2ModelIoDescriptor *descriptor) {
    if (descriptor == NULL || dfn2_grid_validate(g) != DFN2_GRID_OK) return -1;
#define DFN2_CHECK_FIELD(field, value) \
    if (descriptor->field != (value)) return -1;
    DFN2_MODEL_IO_DESCRIPTOR_FIELDS(DFN2_CHECK_FIELD)
#undef DFN2_CHECK_FIELD
    return 0;
}

/* Slide a feature window by one frame, the newest in the last slot. `window` is [window_frames][n_erb] or
 * [2][window_frames][df_bins] (frame[2][df_bins]); window_frames is the grid's input_frames. */
static void io_push_erb(float *window, const float *frame, int n_erb, int window_frames) {
    if (window == NULL || frame == NULL || n_erb <= 0 || window_frames <= 0) return;
    memmove(window, window + n_erb,
            (size_t)(window_frames - 1) * (size_t)n_erb * sizeof(float));
    memcpy(window + (size_t)(window_frames - 1) * (size_t)n_erb, frame,
           (size_t)n_erb * sizeof(float));
}

static void io_push_spec(float *window, const float *frame, int df_bins, int window_frames) {
    if (window == NULL || frame == NULL || df_bins <= 0 || window_frames <= 0) return;
    for (int channel = 0; channel < 2; ++channel) {
        float *plane = window + (size_t)channel * (size_t)window_frames *
                                    (size_t)df_bins;
        memmove(plane, plane + df_bins,
                (size_t)(window_frames - 1) * (size_t)df_bins * sizeof(float));
        memcpy(plane + (size_t)(window_frames - 1) * (size_t)df_bins,
               frame + (size_t)channel * df_bins,
               (size_t)df_bins * sizeof(float));
    }
}

int dfn2_model_io_push_features(DFN2ModelIoState *state, const float *erb,
                                const float *spec) {
    const unsigned int ready = dfn2_model_io_ready_frames(state);
    if (state == NULL || erb == NULL || spec == NULL || ready == 0u) return -1;
    io_push_erb(state->erb, erb, state->n_erb, state->input_frames);
    io_push_spec(state->spec, spec, state->df_bins, state->input_frames);
    /* The count runs to ready_frames() and, after each complete call, steps back by N,
     * so it stays at L + 1 .. L + N (N == 1) or 1 .. N (N > 1) once the first call is ready. */
    if (state->feature_frames_seen == ready)
        state->feature_frames_seen -= (unsigned int)state->frames_per_call;
    if (state->feature_frames_seen < ready)
        ++state->feature_frames_seen;
    return state->feature_frames_seen == ready ? 1 : 0;
}

int dfn2_model_io_validate_state(const DFN2ModelIoState *state) {
    if (state == NULL) return -1;
    if (state->h_gru == NULL) return 0;   /* nothing registered: nothing to scan */
    return skn_all_finite_f32(state->h_gru, state->h_gru_elements) &&
           (state->df_convp_history == NULL ||
            skn_all_finite_f32(state->df_convp_history, state->df_convp_history_elements))
               ? 0 : -1;
}

void dfn2_model_io_reset(DFN2ModelIoState *state) {
    if (state == NULL) return;
    if (state->block) memset(state->block, 0, state->block_bytes);
    io_zero_registered(state);
    state->feature_frames_seen = 0u;
    ++state->state_generation;
}

void dfn2_model_io_zero_recurrent(DFN2ModelIoState *state) {
    if (state == NULL) return;
    io_zero_registered(state);
    ++state->state_generation;
}

unsigned int dfn2_model_io_state_generation(const DFN2ModelIoState *state) {
    return state == NULL ? 0u : state->state_generation;
}
