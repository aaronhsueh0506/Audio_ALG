/* DeepVQE-S graph contract: the boundary layout version, the state tensor ids in graph order, the descriptor of the
 * graph's external fields validated against a grid, and the registration of the application's recurrent state. */

#ifndef DEEPVQE_MODEL_IO_H
#define DEEPVQE_MODEL_IO_H

#include <stddef.h>
#include <stdint.h>

#include "deepvqe_grid.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Accelerator boundary version (two signal inputs, the CCM-tap head, sixteen rank-4 state tensors,
 * each returned in full); any rename, reshape, reorder or change of the tensor count bumps it.
 * frames_per_call does not: the signal/head tensors' time axis grows with it without changing
 * their names, count, or the (unaffected) state tensors; the grid refuses a mismatched N. */
#define DEEPVQE_MODEL_IO_LAYOUT_VERSION 4u

/* Graph input order after the two signal inputs (outputs: after the head). */
typedef enum DeepVqeStateId {
    DEEPVQE_STATE_ALIGN_KEY_RING = 0,
    DEEPVQE_STATE_ALIGN_VALUE_RING,
    DEEPVQE_STATE_ALIGN_SCORE_HISTORY,
    DEEPVQE_STATE_CCM_UP_HISTORY,
    DEEPVQE_STATE_FAR1_HISTORY,
    DEEPVQE_STATE_FAR2_HISTORY,
    DEEPVQE_STATE_H_GRU,
    DEEPVQE_STATE_MIC1_HISTORY,
    DEEPVQE_STATE_MIC2_HISTORY,
    DEEPVQE_STATE_MIC3_HISTORY,
    DEEPVQE_STATE_MIC4_HISTORY,
    DEEPVQE_STATE_RES2_HISTORY,
    DEEPVQE_STATE_RES3_HISTORY,
    DEEPVQE_STATE_UP1_HISTORY,
    DEEPVQE_STATE_UP2_HISTORY,
    DEEPVQE_STATE_UP3_HISTORY,
    DEEPVQE_STATE_COUNT
} DeepVqeStateId;

/* The model ABI for validating a graph's ONNX/JSON metadata. The library owns layout_version,
 * delay_depth (range-checked only), the grid, time_order, freq_taps and state_tensor_count; the
 * conv/score window and GRU fields are the model's: zero from _descriptor_default(), never used. */
typedef struct DeepVqeModelIoDescriptor {
    uint32_t layout_version;
    int delay_depth;
    int sample_rate;
    int fft_size;
    int hop_size;
    int spectrum_bins;
    int time_order;
    int freq_taps;
    int conv_window_frames;
    int score_window_frames;
    int gru_layers;
    int gru_hidden;
    int state_tensor_count;
} DeepVqeModelIoDescriptor;

/* Fill the external fields of the model ABI for `grid`; the interior ones are 0. Returns 0, or
 * -1 on NULL or an invalid grid. */
int deepvqe_model_io_descriptor_default(const DeepVqeGrid *grid, DeepVqeModelIoDescriptor *descriptor);

/* Every external field except delay_depth (range-checked only) must equal the contract for `grid`.
 * Returns 0 on match, -1 otherwise (NULL and an invalid grid included). */
int deepvqe_model_io_descriptor_validate(const DeepVqeGrid *grid, const DeepVqeModelIoDescriptor *descriptor);

/* The application's recurrent state by DeepVqeStateId: all sixteen pointers non-NULL with a nonzero count whose byte
 * size fits a size_t, or all NULL / 0. Returns 0 if so, -1 otherwise. */
int deepvqe_registration_check(float *const state[DEEPVQE_STATE_COUNT],
                               const size_t state_elements[DEEPVQE_STATE_COUNT]);

#ifdef __cplusplus
}
#endif

#endif /* DEEPVQE_MODEL_IO_H */
