/* DeepVQE-S run-time grid: the sample rate, FFT size, delay depth and frames per call an instance runs, and the checks
 * that make them one grid; then the graph contract. */

#ifndef DEEPVQE_GRID_H
#define DEEPVQE_GRID_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* frames_per_call upper bound: the exporter's MAX_FRAMES_PER_CALL. */
#define DEEPVQE_MODEL_MAX_FRAMES_PER_CALL 64

/* Sanity bounds for the delay depth D (exporter max_delay_frames); the application supplies the exported value;
 * it sizes nothing here. */
#define DEEPVQE_GRID_MIN_D 1
#define DEEPVQE_GRID_MAX_D 256

typedef struct DeepVqeGridSpec {
    int sample_rate;
    int n_fft;
    int delay_depth;   /* D, as exported */
    int frames_per_call;   /* hops per accelerator call, [1, DEEPVQE_MODEL_MAX_FRAMES_PER_CALL] */
} DeepVqeGridSpec;

typedef struct DeepVqeGrid {
    int sample_rate;
    int n_fft;
    int hop;
    int n_bins;
    int delay_depth;
    int frames_per_call;
} DeepVqeGrid;

enum {
    DEEPVQE_GRID_OK = 0,
    DEEPVQE_GRID_ERR_NULL = -1,
    DEEPVQE_GRID_ERR_SAMPLE_RATE = -2,
    DEEPVQE_GRID_ERR_N_FFT = -3,
    DEEPVQE_GRID_ERR_DELAY_DEPTH = -4,
    DEEPVQE_GRID_ERR_INCONSISTENT = -5,
    DEEPVQE_GRID_ERR_FRAMES_PER_CALL = -6
};

/* Build the grid from a spec of the model's export values (hop = n_fft / 2, n_bins = n_fft / 2 + 1). Returns
 * DEEPVQE_GRID_OK (grid written) or the first failing check (grid untouched): sample_rate > 0; n_fft a size the framing
 * builds; delay_depth in [DEEPVQE_GRID_MIN_D, MAX_D]; frames_per_call in [1, DEEPVQE_MODEL_MAX_FRAMES_PER_CALL]. */
int deepvqe_grid_make(const DeepVqeGridSpec *spec, DeepVqeGrid *grid);

/* deepvqe_grid_make's checks plus consistent hop and n_bins. Returns DEEPVQE_GRID_OK or the failing check. */
int deepvqe_grid_validate(const DeepVqeGrid *grid);

/* Short text of a status above; never NULL. */
const char *deepvqe_grid_status_text(int status);

/* ---- DeepVQE-S graph contract: the boundary layout version, the state tensor ids in graph order, the descriptor
 * of the graph's external fields validated against a grid, and the registration of the application's recurrent
 * state. */

#define DEEPVQE_TIME_ORDER 3
#define DEEPVQE_FREQ_TAPS  3

/* Accelerator boundary version (two signal inputs, the CCM-tap head, sixteen rank-4 state tensors, each returned in
 * full); any rename, reshape, reorder or change of the tensor count bumps it. frames_per_call does not: it only
 * grows the time axis of the signal and head tensors. */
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

#endif /* DEEPVQE_GRID_H */
