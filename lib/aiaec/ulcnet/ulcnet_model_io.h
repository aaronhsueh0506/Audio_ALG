/* Align-ULCNet graph contract: the boundary layout versions, the descriptor of a graph's external fields validated
 * against a grid, and the registration of the application's recurrent state. */

#ifndef ULCNET_MODEL_IO_H
#define ULCNET_MODEL_IO_H

#include <stddef.h>
#include <stdint.h>

#include "ulcnet_grid.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Deployed boundary version; equals LAYOUT_VERSION in export_onnx.py and is the only guard against binding a
 * different boundary with identical tensor names and counts; never reused. Row-major ONNX order, shapes without
 * batch/time, BINS the grid's n_bins; runtimes bind by name, so renaming a tensor is a contract change.
 *   inputs   error_mag, far_mag, error_cos, error_sin [1,1,BINS]; then, in this order and under these names, the
 *            state tensors key_history, value_history [1,C,D,K] (newest frame first), logit_history [1,C,W,D] (oldest
 *            first), h_gru [1,L,1,H] (subband-0 layers, then subband-1); D the delay depth, C K W L H the model's
 *   outputs  `output`, the complex mask planar [1,2,1,BINS] (real, then imaginary), and each state tensor's full next
 *            value as *_out; post_frame() applies the mask */
#define ULCNET_MODEL_IO_LAYOUT_VERSION 18u

/* The packet boundary (frames_per_call N in [2, ULCNET_MODEL_MAX_FRAMES_PER_CALL]); equals PACKET_LAYOUT_VERSION in
 * export_onnx.py and is a different number from the one-frame boundary, never interchangeable with it:
 *   inputs   error_mag, far_mag, error_cos, error_sin [1,N,BINS] (frame-major, oldest first), frame_reset [1,N]
 *            (0.0 or 1.0 per frame), then the same four state tensors as layout 18
 *   outputs  `output` [1,2,N,BINS]: the real plane of all N frames, then the imaginary plane; then the *_out states
 * A frame_reset frame resets the model state to zero BEFORE that frame and bypasses it inside the graph (identity mask,
 * model not stepped, state stays zero); the frames after it continue from the reset state. The host therefore never
 * restarts the state for such a frame (no generation change) and fills the frame itself with the error spectrum. */
#define ULCNET_MODEL_IO_PACKET_LAYOUT_VERSION 19u

/* The checkpoint's linear_aec.version (metadata linear_aec_contract_version): the front end the weights are trained
 * against, error input the AEC analysis seam (metadata error_input_seam = analysis_formed); the layout version does
 * not carry it. The integrator MAY compare it; C never reads it or refuses a graph by front end (Python enforces). */
#define ULCNET_MODEL_IO_FRONTEND_CONTRACT "aiaec-linear-error-v4"

/* The layout version of the boundary `grid` runs: ULCNET_MODEL_IO_LAYOUT_VERSION at one frame per call,
 * ULCNET_MODEL_IO_PACKET_LAYOUT_VERSION at two or more. */
static inline uint32_t ulcnet_model_io_layout_version(const UlcnetGrid *grid) {
    return grid->frames_per_call > 1 ? ULCNET_MODEL_IO_PACKET_LAYOUT_VERSION : ULCNET_MODEL_IO_LAYOUT_VERSION;
}

/* The external contract of a graph. The five model-interior fields (ta_channels .. gru_hidden) are the model's: every
 * descriptor the library builds has them 0, and it never reads, validates or sizes from them. Check a graph's descriptor
 * with descriptor_validate(), never with memcmp(). */
typedef struct UlcnetModelIoDescriptor {
    uint32_t layout_version;
    int delay_depth;
    int sample_rate;
    int fft_size;
    int hop_size;
    int spectrum_bins;
    int ta_channels;          /* model interior, never read here */
    int ta_bins;              /* model interior, never read here */
    int score_window_frames;  /* model interior, never read here */
    int gru_layers;           /* model interior, never read here */
    int gru_hidden;           /* model interior, never read here */
    int frames_per_call;      /* grid.frames_per_call */
} UlcnetModelIoDescriptor;

/* Fill the external fields for `grid` (interior fields 0). 0, or -1 on NULL or an invalid grid. */
int ulcnet_model_io_descriptor_default(const UlcnetGrid *grid, UlcnetModelIoDescriptor *descriptor);

/* Validate a descriptor against `grid`: layout version, sample_rate, fft_size, hop_size, spectrum_bins and
 * frames_per_call equal to the grid's, delay_depth within the exporter's bounds (not compared with grid->delay_depth:
 * the export depth is the application's); interior fields not read. 0 if valid, -1 otherwise. */
int ulcnet_model_io_descriptor_validate(const UlcnetGrid *grid, const UlcnetModelIoDescriptor *descriptor);

/* The application's recurrent state, borrowed float buffers with element counts, not bytes: every pair set with a
 * nonzero count whose byte size fits a size_t, or all four NULL / 0 (nothing registered). Returns 0 if so, -1 otherwise. */
int ulcnet_registration_check(const float *key_history, size_t key_history_elements, const float *value_history,
                              size_t value_history_elements, const float *logit_history,
                              size_t logit_history_elements, const float *h_gru, size_t h_gru_elements);

#ifdef __cplusplus
}
#endif

#endif /* ULCNET_MODEL_IO_H */
