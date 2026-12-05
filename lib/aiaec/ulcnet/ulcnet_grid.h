/* Align-ULCNet run-time grid: the sample rate, FFT size, delay depth and frames per call an instance runs, and the
 * checks that make them one grid; then the graph contract. */

#ifndef ULCNET_GRID_H
#define ULCNET_GRID_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* frames_per_call upper bound: the exporter's MAX_PACKET_FRAMES. */
#define ULCNET_MODEL_MAX_FRAMES_PER_CALL 64

/* Sanity bounds for the delay depth D (the exporter's); D sizes nothing here. */
#define ULCNET_GRID_MIN_D 2
#define ULCNET_GRID_MAX_D 64

typedef struct UlcnetGridSpec {
    int sample_rate;
    int n_fft;
    int delay_depth;       /* D, as exported */
    int frames_per_call;   /* hops per accelerator call, [1, ULCNET_MODEL_MAX_FRAMES_PER_CALL] */
} UlcnetGridSpec;

typedef struct UlcnetGrid {
    int sample_rate;
    int n_fft;
    int hop;
    int n_bins;
    int delay_depth;
    int frames_per_call;
} UlcnetGrid;

enum {
    ULCNET_GRID_OK = 0,
    ULCNET_GRID_ERR_NULL = -1,
    ULCNET_GRID_ERR_SAMPLE_RATE = -2,
    ULCNET_GRID_ERR_N_FFT = -3,
    ULCNET_GRID_ERR_DELAY_DEPTH = -4,
    ULCNET_GRID_ERR_INCONSISTENT = -5,
    ULCNET_GRID_ERR_FRAMES_PER_CALL = -6
};

/* Build the grid from a spec of the model's export values (hop = n_fft / 2, n_bins = n_fft / 2 + 1). Returns
 * ULCNET_GRID_OK (grid written) or the first failing check (grid untouched): sample_rate > 0; n_fft a size the framing
 * builds; delay_depth in [ULCNET_GRID_MIN_D, MAX_D]; frames_per_call in [1, ULCNET_MODEL_MAX_FRAMES_PER_CALL]. */
int ulcnet_grid_make(const UlcnetGridSpec *spec, UlcnetGrid *grid);

/* ulcnet_grid_make's checks plus consistent hop and n_bins. Returns ULCNET_GRID_OK or the failing check. */
int ulcnet_grid_validate(const UlcnetGrid *grid);

/* Short text of a status above; never NULL. */
const char *ulcnet_grid_status_text(int status);

/* ---- Align-ULCNet graph contract: the boundary layout versions, the descriptor of a graph's external fields validated
 * against a grid, and the registration of the application's recurrent state. */

/* Boundary version of the one-frame graph; equals LAYOUT_VERSION in export_onnx.py, the only guard against binding a
 * different boundary with identical tensor names and counts; never reused. Row-major ONNX order, shapes without
 * batch/time, BINS the grid's n_bins; runtimes bind by name, so renaming a tensor is a contract change.
 *   inputs   error_mag, far_mag, error_cos, error_sin [1,1,BINS]; then, in this order and under these names, the
 *            state tensors key_history, value_history [1,C,D,K] (newest frame first), logit_history [1,C,W,D] (oldest
 *            first), h_gru [1,L,1,H] (subband-0 layers, then subband-1); D the delay depth, C K W L H the model's
 *   outputs  `output`, the complex mask planar [1,2,1,BINS] (real, then imaginary), and each state tensor's full next
 *            value as *_out; post_frame() applies the mask */
#define ULCNET_MODEL_IO_LAYOUT_VERSION 18u

/* Packet boundary (frames_per_call N in [2, ULCNET_MODEL_MAX_FRAMES_PER_CALL]); equals PACKET_LAYOUT_VERSION in
 * export_onnx.py, never interchangeable with the one-frame version:
 *   inputs   error_mag, far_mag, error_cos, error_sin [1,N,BINS] (frame-major, oldest first), frame_reset [1,N]
 *            (0.0 or 1.0 per frame), then the four state tensors of ULCNET_MODEL_IO_LAYOUT_VERSION
 *   outputs  `output` [1,2,N,BINS]: the real plane of all N frames, then the imaginary plane; then the *_out states
 * A frame_reset frame zeroes the model state BEFORE that frame and bypasses it inside the graph (identity mask, model
 * not stepped, state stays zero); later frames continue from the zeroed state. The host never restarts the state for
 * such a frame (no generation change) and fills it with the error spectrum. */
#define ULCNET_MODEL_IO_PACKET_LAYOUT_VERSION 19u

/* The checkpoint's linear_aec.version (metadata linear_aec_contract_version): the front end the weights are trained
 * against, error input the AEC analysis seam (metadata error_input_seam = analysis_formed). The layout version does not
 * carry it; C never reads it or refuses a graph by front end (Python enforces); an integrator MAY compare it. */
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
    int ta_channels;
    int ta_bins;
    int score_window_frames;
    int gru_layers;
    int gru_hidden;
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

#endif /* ULCNET_GRID_H */
