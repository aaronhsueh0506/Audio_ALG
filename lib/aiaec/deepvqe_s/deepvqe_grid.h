/* DeepVQE-S run-time grid: the sample rate, FFT size, delay depth and frames per call an instance runs, and the checks
 * that make them one grid. */

#ifndef DEEPVQE_GRID_H
#define DEEPVQE_GRID_H

#ifdef __cplusplus
extern "C" {
#endif

/* Sanity bounds for the delay depth D (exporter max_delay_frames). D has no default: the
 * application supplies the value its model is exported with; it sizes nothing here. */
#define DEEPVQE_GRID_MIN_D  1
#define DEEPVQE_GRID_MAX_D  256

/* frames_per_call upper bound, same as the exporter's (AIAEC/_streaming_export.py
 * MAX_FRAMES_PER_CALL) and DFN2's DFN2_MODEL_MAX_FRAMES_PER_CALL. */
#define DEEPVQE_MODEL_MAX_FRAMES_PER_CALL 64

typedef struct DeepVqeGridSpec {
    int sample_rate;
    int n_fft;
    int delay_depth;   /* D, as exported */
    int frames_per_call;   /* heads per accelerator call, [1, DEEPVQE_MODEL_MAX_FRAMES_PER_CALL] */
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

/* Build the run-time grid from a spec filled with what the model is exported for (hop = n_fft / 2,
 * n_bins = n_fft / 2 + 1). Returns DEEPVQE_GRID_OK (grid written), or the first failing check
 * (grid untouched): sample_rate > 0; n_fft a size audiolib's framing builds (ac_stft_get_mem_size()
 * of the default config is not 0); delay_depth within [DEEPVQE_GRID_MIN_D, MAX_D];
 * frames_per_call within [1, DEEPVQE_MODEL_MAX_FRAMES_PER_CALL]. */
int deepvqe_grid_make(const DeepVqeGridSpec *spec, DeepVqeGrid *grid);

/* _make's checks plus consistent hop and n_bins. Returns DEEPVQE_GRID_OK or the failing check. */
int deepvqe_grid_validate(const DeepVqeGrid *grid);

/* Short text of a status above; never NULL. */
const char *deepvqe_grid_status_text(int status);

#ifdef __cplusplus
}
#endif

#endif /* DEEPVQE_GRID_H */
