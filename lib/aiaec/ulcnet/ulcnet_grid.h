/* Align-ULCNet run-time grid: the sample rate, FFT size, delay depth and frames per call an instance runs, and the
 * checks that make them one grid. */

#ifndef ULCNET_GRID_H
#define ULCNET_GRID_H

#ifdef __cplusplus
extern "C" {
#endif

/* frames_per_call upper bound, the exporter's MAX_PACKET_FRAMES. */
#define ULCNET_MODEL_MAX_FRAMES_PER_CALL 64

/* Delay-depth bounds of the exporter, a sanity check only: D sizes nothing here. */
#define ULCNET_GRID_MIN_D  2
#define ULCNET_GRID_MAX_D  64

/* The grid, delay depth and frames per call an instance runs, a run-time value: fill a UlcnetGridSpec with the model's
 * export grid and build the UlcnetGrid with ulcnet_grid_make(): hop = n_fft / 2, n_bins = n_fft / 2 + 1 (audiolib's
 * rule). */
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

/* Derive a grid from the spec: ULCNET_GRID_OK (grid written), or the first failing check (grid untouched):
 * sample_rate > 0; n_fft a size audiolib's framing builds (ac_stft_get_mem_size() of the default configuration is
 * not 0); delay_depth within [ULCNET_GRID_MIN_D, ULCNET_GRID_MAX_D]; frames_per_call within
 * [1, ULCNET_MODEL_MAX_FRAMES_PER_CALL]. */
int ulcnet_grid_make(const UlcnetGridSpec *spec, UlcnetGrid *grid);

/* ULCNET_GRID_OK or the failing check: those of ulcnet_grid_make(), plus hop and n_bins equal to what it derives. */
int ulcnet_grid_validate(const UlcnetGrid *grid);

/* Short text of a status above; never NULL. */
const char *ulcnet_grid_status_text(int status);

#ifdef __cplusplus
}
#endif

#endif /* ULCNET_GRID_H */
