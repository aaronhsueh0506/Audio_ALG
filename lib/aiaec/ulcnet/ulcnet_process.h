/* Align-ULCNet signal math on spectra: the compression exponent and signed power every compressed-domain tensor uses,
 * the feature front end of one frame and the mask back end; then the pre/post class over them. */

#ifndef ULCNET_PROCESS_H
#define ULCNET_PROCESS_H

#include <math.h>
#include <stddef.h>

#include "ulcnet_grid.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Power-law compression exponent (model.py compression_exponent). */
#define ULCNET_COMPRESSION_EXP 0.3f

static inline float ulcnet_signed_pow(float value, float exponent) {
    return copysignf(powf(fabsf(value), exponent), value);
}

/* Features of one frame of `n_bins` bins: signed-power compression of the error and far spectra, the magnitudes and the
 * compressed-domain phase direction (cos / sin of atan2; a zero vector gives cos 1, sin 0), the compressed error
 * interleaved (re, im) into error_ri. The NEON build stages the compressed far planes in far_stage (2 * n_bins floats, any
 * scratch that is not an output of this call); the scalar build ignores it. Python reference: export_onnx.stream_features. */
void ulcnet_front_end(int n_bins, const float *error_re, const float *error_im, const float *far_re,
                      const float *far_im, float *error_mag, float *far_mag, float *error_cos,
                      float *error_sin, float *error_ri, float *far_stage);

/* Back end of one frame: the compressed error (interleaved, error_ri) times the planar complex mask, then inverse
 * signed power, into enhanced_re / enhanced_im. Products stay unfused (-ffp-contract=off). Python reference:
 * export_onnx.apply_mask_ri. */
void ulcnet_back_end(int n_bins, const float *error_ri, const float *mask_re, const float *mask_im,
                     float *enhanced_re, float *enhanced_im);

/* ---- Align-ULCNet pre/post class, frequency domain only: per-frame functions between the caller's spectra and the
 * accelerator's tensors. Per run (one frame or a packet of N): pre_frame per slot, views, the NPU run, validate_run,
 * post_frame per slot (zero_state after a failed run or a non-finite frame). The call lifecycle, staging for post and
 * identity frames belong to the stream; the recurrent state belongs to the application (optionally registered).
 *
 * Framing (audiolib on the run-time UlcnetGrid; Python reference aiaec_streaming): sqrt-Hann (ac_window_build default);
 * analysis AcStft from ac_stft_config_default(&sc, grid.n_fft), spec_scale 1, center 0, one frame per push; synthesis
 * AcIstft, same config, ola AC_OLA_ACCUMULATE, ispec_scale 1, every push emits a full hop, latency grid.hop. FftHandle
 * and window table: caller-owned, shareable. */

#define ULCNET_PREPOST_ALIGNMENT 16u   /* required alignment of the pool address */
/* Bump on any change of pool size or carve order that is not already a function of the grid; the stream folds it into
 * its pool identity. */
#define ULCNET_PREPOST_CARVE_VERSION 11u

/* Element counts of the tensors of the views for `grid` (N = grid.frames_per_call, BINS = n_bins): the four feature
 * tensors hold N * BINS each, the mask `output` and the compressed error 2 * N * BINS, frame_reset N (0 at one frame:
 * no such tensor). */
static inline size_t ulcnet_prepost_spectrum_elements(const UlcnetGrid *grid) {
    return (size_t)grid->frames_per_call * (size_t)grid->n_bins;
}

static inline size_t ulcnet_prepost_spectrum_ri_elements(const UlcnetGrid *grid) {
    return 2u * (size_t)grid->frames_per_call * (size_t)grid->n_bins;
}

static inline size_t ulcnet_prepost_frame_reset_elements(const UlcnetGrid *grid) {
    return grid->frames_per_call > 1 ? (size_t)grid->frames_per_call : 0u;
}

typedef struct UlcnetPrepostConfig {
    UlcnetGrid   grid;         /* ulcnet_grid_make(); copied at init; D is a sanity bound only */
    /* Optional registration of the application's recurrent state: borrowed buffers (they must outlive the instance),
     * element counts not bytes; a float host registers all four (zeroed at init and reset, checked whole at every
     * validate_run), a board none. Every pair set or all NULL/0, else refused; not in the pool size. */
    float       *key_history;
    size_t       key_history_elements;
    float       *value_history;
    size_t       value_history_elements;
    float       *logit_history;
    size_t       logit_history_elements;
    float       *h_gru;
    size_t       h_gru_elements;
} UlcnetPrepostConfig;

typedef struct UlcnetPrepost UlcnetPrepost;

/* Flat pointers, sizes in *_elements. The state views are the registered buffers (NULL / 0 when none). The four signal
 * tensors hold N frames (spectrum_bins_elements = N * BINS each); frame_reset points at the N control values, NULL /
 * 0 at one frame. */
typedef struct UlcnetPrepostInputs {
    const float *error_mag;
    const float *far_mag;
    const float *error_cos;
    const float *error_sin;
    const float *key_history;
    const float *value_history;
    const float *logit_history;
    const float *h_gru;
    size_t spectrum_bins_elements;
    size_t key_history_elements;
    size_t value_history_elements;
    size_t logit_history_elements;
    size_t h_gru_elements;
    const float *frame_reset;
    size_t frame_reset_elements;
} UlcnetPrepostInputs;

/* `output` is planar: N * BINS real, then N * BINS imaginary. Each state *_out sits at the address of the input it
 * continues (NULL / 0 when none), fixed for the state's life; the runtime reads all state inputs before writing any
 * output. views() NaN-fills `output`, so validate_run() refuses an unwritten mask and zeroes the state. */
typedef struct UlcnetPrepostOutputs {
    float *output;
    float *key_history_out;
    float *value_history_out;
    float *logit_history_out;
    float *h_gru_out;
    size_t spectrum_ri_elements;
    size_t key_history_elements;
    size_t value_history_elements;
    size_t logit_history_elements;
    size_t h_gru_elements;
} UlcnetPrepostOutputs;

/* Return codes of the per-frame functions. */
enum {
    ULCNET_PREPOST_OK = 0,
    ULCNET_PREPOST_ERR_ARG = -1,          /* NULL, slot out of range, or an event at one frame: nothing changed */
    ULCNET_PREPOST_ERR_NONFINITE = -2     /* validate_run: the run is refused, state zeroed and the generation advanced
                                           * once; post_frame: a non-finite enhanced bin, the caller restarts once */
};

/* Fill a config for `grid` (copied): nothing registered. 0, or -1 on NULL or an invalid grid. */
int ulcnet_prepost_config_defaults(UlcnetPrepostConfig *cfg, const UlcnetGrid *grid);

/* Exact pool size (a function of n_bins and N, not of D); the pool address given to init must be aligned to
 * ULCNET_PREPOST_ALIGNMENT. 0 on NULL, an invalid grid or an inconsistent state registration. */
size_t ulcnet_prepost_get_mem_size(const UlcnetPrepostConfig *cfg);

/* Construct inside caller memory; starts reset (the registered buffers are zeroed) with generation 1. NULL on a bad
 * config or a misaligned or undersized pool; a refused call touches neither the pool nor the registered buffers. */
UlcnetPrepost *ulcnet_prepost_init(const UlcnetPrepostConfig *cfg, void *pool, size_t bytes);

/* Back to the init values: zero the registered recurrent state and the feature, error and mask planes, and advance the
 * state generation once. Every pointer, the registration, the config and the pool stay; NULL is ignored. */
void ulcnet_prepost_reset(UlcnetPrepost *p);

/* The restart verb of a run: zero the registered recurrent state only and advance the generation once. NULL is ignored. */
void ulcnet_prepost_zero_state(UlcnetPrepost *p);

/* Counter of state restarts (registered state or not): advances on reset, zero_state and a refused validate_run(); 1 after
 * init, 0 for NULL. A fixed-point accelerator reloads quantized zeros when it changes. */
unsigned int ulcnet_prepost_state_generation(const UlcnetPrepost *p);

/* The grid the instance runs (its own copy); NULL for NULL. */
const UlcnetGrid *ulcnet_prepost_grid(const UlcnetPrepost *p);

/* Features of frame `slot` (0 <= slot < N) from four n_bins spectra (unnormalised rfft of a sqrt-Hann block, read not
 * kept; error = the AEC residual's error_spec, not base_spec). Sets frame_reset[slot] = event != 0 (0 at one frame).
 * Call for every slot before views(). OK or ERR_ARG (nothing written). */
int ulcnet_prepost_pre_frame(UlcnetPrepost *p, int slot,
                             const float *error_re, const float *error_im,
                             const float *far_re, const float *far_im, int event);

/* Once per run, after the last pre_frame: NaN-fill `output` (an unwritten mask fails validate_run()) and publish the
 * tensor views; the state pointers are the registered buffers, the others point into the pool, all stable for the life
 * of the instance. Repeating it gives a clean NaN mask again. OK, or ERR_ARG on NULL. */
int ulcnet_prepost_views(UlcnetPrepost *p, UlcnetPrepostInputs *inputs, UlcnetPrepostOutputs *outputs);

/* After a successful run `output` (every frame) and every registered state buffer (whole) must be finite. OK, or
 * ERR_NONFINITE when refused: the registered state is zeroed and the generation advanced once. ERR_ARG on NULL touches
 * nothing. */
int ulcnet_prepost_validate_run(UlcnetPrepost *p);

/* Frame `slot` of the validated run: compressed error times the slot's mask, inverse signed power, into out_re / out_im
 * (n_bins floats each). OK; ERR_ARG (nothing written); ERR_NONFINITE (state and generation untouched, the caller
 * restarts once per run). */
int ulcnet_prepost_post_frame(const UlcnetPrepost *p, int slot, float *out_re, float *out_im);

#ifdef __cplusplus
}
#endif

#endif /* ULCNET_PROCESS_H */
