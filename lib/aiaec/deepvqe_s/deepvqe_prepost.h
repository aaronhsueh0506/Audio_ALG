/* DeepVQE-S pre/post class: per-frame functions and the model state between the caller's spectra and
 * the accelerator's tensors, frequency domain only. One call carries N = grid.frames_per_call frames
 * and one accelerator run; the caller sequences it:
 *
 *     deepvqe_prepost_pre_frame(p, k, mic_re, mic_im, far_re, far_im);   // k = 0 .. N-1
 *     deepvqe_prepost_views(p, &in, &out);        // after the last pre_frame: NaN-filled head, tensor views
 *     my_npu_run(&in, &out);                      // fills `out` (N taps)
 *     deepvqe_prepost_validate_run(p);            // after a run with status OK; ERR_NONFINITE: state restarted
 *     deepvqe_prepost_post_frame(p, k, mic_re, mic_im, out_re, out_im);  // k = 0 .. N-1, in order
 *
 * pre_frame writes frame k into the compressed model windows. post_frame applies the taps of frame k
 * to the CCM ring of the last TIME_ORDER raw microphone spectra, which the caller keeps from
 * pre_frame until post_frame (the ring advances once per post_frame). A run that did not succeed
 * is closed with deepvqe_prepost_zero_state() (or nothing when the device state was not touched).
 * The class holds no per-call latch: the caller owns the order. Nothing in it names the stream.
 *
 * Framing: one AcStft per stream and one AcIstft for the output, all from
 * ac_stft_config_default(&sc, n_fft) (sqrt-Hann, center 0, hop n_fft / 2, spec_scale =
 * ispec_scale = 1) with sc.ola = AC_OLA_ACCUMULATE (analysis ignores ola); one frame per hop from
 * the first hop, no latency beyond it. The class holds no window and no FFT handle. */

#ifndef DEEPVQE_PREPOST_H
#define DEEPVQE_PREPOST_H

#include <stddef.h>

#include "deepvqe_grid.h"
#include "deepvqe_model_io.h"   /* DeepVqeStateId */
#include "deepvqe_process.h"    /* DeepVqeCcmState, DEEPVQE_TIME_ORDER, DEEPVQE_FREQ_TAPS */

#ifdef __cplusplus
extern "C" {
#endif

#define DEEPVQE_PREPOST_ALIGNMENT      16u
/* Bumped on any change of pool size or carve order that isn't already a function of the grid; the stream folds it into
 * its pool identity. */
#define DEEPVQE_PREPOST_CARVE_VERSION  10u

/* Element counts of the planar signal tensors and the head for `grid` (N = grid.frames_per_call):
 * mic and far [1,2,N,BINS]; CCM taps [1,N,BINS,TIME_ORDER*FREQ_TAPS*2] (oldest frame first, last axis
 * [time][frequency][RI]). */
static inline size_t deepvqe_prepost_mic_elements(const DeepVqeGrid *grid) {
    return 2u * (size_t)grid->frames_per_call * (size_t)grid->n_bins;
}

static inline size_t deepvqe_prepost_far_elements(const DeepVqeGrid *grid) {
    return 2u * (size_t)grid->frames_per_call * (size_t)grid->n_bins;
}

static inline size_t deepvqe_prepost_taps_elements(const DeepVqeGrid *grid) {
    return (size_t)grid->frames_per_call * (size_t)grid->n_bins *
           DEEPVQE_TIME_ORDER * DEEPVQE_FREQ_TAPS * 2u;
}

typedef struct DeepVqePrepostConfig {
    DeepVqeGrid grid;    /* deepvqe_grid_make(); copied at init */
    /* The application's recurrent state by DeepVqeStateId: borrowed, must outlive the instance;
     * shapes are the application's, only element counts are given. A float host registers its
     * sixteen buffers (zeroed at init and reset, finite-checked whole at every validate_run); a
     * board whose accelerator owns the state registers nothing and binds each state input and
     * its `_out` to one accelerator buffer. All or none: every pointer non-NULL with a nonzero
     * count, or all NULL/0, else refused. Not in the pool size. */
    float *state[DEEPVQE_STATE_COUNT];
    size_t state_elements[DEEPVQE_STATE_COUNT];
} DeepVqePrepostConfig;

typedef struct DeepVqePrepost DeepVqePrepost;

/* Read-only accelerator views: `mic`/`far` are the compressed planar spectra, N = grid.frames_per_call
 * frames packed real-plane-then-imaginary (BINS = grid.n_bins, each plane N*BINS, oldest frame
 * first within a plane); `state[]` is the registered buffers by DeepVqeStateId, NULL with 0
 * elements when none. The pointers are constant for the instance's life. */
typedef struct DeepVqePrepostInputs {
    const float *mic;                            /* [1,2,N,BINS] */
    const float *far;                            /* [1,2,N,BINS] */
    size_t       spectrum_ri_elements;           /* 2 * N * BINS, each of mic and far */
    const float *state[DEEPVQE_STATE_COUNT];
    size_t       state_elements[DEEPVQE_STATE_COUNT];
} DeepVqePrepostInputs;

/* Accelerator-writable outputs; the graph returns the full next value of every state tensor.
 * `state_out[id]` has the address of `inputs.state[id]` (both NULL when nothing is registered;
 * a board binds each pair to one accelerator buffer): read every state input before writing any
 * state output. Only `taps` is NaN-prefilled, by views(). */
typedef struct DeepVqePrepostOutputs {
    float *taps;   /* [1,N,BINS,TIME_ORDER*FREQ_TAPS*2], packed CCM taps, oldest frame first */
    size_t taps_elements;
    float *state_out[DEEPVQE_STATE_COUNT];
    size_t state_elements[DEEPVQE_STATE_COUNT];
} DeepVqePrepostOutputs;

/* Return codes of the per-frame functions. */
enum {
    DEEPVQE_PREPOST_OK = 0,
    DEEPVQE_PREPOST_ERR_ARG = -1,         /* NULL or a slot outside [0, N); nothing changed */
    DEEPVQE_PREPOST_ERR_NONFINITE = -2    /* validate_run: the run is refused, state zeroed and the generation advanced
                                           * once; post_frame: a non-finite enhanced bin, the ring advanced */
};

/* Fill a config for `grid` (copied), nothing registered. Returns 0, or -1 on NULL/invalid grid. */
int deepvqe_prepost_config_defaults(DeepVqePrepostConfig *cfg, const DeepVqeGrid *grid);

/* Exact pool size: a function of n_bins and N, not of D; the pool address given to init must be aligned to
 * DEEPVQE_PREPOST_ALIGNMENT. 0 on NULL, an invalid grid, or an inconsistent state registration. */
size_t deepvqe_prepost_get_mem_size(const DeepVqePrepostConfig *cfg);

/* Construct inside caller memory; starts reset (the registered state, if any, is zeroed) with generation 1.
 * NULL on a bad config, a misaligned or undersized pool. */
DeepVqePrepost *deepvqe_prepost_init(const DeepVqePrepostConfig *cfg, void *pool, size_t bytes);

/* Back to the init values: zero the registered state and the CCM ring, clear the model windows; config, every pointer
 * and the pool stay. Advances the state generation once. NULL is ignored. */
void deepvqe_prepost_reset(DeepVqePrepost *p);

/* A state restart: zero the registered state, empty the CCM ring, advance the generation once; the
 * windows stay. NULL is ignored. */
void deepvqe_prepost_zero_state(DeepVqePrepost *p);

/* Counter of state restarts (reset, zero_state, a refusing validate_run), kept whether or not a state is registered;
 * 1 after init, 0 for NULL. Every advance also empties the CCM ring (the next frame is a cold start); a fixed-point
 * accelerator loads quantized zeros into its own state copy at start and on every change. */
unsigned int deepvqe_prepost_state_generation(const DeepVqePrepost *p);

/* The grid the instance runs (its own copy); NULL for NULL. */
const DeepVqeGrid *deepvqe_prepost_grid(const DeepVqePrepost *p);

/* Frame `slot` of the call: compress the n_bins-bin mic and far spectra into the planar [1,2,N,BINS]
 * windows. Moves no model state. Returns OK or ERR_ARG. */
int deepvqe_prepost_pre_frame(DeepVqePrepost *p, int slot,
                              const float *mic_re, const float *mic_im,
                              const float *far_re, const float *far_im);

/* NaN-fill the head (`taps`; the state buffers are the accelerator's input too and stay) and fill the
 * accelerator boundary; once per run, after the last pre_frame. Idempotent. Returns OK, or ERR_ARG on NULL. */
int deepvqe_prepost_views(DeepVqePrepost *p, DeepVqePrepostInputs *inputs,
                          DeepVqePrepostOutputs *outputs);

/* After a run with status OK: every tap and every element of every registered buffer (whole) must be
 * finite. Returns OK, or ERR_NONFINITE: the registered buffers are zeroed, the CCM ring emptied and the generation
 * advanced once. ERR_ARG on NULL touches nothing. */
int deepvqe_prepost_validate_run(DeepVqePrepost *p);

/* Frame `slot`, slots 0 .. N-1 in order: push the raw mic spectrum the caller kept since pre_frame into
 * the CCM ring, convolve the frame's taps over (t, t-1, t-2), write n_bins bins to out_re / out_im
 * (not aliasing the inputs). ERR_ARG: nothing advanced. ERR_NONFINITE: the ring advanced; call zero_state. */
int deepvqe_prepost_post_frame(DeepVqePrepost *p, int slot,
                               const float *mic_re, const float *mic_im,
                               float *out_re, float *out_im);

#ifdef __cplusplus
}
#endif

#endif /* DEEPVQE_PREPOST_H */
