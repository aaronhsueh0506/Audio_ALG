/* DeepVQE-S CCM post-processing: the head's complex taps applied to a ring of the last
 * DEEPVQE_TIME_ORDER raw microphone spectra; the spectra hold n_bins values (the caller's grid); then
 * the pre/post class. */

#ifndef DEEPVQE_PROCESS_H
#define DEEPVQE_PROCESS_H

#include <stddef.h>

#include "deepvqe_grid.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Input compression exponent (model.compression_exponent); the exporter refuses others. */
#define DEEPVQE_COMPRESSION_EXP 0.3f

/* The two rings are borrowed (they must outlive the state), DEEPVQE_TIME_ORDER * n_bins floats
 * each (real, imaginary), newest spectrum first. */
typedef struct DeepVqeCcmState {
    int    n_bins;
    float *spectrum_re;
    float *spectrum_im;
} DeepVqeCcmState;

/* Bind the rings and zero them. Returns 0, or -1 on NULL or n_bins < 3. */
int deepvqe_ccm_init(DeepVqeCcmState *state, int n_bins,
                     float *spectrum_re, float *spectrum_im);

/* Zero both rings; n_bins and the pointers stay. NULL or an unbound state is ignored. */
void deepvqe_ccm_reset(DeepVqeCcmState *state);

/* Push the input spectrum into the ring and write the convolved spectrum. `taps` is
 * [bin][time_order current-to-past][freq -1,0,+1][re,im], flat; the outputs must not alias
 * the ring, the input or the taps. A NULL argument or an unbound state is ignored. */
void deepvqe_ccm_process(DeepVqeCcmState *state,
                         const float *input_re, const float *input_im,
                         const float *taps,
                         float *output_re, float *output_im);

/* x * |x|^(e-1), |x| = sqrt(re^2 + im^2 + 1e-12), for one frame of n_bins bins. out_im is scratch for |x|, then the
 * scale; the caller places each frame's destinations (planar packing: all N real planes, then all N imaginary planes).
 * Unfused products (-ffp-contract=off). Python reference: aiaec_common.compressed_ri_feature. */
void deepvqe_compress_planar(const float *re, const float *im,
                             float *out_re, float *out_im, int n_bins);

/* ---- DeepVQE-S pre/post class: per-frame functions and model state between the caller's spectra and the accelerator's
 * tensors, frequency domain only. One call carries N = grid.frames_per_call frames and one accelerator run; the caller
 * owns the order (no per-call latch; nothing here names the stream):
 *
 *     deepvqe_prepost_pre_frame(p, k, mic_re, mic_im, far_re, far_im);   // k = 0 .. N-1
 *     deepvqe_prepost_views(p, &in, &out);        // after the last pre_frame: NaN-filled head, tensor views
 *     my_npu_run(&in, &out);                      // fills `out` (N taps)
 *     deepvqe_prepost_validate_run(p);            // after a run with status OK; ERR_NONFINITE: state restarted
 *     deepvqe_prepost_post_frame(p, k, mic_re, mic_im, out_re, out_im);  // k = 0 .. N-1, in order
 *
 * post_frame applies frame k's taps to the CCM ring of the last TIME_ORDER raw mic spectra, which the caller keeps from
 * pre_frame to post_frame (the ring advances once per post_frame). A run that did not succeed is closed with
 * deepvqe_prepost_zero_state() (nothing if the device state was untouched). Framing: AcStft per stream and one AcIstft,
 * from ac_stft_config_default(&sc, n_fft) (sqrt-Hann, center 0, hop n_fft / 2, spec_scale = ispec_scale = 1;
 * the AcIstft with sc.ola = AC_OLA_ACCUMULATE): one frame per hop from the first hop, no latency beyond it. */

#define DEEPVQE_PREPOST_ALIGNMENT 16u   /* required alignment of the pool address */
/* Bump on any change of pool size or carve order that is not already a function of the grid; the stream folds it into
 * its pool identity. */
#define DEEPVQE_PREPOST_CARVE_VERSION 10u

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
    /* Recurrent state by DeepVqeStateId, borrowed (must outlive the instance), element counts only. A float host
     * registers all sixteen (zeroed at init and reset, finite-checked whole at every validate_run); a board whose
     * accelerator owns the state registers none. All or none, else refused. Not in the pool size. */
    float *state[DEEPVQE_STATE_COUNT];
    size_t state_elements[DEEPVQE_STATE_COUNT];
} DeepVqePrepostConfig;

typedef struct DeepVqePrepost DeepVqePrepost;

/* Read-only accelerator views: `mic`/`far` are the compressed planar spectra, N frames as a real plane then an
 * imaginary plane (each N*BINS, oldest frame first); `state[]` the registered buffers by DeepVqeStateId (NULL / 0 when
 * none). The pointers are constant for the instance's life. */
typedef struct DeepVqePrepostInputs {
    const float *mic;                            /* [1,2,N,BINS] */
    const float *far;                            /* [1,2,N,BINS] */
    size_t       spectrum_ri_elements;           /* 2 * N * BINS, each of mic and far */
    const float *state[DEEPVQE_STATE_COUNT];
    size_t       state_elements[DEEPVQE_STATE_COUNT];
} DeepVqePrepostInputs;

/* Accelerator-writable outputs; the graph returns the full next value of every state tensor. `state_out[id]` has the
 * address of `inputs.state[id]` (both NULL when none is registered; a board binds each pair to one accelerator buffer):
 * read every state input before writing any state output. views() NaN-fills only `taps`. */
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

/* Exact pool size (a function of n_bins and N, not of D); the pool address given to init must be aligned to
 * DEEPVQE_PREPOST_ALIGNMENT. 0 on NULL, an invalid grid or an inconsistent state registration. */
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

#endif /* DEEPVQE_PROCESS_H */
