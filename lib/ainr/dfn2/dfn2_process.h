/* DeepFilterNet2 run time on spectra: the signal path outside the network (C twin of model.py), then the model I/O
 * windows and the per-frame functions.
 * Framing contract: the library holds no window, FFT or STFT object; the application frames with audiolib
 * (AcStft / AcIstft) as trained: sqrt-Hann (audiolib's default window), center 0, hop = n_fft / 2, plain
 * overlap-add (AC_OLA_ACCUMULATE), spec_scale = dfn2_stft_scale(n_fft) (1/sqrt(n_fft)), ispec_scale =
 * dfn2_stft_unscale(n_fft) (sqrt(n_fft)). A wrong window or scale is not detectable here. Against the training
 * graph's center=True padding only the first frame of a clip differs. */

#ifndef DFN2_PROCESS_H
#define DFN2_PROCESS_H

#include <stddef.h>
#include <stdint.h>

/* A DFN2Grid (dfn2_grid_make()) goes to every object; grid.mask_only selects the mask-only model
 * (stage 1 alone, no deep filter) at run time. */
#include "dfn2_grid.h"

/* The deep filter reads frames [t-(df_order-df_lookahead-1) .. t+df_lookahead]; DFN2Grid.ring is
 * the larger of the noisy history, mask + df_lookahead + 1 frames, and the df_order masked taps. */

#ifdef __cplusplus
extern "C" {
#endif

#define DFN2_FEATURE_VERSION  "dfn2_libdf_wnorm_upstream_init_no_eps_v5"   /* = train.py's */

#define DFN2_ERB_LOG_FLOOR          1e-10f   /* = libDF lib.rs literal */
#define DFN2_SPEC_NORM_EPS          1e-12f   /* guards x/sqrt(0) where denormals flush */

/* A header over arrays dfn2_state_init() carves out of a caller block, which must stay alive and unchanged
 * while used. Rings are flat: slot s at s * n_bins (coef_ring: s * df_bins * df_order * 2; alpha_ring: s). */
typedef struct DFN2State {
    DFN2Grid grid;
    const float *erb_fwd;     /* borrowed raw float32, bin-major [n_bins][n_erb] */
    const float *erb_inv;     /* borrowed raw float32, band-major [n_erb][n_bins] */

    float *erb_norm_state;    /* [n_erb] causal log-ERB mean EMA */
    float *spec_norm_state;   /* [df_bins] per-bin complex-magnitude EMA */

    /* The deep filter's rings, NULL for the mask-only model. Full-band masked spectra [ring][n_bins]; never push
     * the unmasked spectrum here (cascade). */
    float *masked_re;
    float *masked_im;
    float *coef_ring;      /* [ring][df_bins][df_order][2] */
    float *alpha_ring;     /* [ring] */
    float *df_zero_row;    /* [df_bins] zeros: the taps before the stream start read it */
    const float **src_re;  /* [df_order] source-row pointers of one filtered frame */
    const float **src_im;
    float *noisy_ring_re;  /* [ring][n_bins] */
    float *noisy_ring_im;

    float *scratch_power;     /* [n_bins] scratch, not state: overwritten before each use */
    float *scratch_erb_db;    /* [n_erb] scratch */
    float *scratch_bin_gain;  /* [n_bins] scratch */

    /* Half-open nonzero spans of the ERB matrices; the sums visit only them (skipped terms are
     * finite * +-0, so results are unchanged; a non-finite power or gain takes its whole row). */
    uint16_t *erb_fwd_lo;  /* [n_bins] bands of bin k's forward row */
    uint16_t *erb_fwd_hi;
    uint16_t *erb_fwd_k0;  /* [n_erb] bins feeding band b */
    uint16_t *erb_fwd_k1;
    uint16_t *erb_inv_lo;  /* [n_erb] bins of band b's inverse row */
    uint16_t *erb_inv_hi;

    void   *block;         /* the carved block, kept for dfn2_state_reset() */
    size_t  block_bytes;

    long long stream_frame_index;   /* frames enhanced since init or dfn2_state_reset() */
} DFN2State;

/* Bytes dfn2_state_init() carves for `grid`, a multiple of 16; 0 on NULL or an invalid grid. */
size_t dfn2_state_mem_size(const DFN2Grid *grid);

/* Carve the arrays from `block` (16-byte aligned, `bytes` >= dfn2_state_mem_size(grid)), zero them
 * and set the normaliser starts. Returns 0, or -1 on NULL, an invalid grid or a short or misaligned
 * block (the header is then zeroed with no grid: any other call on it is a no-op or an error). */
int dfn2_state_init(DFN2State *st, void *block, size_t bytes, const DFN2Grid *grid);

void dfn2_state_reset(DFN2State *st);   /* init values; grid, pointers and borrowed matrices stay */

/* Borrow the caller-loaded ERB matrices (alive while used; the inverse a partition of unity) and
 * record their nonzero spans. Call before features or mask expansion, and after changing one. */
void dfn2_set_erb_matrices(DFN2State *st, const float *erb_fwd,
                             const float *erb_inv);

/* 1 when erb_fwd holds finite values >= 0 and erb_inv finite values in [0, 1] that sum to exactly 1.0f in every bin
 * (band ascending, the expansion's order, so a unit band mask expands to exactly 1.0f), else 0 (NULL included). */
int dfn2_erb_tables_valid(const DFN2Grid *grid, const float *erb_fwd, const float *erb_inv);

/* Spectrum -> the network's inputs feat_erb [n_erb] and feat_spec [2*df_bins] as [re..., im...].
 * Takes a normalized=True spectrum; train.py's analysis_scale is applied here. */
void dfn2_compute_features(DFN2State *st,
                           const float *spec_re, const float *spec_im,
                           float *feat_erb, float *feat_spec);

/* Mix noisy into enh by a |atten_lim_db| dB limit (sign ignored; 0 or non-finite: no-op), on the final complex spectrum. */
void dfn2_apply_atten_lim(int n_bins,
                          const float *noisy_re, const float *noisy_im,
                          float *enh_re, float *enh_im,
                          float atten_lim_db);

/* Network outputs -> enhanced spectrum, model.py compose() (mask-only: noisy * mask; `coefs` and `alpha` ignored), one
 * CURRENT spectrum per call. heads_valid 1: the heads of frame current - mask_lookahead (0 only for the first
 * mask_lookahead frames, head pointers may then be NULL); a valid out is frame current - mask_lookahead - df_lookahead
 * (output_frame_index may be NULL). alpha is clamped to [0, 1]. Returns 1 valid out, 0 warm-up, -1 pointer, timing or
 * non-finite alpha / atten_lim_db. */
int dfn2_enhance_spectrum_stream(DFN2State *st,
                        const float *current_spec_re,
                        const float *current_spec_im,
                        int heads_valid,
                        const float *erb_mask,
                        const float *coefs,
                        float alpha,
                        float atten_lim_db,
                        float *out_re,
                        float *out_im,
                        long long *output_frame_index);

/* ---- Model I/O: the graph's feature windows and the registered recurrent state. */

/* CPU-owned feature windows (read-only to the accelerator) plus the optional recurrent state the
 * application registers: borrowed, never allocated here; each *_out output aliases its input (read all
 * state inputs before writing any state output). state_generation advances on every zeroing, registered
 * or not; a fixed-point runtime copy reloads quantized zeros on each change. */
typedef struct DFN2ModelIoState {
    float *erb;            /* [input_frames][n_erb] */
    float *spec;           /* [2][input_frames][df_bins] */
    float *h_gru;          /* registered recurrent state: NULL and 0 when nothing is registered */
    size_t h_gru_elements;
    float *df_convp_history;   /* NULL and 0 for the mask-only model */
    size_t df_convp_history_elements;
    void  *block;          /* the carved block, kept for dfn2_model_io_reset() */
    size_t block_bytes;
    unsigned long long feature_frames_seen;
    unsigned int state_generation;
    int n_erb;             /* n_erb .. input_frames: the grid's values; 0 before init */
    int df_bins;
    int mask_lookahead;
    int frames_per_call;
    int input_frames;
} DFN2ModelIoState;

size_t dfn2_model_io_mem_size(const DFN2Grid *grid);   /* init's block bytes, a multiple of 16; 0 if invalid */

/* Carve the windows from `block` (16-byte aligned, `bytes` >= dfn2_model_io_mem_size(grid)), zero them
 * and register the recurrent state as dfn2_registration_check() allows; the registered buffers are
 * zeroed. Returns 0, or -1 on NULL, an invalid grid or registration, or a short or misaligned block
 * (header zeroed, no grid; block and buffers untouched). */
int dfn2_model_io_init(DFN2ModelIoState *state, void *block, size_t bytes,
                       const DFN2Grid *grid, float *h_gru,
                       size_t h_gru_elements, float *df_convp_history,
                       size_t df_convp_history_elements);

/* Feature frames the first call needs: mask_lookahead + 1 for N == 1, frames_per_call for N > 1; 0 for NULL or no grid. */
unsigned int dfn2_model_io_ready_frames(const DFN2ModelIoState *state);

/* Push feature frame f: erb[n_erb], spec[2][df_bins] (re, then im). N = frames_per_call, L = mask_lookahead.
 * Returns 1 when heads[f-L-N+1 .. f-L] are complete (after ready_frames() pushes, then every N), 0
 * otherwise, -1 on NULL or no grid. Frames before the stream start read as zero. Head i of a call is
 * computed from the three input frames starting at slot i of the newest N+2 frames. */
int dfn2_model_io_push_features(DFN2ModelIoState *state, const float *erb,
                                const float *spec);

/* Call after each invocation: 0 when every registered element is finite (or nothing is registered), -1 on NULL or a
 * non-finite element. Writes nothing: the caller zeroes with dfn2_model_io_zero_recurrent(). */
int dfn2_model_io_validate_state(const DFN2ModelIoState *state);

/* reset: back to the init values (windows, registered state, frame count), keeping header, registration and
 * pointers (restarts a state in use); zero_recurrent: the registered arrays only. Each advances the generation
 * once (1 after init, modulo 2^32; 0 for NULL); NULL is ignored. */
void dfn2_model_io_reset(DFN2ModelIoState *state);
void dfn2_model_io_zero_recurrent(DFN2ModelIoState *state);
unsigned int dfn2_model_io_state_generation(const DFN2ModelIoState *state);

/* ---- DeepFilterNet2 per-frame functions and the model state they advance; spectra are normalized=True
 * (dfn2_stft_scale in, dfn2_stft_unscale out); L, D, N = mask_lookahead, df_lookahead, frames_per_call. The per-call
 * sequence is dfn2_stream.h's: pre_frame x N, views, accelerator, validate_run, post_frame / post_frame_identity x N.
 * The pool is the caller's and holds no recurrent state. */

#define DFN2_PREPOST_ALIGNMENT 16u   /* the one alignment of every module (audiolib mem_align.h) */
/* In the stream's build_flags_hash; bump on any change of pool size or carve order. */
#define DFN2_PREPOST_CARVE_VERSION 15u

/* Frames the output trails the input by, on top of the framing's hop: L + D, whatever N is. */
static inline int dfn2_prepost_latency_frames(const DFN2Grid *grid) {
    return grid->mask_lookahead + grid->df_lookahead;
}

/* Element counts at the accelerator boundary; the heads hold frames_per_call frames, oldest first. */
static inline size_t dfn2_prepost_erb_elements(const DFN2Grid *grid) {
    return (size_t)grid->input_frames * (size_t)grid->n_erb;
}

static inline size_t dfn2_prepost_spec_elements(const DFN2Grid *grid) {
    return (size_t)2 * (size_t)grid->input_frames * (size_t)grid->df_bins;
}

static inline size_t dfn2_prepost_erb_mask_elements(const DFN2Grid *grid) {
    return (size_t)grid->frames_per_call * (size_t)grid->n_erb;
}

/* 0 for the mask-only model (no deep filter heads: its df_order is 0). */
static inline size_t dfn2_prepost_coefs_elements(const DFN2Grid *grid) {
    return (size_t)grid->frames_per_call * (size_t)grid->df_bins * (size_t)grid->df_order * 2u;
}

static inline size_t dfn2_prepost_alpha_elements(const DFN2Grid *grid) {
    return grid->mask_only ? 0u : (size_t)grid->frames_per_call;
}

typedef struct DFN2PrepostConfig {
    DFN2Grid     grid;          /* the grid the instance runs (dfn2_grid_make); copied at init */
    const float *erb_fwd;       /* required, borrowed, bin-major [n_bins][n_erb] */
    const float *erb_inv;       /* required, borrowed, band-major [n_erb][n_bins] */
    float        atten_lim_db;  /* |x| dB limit, sign ignored; 0 disables  */
    /* Optional recurrent-state registration (borrowed, element counts) under dfn2_registration_check().
     * Zeroed at init and reset, finite-checked at every validate_run; not in the pool size. */
    float       *h_gru;
    size_t       h_gru_elements;
    float       *df_convp_history;
    size_t       df_convp_history_elements;
} DFN2PrepostConfig;

typedef struct DFN2Prepost DFN2Prepost;

/* Accelerator inputs: pointers into the pool, valid for the instance's life; the windows are read-only.
 * State tensors are the registered buffers (NULL / 0 when none, and df_convp_history for the mask-only
 * model); the `*_out` outputs alias them (read every state input before writing any state output). */
typedef struct DFN2PrepostInputs {
    const float *erb;               /* 'erb'  (1,1,input_frames,n_erb) */
    const float *spec;              /* 'spec' (1,2,input_frames,df_bins) */
    const float *h_gru;             /* 'h_gru' (1,rows,1,hidden): the registered buffer */
    const float *df_convp_history;  /* 'df_convp_history' (1,channels,window,df_bins): ditto */
    size_t erb_elements;
    size_t spec_elements;
    size_t h_gru_elements;
    size_t df_convp_history_elements;
} DFN2PrepostInputs;

/* Accelerator-writable outputs: the heads (NaN-filled by views() so validate_run() detects a partial write;
 * N frames each, frame-major, oldest first) and the state outputs aliasing the inputs' state. The mask-only
 * model has the erb_mask head alone: coefs, alpha and df_convp_history_out are NULL with 0 elements. */
typedef struct DFN2PrepostOutputs {
    float *erb_mask;                /* 'erb_mask'  [N][n_erb]               */
    float *coefs;                   /* 'df_coefs'  [N][bins][order][2]      */
    float *alpha;                   /* 'df_alpha'  [N]                      */
    float *h_gru_out;               /* the registered buffer                */
    float *df_convp_history_out;    /* the registered buffer                */
    size_t erb_mask_elements;
    size_t coefs_elements;
    size_t alpha_elements;
    size_t h_gru_elements;
    size_t df_convp_history_elements;
} DFN2PrepostOutputs;

/* Return codes of the prepost functions. pre_frame: READY (a job is due) / NOT_READY; post_frame: READY (a spectrum is
 * emitted) / NOT_READY (warm-up); every other function OK, or ERR_ARG (NULL, bad argument; nothing advanced) /
 * ERR_NONFINITE (validate_run refused the run: the state is zeroed once and the generation advanced once). */
enum {
    DFN2_PREPOST_OK = 0,
    DFN2_PREPOST_ERR_ARG = -1,
    DFN2_PREPOST_ERR_NONFINITE = -2,
    DFN2_PREPOST_NOT_READY = 0,
    DFN2_PREPOST_READY = 1
};

/* Fill a config for `grid` (copied), the rest NULL/0; -1 on NULL or an invalid grid. */
int dfn2_prepost_config_defaults(DFN2PrepostConfig *cfg, const DFN2Grid *grid);

/* Exact pool size in bytes, a multiple of DFN2_PREPOST_ALIGNMENT; 0 (refused) on NULL, missing ERB matrices, non-finite
 * atten_lim_db, or an invalid grid or state registration. */
size_t dfn2_prepost_get_mem_size(const DFN2PrepostConfig *cfg);

/* Construct in caller memory (16-byte aligned, `bytes` >= the reported size), starting reset. NULL on a bad
 * config, ERB tables failing dfn2_erb_tables_valid(), or a misaligned or undersized pool (pool and registered buffers untouched). */
DFN2Prepost *dfn2_prepost_init(const DFN2PrepostConfig *cfg, void *pool, size_t bytes);

/* Back to the start: rings, windows and registered state zeroed, clocks and normalisers restarted, generation advanced;
 * config, borrowed pointers and pool stay. Reset your own AcStft / AcIstft too. */
void dfn2_prepost_reset(DFN2Prepost *p);

/* Zero the registered recurrent tensors and advance the generation (a run that started may have written them); the buffers
 * are untouched when none are registered. NULL is ignored. */
void dfn2_prepost_zero_state(DFN2Prepost *p);

/* Generation of the recurrent state: 1 after init, plus one per reset, refused validate_run() and
 * zero_state(); 0 for NULL. A runtime with its own state copy reloads quantized zeros on every change. */
unsigned int dfn2_prepost_state_generation(const DFN2Prepost *p);

const DFN2Grid *dfn2_prepost_grid(const DFN2Prepost *p);   /* the grid it runs; NULL for NULL */

/* Point at caller-loaded ERB matrices, borrowed and never copied. Between calls only; a swap consistent per
 * source frame needs a reset first. -1 on NULL or tables failing dfn2_erb_tables_valid(). */
int dfn2_prepost_set_erb_matrices(DFN2Prepost *p, const float *erb_fwd, const float *erb_inv);

/* |atten_lim_db| dB attenuation limit (sign ignored, 0 disables), between calls only; -1 on NULL or non-finite.
 * Read at each post_frame, so it applies to every frame post-processed after the call. */
int dfn2_prepost_set_atten_lim(DFN2Prepost *p, float atten_lim_db);

/* Pre, one frame: the features of est (n_bins bins, MODEL scale) advance the graph windows. Bins are not
 * checked: each must be finite with |bin| <= 2^63, else the normaliser stays corrupt until reset. READY when
 * the call's window is complete (a job is due), NOT_READY not yet (the first L frames at N == 1), ERR_ARG on NULL or no grid. */
int dfn2_prepost_pre_frame(DFN2Prepost *p, const float *est_re, const float *est_im);

/* Publish the accelerator boundary once per job, after the last pre_frame: window and head pointers into the pool, state
 * pointers the registered buffers (NULL when none); heads NaN-prefilled, state not. ERR_ARG on NULL. */
int dfn2_prepost_views(DFN2Prepost *p, DFN2PrepostInputs *inputs, DFN2PrepostOutputs *outputs);

/* Largest |value| of an erb_mask or coefs element that validate_run() accepts (a sigmoid mask is at most 1). */
#define DFN2_PREPOST_HEAD_LIMIT 1.0e6f

/* Check the accelerator's output for the whole call: every head finite and within DFN2_PREPOST_HEAD_LIMIT (alpha finite), then the
 * registered state. OK accepted, nothing written. ERR_NONFINITE refused: the registered tensors are zeroed and the generation
 * advanced once. ERR_ARG on NULL, nothing touched. */
int dfn2_prepost_validate_run(DFN2Prepost *p);

/* Post, one frame, with head `slot`: app is this frame's application spectrum, out the enhanced frame (n_bins bins each,
 * never aliasing). READY emitted; NOT_READY no spectrum yet (the first L + D frames: out zeroed; below L the head is
 * discarded); ERR_ARG on NULL, slot outside [0, N) or non-finite alpha / attenuation limit, nothing advanced.
 * Advances the rings and the clock. */
int dfn2_prepost_post_frame(DFN2Prepost *p, int slot, const float *app_re, const float *app_im,
                            float *out_re, float *out_im);

/* Post, one frame, identity heads (unit band mask, zero taps, alpha 0): the rings and the clock advance as post_frame(), so later
 * deep-filter taps read the frame; while the clock is below L the frame is queued without heads. Same returns and out as post_frame(). */
int dfn2_prepost_post_frame_identity(DFN2Prepost *p, const float *app_re, const float *app_im,
                                     float *out_re, float *out_im);

/* Source frame (from 0) of the last emission, written to *frame; -1 on NULL or before the first emission. */
int dfn2_prepost_output_frame_index(const DFN2Prepost *p, long long *frame);

/* Accelerator callbacks: infer() gets the job's views and returns the run status (stream_run.h): 0 once every output
 * is written, STREAM_RUN_NOT_STARTED when it ran nothing, else a started run that failed; reset() is optional; a model
 * that infers must publish an io_descriptor passing dfn2_model_io_descriptor_validate(). */
typedef struct DFN2Model {
    void *user;
    int (*infer)(void *user, const DFN2PrepostInputs *inputs, DFN2PrepostOutputs *outputs);
    void (*reset)(void *user);
    const DFN2ModelIoDescriptor *io_descriptor;   /* NULL = not published */
} DFN2Model;

#ifdef __cplusplus
}
#endif

#endif /* DFN2_PROCESS_H */
