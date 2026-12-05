/* DeepFilterNet2 grid: the signal grid, model geometry, lookahead pair and normaliser settings one
 * instance runs, as a run-time value. The application builds a DFN2Grid with dfn2_grid_make() and
 * passes it to every object; it must equal the grid the checkpoint was trained and exported for.
 * Which (sample rate, fft size) maps to which geometry and settings is the application's table. The graph
 * contract follows the grid. */

#ifndef DFN2_GRID_H
#define DFN2_GRID_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Temporal kernel of the graph's input convolution: N heads need N + DFN2_MODEL_INPUT_FRAMES - 1
 * feature frames. */
#define DFN2_MODEL_INPUT_FRAMES         3

/* Validation bounds of dfn2_grid_make(): they reject what the model cannot build. */
#define DFN2_GRID_MASK_LOOKAHEAD_MAX    2      /* the mask path reads a three-frame window */
#define DFN2_GRID_DF_ORDER_MAX          16     /* no Python bound; keeps the rings sensible */
#define DFN2_MODEL_MAX_FRAMES_PER_CALL  64     /* export_onnx.py --frames-per-call */

/* The feature normalisers' time constants and linspace seeds (config.ini [feature]): fixed by the
 * checkpoint and the same for every grid, not a run-time parameter. */
#define DFN2_ERB_NORM_TAU_SEC      1.0f
#define DFN2_ERB_NORM_INIT_LO_DB   (-60.0f)    /* band 0 start */
#define DFN2_ERB_NORM_INIT_HI_DB   (-90.0f)    /* last band start */
#define DFN2_ERB_NORM_SCALE_DB     40.0f
#define DFN2_SPEC_NORM_TAU_SEC     1.0f
#define DFN2_SPEC_NORM_INIT_LO     0.001f      /* bin 0 start */
#define DFN2_SPEC_NORM_INIT_HI     0.0001f     /* bin df_bins-1 start */

/* torch.stft(normalized=True)'s analysis scale and its matching synthesis scale: a pure function
 * of n_fft, derived wherever needed instead of carried on DFN2Grid. */
static inline float dfn2_stft_scale(int n_fft) { return 1.0f / sqrtf((float)n_fft); }
static inline float dfn2_stft_unscale(int n_fft) { return sqrtf((float)n_fft); }

/* What a trained and exported model fixes (config.ini [signal], [model]). mask_only 1: the mask-only
 * model (stage 1 alone, no deep filter; df_order is range-checked only and stored 0, df_lookahead must
 * be 0); 0: the full model. frames_per_call = hops per accelerator call. */
typedef struct DFN2GridSpec {
    int    sample_rate;
    int    n_fft;
    int    n_erb;
    int    df_bins;
    int    df_order;
    int    mask_lookahead;
    int    df_lookahead;
    int    frames_per_call;
    int    mask_only;
} DFN2GridSpec;

typedef struct DFN2Grid {
    int    sample_rate;
    int    n_fft;           /* frame size = analysis window length */
    int    hop;             /* n_fft / 2 */
    int    n_bins;          /* n_fft / 2 + 1 */
    int    n_erb;
    int    df_bins;         /* bins owned by the deep filter (the lowest ones) */
    int    df_order;        /* deep-filter taps; 0 when mask-only */
    int    mask_lookahead;  /* future frames of the graph's input window (0..2) */
    int    df_lookahead;    /* future deep-filter taps (0..df_order-1; 0 when mask-only) */
    int    df_history;      /* df_order - df_lookahead - 1 past taps; 0 when mask-only */
    int    ring;            /* frames the state rings hold (dfn2_process.h) */
    int    frames_per_call; /* hops per accelerator call */
    int    input_frames;    /* frames_per_call + DFN2_MODEL_INPUT_FRAMES - 1 */
    int    mask_only;       /* 1: the mask-only model (no deep filter, one state tensor) */
    float  erb_norm_alpha;  /* dfn2_norm_alpha() of DFN2_ERB_NORM_TAU_SEC at this grid's hop rate */
    float  spec_norm_alpha; /* dfn2_norm_alpha() of DFN2_SPEC_NORM_TAU_SEC at this grid's hop rate */
} DFN2Grid;

/* Status codes; -8 and -13 are unassigned and must not be reused. */
enum {
    DFN2_GRID_OK = 0,
    DFN2_GRID_ERR_NULL = -1,
    DFN2_GRID_ERR_SAMPLE_RATE = -2,
    DFN2_GRID_ERR_N_FFT = -3,
    DFN2_GRID_ERR_N_ERB = -4,
    DFN2_GRID_ERR_DF_BINS = -5,
    DFN2_GRID_ERR_MASK_LOOKAHEAD = -6,
    DFN2_GRID_ERR_DF_LOOKAHEAD = -7,
    DFN2_GRID_ERR_INCONSISTENT = -9,
    DFN2_GRID_ERR_DF_ORDER = -10,
    DFN2_GRID_ERR_FRAMES_PER_CALL = -11,
    DFN2_GRID_ERR_NORM_ALPHA = -12,  /* the fixed-tau EMA alpha rounds to 0 or 1 at this sample rate */
    DFN2_GRID_ERR_MASK_ONLY = -14    /* mask_only is not 0 or 1 */
};

/* Derive a grid from the spec and validate it: DFN2_GRID_OK (grid written), or the first failing
 * check (grid untouched):
 *   sample_rate > 0; n_fft a size audiolib's framing builds (ac_stft_get_mem_size() is not 0) with
 *     n_bins <= 65535 (16-bit ERB spans)
 *   n_erb a positive multiple of 4 (the ERB kernel runs bands in fours, the encoder halves the band
 *     axis twice), every band at least two bins: 2 * n_erb <= n_bins
 *   mask_only 0 or 1
 *   df_bins in [2, n_bins], below n_bins unless mask_only
 *   df_order in [1, 16]; with mask_only any value in [0, 16], stored as 0
 *   mask_lookahead in [0, 2]; df_lookahead in [0, df_order - 1], 0 with mask_only
 *   frames_per_call in [1, 64]
 *   both normaliser alphas (fixed tau, this grid's hop rate) strictly in (0, 1) */
int dfn2_grid_make(const DFN2GridSpec *spec, DFN2Grid *grid);

/* The same checks on an existing grid, plus every derived field must equal what dfn2_grid_make()
 * derives (hand-edited hop, ring or alpha: refused). Run by every entry point on a grid. */
int dfn2_grid_validate(const DFN2Grid *grid);

/* train.py make_norm_alpha(): exp(-(hop / sample_rate) / tau_sec) rounded to three decimals (one
 * more while it reaches 1.0), as float32; the exact binary value rounds half to even, as Python's
 * round(). A tau that is not a float32 value (0.3) enters as its float32 value, so a rare tau may
 * land one rounding step from make_norm_alpha on the decimal. */
float dfn2_norm_alpha(int sample_rate, int hop, float tau_sec);

/* A short name for a status, for a log line. Never NULL. */
const char *dfn2_grid_status_text(int status);

/* ---- DFN2 graph contract: the state layout version, the descriptor of a graph's external fields validated against
 * a grid, and the registration of the application's recurrent state. */

/* Layout version of the graph's state tensors (h_gru and, for the full model, df_convp_history); it does
 * not depend on the frames per call, and 4-7 are never reused. The mask-only model has its own
 * version, so a graph of the other kind is refused. */
#define DFN2_MODEL_IO_LAYOUT_VERSION_FULL      8u
#define DFN2_MODEL_IO_LAYOUT_VERSION_MASK_ONLY 9u

static inline uint32_t dfn2_model_io_layout_version(const DFN2Grid *grid) {
    return grid->mask_only ? DFN2_MODEL_IO_LAYOUT_VERSION_MASK_ONLY : DFN2_MODEL_IO_LAYOUT_VERSION_FULL;
}

/* A graph's external contract, compared field by field. */
typedef struct DFN2ModelIoDescriptor {
    uint32_t layout_version;
    int sample_rate;
    int fft_size;
    int hop_size;
    int spectrum_bins;
    int erb_bands;
    int df_bins;
    int df_order;                  /* the grid's (0 when mask-only)          */
    int mask_lookahead;
    int df_lookahead;
    int input_frames;              /* N + 2 (metadata input_feature_frames)  */
    int state_tensor_count;        /* 2: h_gru, df_convp_history; 1 for the mask-only model */
} DFN2ModelIoDescriptor;

/* Fill the descriptor for `grid`; -1 on NULL or an invalid grid. */
int dfn2_model_io_descriptor_default(const DFN2Grid *grid, DFN2ModelIoDescriptor *descriptor);

/* 0 if every field equals the contract for `grid`, -1 otherwise (NULL, invalid grid). */
int dfn2_model_io_descriptor_validate(const DFN2Grid *grid, const DFN2ModelIoDescriptor *descriptor);

/* The registration rule of the recurrent state: the h_gru pair is set and, for the full model, the
 * df_convp_history pair too, or all values are NULL/0; for the mask-only model any df_convp_history value
 * is invalid. A pair is set when pointer and count are both nonzero; a pointer with count 0 or a count
 * without a pointer is refused. Returns 0 when valid, -1 otherwise (also for a count whose byte size overflows). */
int dfn2_registration_check(int mask_only, const float *h_gru, size_t h_gru_elements,
                            const float *df_convp_history, size_t df_convp_history_elements);

#ifdef __cplusplus
}
#endif

#endif /* DFN2_GRID_H */
