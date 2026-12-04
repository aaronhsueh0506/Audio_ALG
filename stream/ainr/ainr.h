/* AINR customer interface. The caller sets {sr, fft, hop_in} and model_id (AINR_MODEL_ID_*) and supplies the grid's ERB
 * tables; the library resolves N = hop_in / (fft / 2) and the graph ports. The accelerator (open graph, move tensors,
 * run, read back) and every file are the sample's. Every successful preprocess pairs with one postprocess, a SUBMIT
 * block also with one run; a BYPASS block has no run, its work is all zero and its output is silence. Run status and
 * state generation: see STREAM_RUN_*. The output trails the input by gi.queue_frames + 1 model hops. A context is used
 * from one thread at a time.
 *
 *     AinrConfig cfg = { sr, fft, hop_in, AINR_MODEL_ID_FULL };
 *     ainr_get_mem_size(&cfg, &req);  ainr_get_graph_info(&cfg, &gi);   // gi.ports, gi.n_bins, gi.n_erb
 *     ...load the ERB tables (ainr_erb_file.h): cfg.erb_fwd, cfg.erb_inv, cfg.n_erb = gi.n_erb; allocate the pool...
 *     ainr_init(&cfg, pool, req.bytes, &ctx);               // pool: req.bytes at req.alignment; no SDK, no file
 *     per block of hop_in samples:
 *         ainr_preprocess(ctx, pcm_in, &work);              // work.action: SUBMIT or BYPASS
 *         ...SUBMIT: the sample's accelerator run on work; BYPASS: no accelerator call...
 *         ainr_postprocess(ctx, run_status, pcm_out);       // once per successful preprocess, BYPASS included
 */

#ifndef AINR_H
#define AINR_H

#include <stddef.h>
#include <stdint.h>

/* Shared by the AI products: the pool request, the reported graph, the block's work and the run status. Every product
 * header carries the same guarded block, so two of them compile in one unit. */
#ifndef STREAM_COMMON_RUN_H
#define STREAM_COMMON_RUN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define STREAM_WORK_MAX_INPUTS  5   /* largest signal count of a graph */
#define STREAM_WORK_MAX_OUTPUTS 3   /* largest head count of a graph */
#define STREAM_MAX_IN_PORTS     18  /* largest port lists of a graph, states included */
#define STREAM_MAX_OUT_PORTS    17

/* Pool size and alignment a library needs for one config. */
typedef struct StreamMemReq {
    uint64_t bytes;
    uint32_t alignment;
} StreamMemReq;

/* Shape of one graph port in the order [b][c][h][w] (a lower rank has leading axes 1); elements = b * c * h * w.
 * peer: for a state port, the index of the same state at the other end; -1 for a signal or a head. */
typedef struct StreamPortShape {
    unsigned int b, c, h, w;
    size_t       elements;
    int          peer;
} StreamPortShape;

/* A graph's ports in order: inputs are signal_in_count signals then the states, outputs head_out_count heads then
 * the states; state k is input signal_in_count + k and output head_out_count + k, with one shape at both ends. */
typedef struct StreamWiring {
    int             signal_in_count;
    int             head_out_count;
    int             input_count;
    int             output_count;
    StreamPortShape inputs[STREAM_MAX_IN_PORTS];
    StreamPortShape outputs[STREAM_MAX_OUT_PORTS];
} StreamWiring;

/* Row-major float32 view in the order [b][c][h][w], w innermost; elements == b * c * h * w. */
typedef struct StreamTensorIn {
    const float *data;
    size_t elements;
    unsigned int w, h, c, b;
} StreamTensorIn;

/* As StreamTensorIn, written by the accelerator; preprocess NaN-fills it, so an unwritten element is non-finite. */
typedef struct StreamTensorOut {
    float *data;
    size_t elements;
    unsigned int w, h, c, b;
} StreamTensorOut;

typedef enum StreamWorkAction {
    STREAM_WORK_BYPASS = 0,   /* no accelerator call for this block; postprocess is still called once */
    STREAM_WORK_SUBMIT = 1    /* run the graph once on inputs[], fill outputs[] */
} StreamWorkAction;

/* One block: inputs[] are the graph's signals in order, outputs[] its heads (the entries past the counts are zero);
 * the graph's state stays in the accelerator. The views are valid until the paired postprocess; do not write the
 * inputs. state_generation: see STREAM_RUN_* (0 on a BYPASS block). */
typedef struct StreamWork {
    StreamWorkAction action;
    StreamTensorIn   inputs[STREAM_WORK_MAX_INPUTS];
    int              input_count;
    StreamTensorOut  outputs[STREAM_WORK_MAX_OUTPUTS];
    int              output_count;
    unsigned int     state_generation;
} StreamWork;

/* Status of a SUBMIT block, passed to postprocess (ignored on BYPASS): OK = every head written by a completed run;
 * NOT_STARTED = no run started, the accelerator state untouched; any other value = the state may be dirty. Before a
 * run, zero that state (all-zero bytes) when state_generation differs from its value at the last zeroing. */
enum {
    STREAM_RUN_OK          = 0,
    STREAM_RUN_NOT_STARTED = 0x4E53,
    STREAM_RUN_FAILED      = -1
};

#ifdef __cplusplus
}
#endif

#endif /* STREAM_COMMON_RUN_H */

#ifdef __cplusplus
extern "C" {
#endif

/* AinrConfig.model_id; 0 and any other value are refused with AINR_ERR_MODEL_ID (there is no default model). */
#define AINR_MODEL_ID_FULL    1   /* the full model */
#define AINR_MODEL_ID_LITE    2   /* a smaller graph */
#define AINR_MODEL_ID_FULL_L0 3   /* as FULL, one model hop less latency */

typedef struct AinrConfig {
    int sr;        /* Hz */
    int fft;       /* FFT size; model_hop = fft / 2 */
    int hop_in;    /* new PCM samples per call: a positive multiple of model_hop, N = hop_in / model_hop */
    int model_id;  /* AINR_MODEL_ID_* */
    /* ERB tables of the grid as ainr_erb_file.h loads them (erb_fwd [n_bins][n_erb], erb_inv [n_erb][n_bins], n_bins =
     * fft / 2 + 1), borrowed for the context's life and not read by get_mem_size. n_erb is the tables' band count: init
     * refuses one other than the grid's (AinrGraphInfo.n_erb). */
    const float *erb_fwd;
    const float *erb_inv;
    int          n_erb;
} AinrConfig;

enum {
    AINR_OK = 0,
    AINR_ERR_NULL = -1,
    AINR_ERR_MODEL_ID = -2,                     /* cfg->model_id is 0 or no model of this library */
    AINR_ERR_GRID = -3,                         /* the model has no grid for (sr, fft) */
    AINR_ERR_IN_HOP = -4,                       /* hop_in is not a positive multiple of model_hop */
    AINR_ERR_FRAMES_PER_CALL = -5,              /* N is outside the supported range */
    AINR_ERR_POOL = -6,                         /* pool too small or misaligned */
    AINR_ERR_SEQUENCE = -7,                     /* preprocess/postprocess not called in pairs */
    AINR_ERR_NONFINITE_INPUT = -10,             /* _freq bin NaN/Inf or beyond 2^63 * sqrt(fft); NaN/Inf atten_lim */
    AINR_ERR_NO_GRAPH = -11,                    /* no graph for (sr, fft, N); refused by every entry, both families */
    /* erb_fwd / erb_inv NULL, n_erb not the grid's, a non-finite or negative forward value, or an inverse that is not
     * a partition of unity */
    AINR_ERR_ERB_TABLES = -12
};

/* Short text for a status code, for a log line. Never NULL. */
const char *ainr_status_text(int code);

/* The graph of a configuration, before init: model_id (= cfg->model_id), frames (= N), the ports in order
 * (StreamWiring; a state port's peer is its other end), the size n_bins x n_erb of the grid's ERB tables and
 * queue_frames: the final PCM trails the input by queue_frames + 1 model hops (_freq: after the caller's own ISTFT). */
typedef struct AinrGraphInfo {
    int           model_id;
    int           frames;
    StreamWiring  ports;
    int           n_bins, n_erb;
    int           queue_frames;
} AinrGraphInfo;

/* ---- PCM family ----
 * int16 in and out (/ 32768 in, clipped out): a float caller pays one 16-bit requantization, about 1 LSB, per side. */

typedef struct AinrCtx AinrCtx;

/* Pool size and alignment for cfg: AINR_OK (req filled) or an AINR_ERR_* (req untouched). Checked in order: the model,
 * its grid, hop_in divisibility, N range, a graph for N. */
int ainr_get_mem_size(const AinrConfig *cfg, StreamMemReq *req);

/* The graph of cfg (either family; reads model_id, sr, fft and hop_in only), before ainr_init(): AINR_OK (info filled)
 * or ainr_get_mem_size()'s refusals in its order; info is zeroed on a refusal. */
int ainr_get_graph_info(const AinrConfig *cfg, AinrGraphInfo *info);

/* Constructs in the pool (req.alignment-aligned, >= ainr_get_mem_size() bytes) over cfg's ERB tables. AINR_OK sets
 * *ctx; an AINR_ERR_* leaves *ctx NULL, and a small or misaligned pool or missing tables leave the pool unwritten. */
int ainr_init(const AinrConfig *cfg, void *pool, size_t pool_bytes, AinrCtx **ctx);

/* Back to the start: state zeroed, generation advanced, an open call dropped; ERB tables kept. */
void ainr_reset(AinrCtx *ctx);

/* Attenuation limit of |atten_lim_db| dB (sign ignored; 0 disables, the default), between blocks only. Returns
 * AINR_ERR_SEQUENCE while a preprocess awaits its postprocess, AINR_ERR_NONFINITE_INPUT for NaN/Inf, AINR_ERR_NULL for
 * NULL; else 0. Kept by ainr_reset(). The _freq variant is the same. */
int ainr_set_atten_lim(AinrCtx *ctx, float atten_lim_db);

/* Current state generation (0 for NULL): seeds the sample's state sync; the accelerator's state is zero at the value
 * read after init or reset (see STREAM_RUN_*). */
unsigned int ainr_state_generation(const AinrCtx *ctx);

/* One block in: exactly cfg->hop_in samples. AINR_OK: SUBMIT work is the block's one job (run it), BYPASS work has
 * none; either way ainr_postprocess() follows. AINR_ERR_SEQUENCE (no postprocess since the last call) or AINR_ERR_NULL:
 * no block is open. */
int ainr_preprocess(AinrCtx *ctx, const int16_t *pcm_in, StreamWork *work);

/* Closes the block with its run status: 0 commits, anything else bypasses with a near-identity pass-through. Returns 0
 * with hop_in samples in pcm_out either way; AINR_ERR_SEQUENCE without a matching preprocess (pcm_out untouched). */
int ainr_postprocess(AinrCtx *ctx, int run_status, int16_t *pcm_out);

/* ---- Spectrum -> spectrum ("_freq") family ----
 * Same config, graph and StreamWork as the PCM family; only the data crossing the block boundary differs. Spectra are
 * audio scale (AcStft / AcIstft defaults, PCM as int16 / 32768), frame-major, oldest first, N frames of n_bins. The
 * caller owns analysis and synthesis: it supplies an estimate spectrum E and an apply spectrum P (E == P, the same
 * pointers, is the single-spectrum case), does the ISTFT / OLA of the result, and resets its analyser after
 * ainr_reset_freq() (ac_stft_reset()). A bypass delivers P-aligned near-identity. An upstream restart at input frame f
 * belongs to output frame f + queue_frames (block (f + queue_frames) / N): clear the caller's synthesis
 * (ac_istft_reset()) just before pushing that frame, or call ainr_bridge_reset_synthesis() on the hop of the event
 * through AinrBridge; the model keeps running. */

typedef struct AinrFreqCtx AinrFreqCtx;

/* As ainr_get_mem_size(), for the _freq family: no analysis, synthesis or PCM buffer in the pool. */
int ainr_get_mem_size_freq(const AinrConfig *cfg, StreamMemReq *req);

/* As ainr_init(), for the _freq family. */
int ainr_init_freq(const AinrConfig *cfg, void *pool, size_t pool_bytes, AinrFreqCtx **ctx);

/* As ainr_reset(), for the _freq family. */
void ainr_reset_freq(AinrFreqCtx *ctx);

/* As ainr_set_atten_lim(), for the _freq family. */
int ainr_set_atten_lim_freq(AinrFreqCtx *ctx, float atten_lim_db);

/* As ainr_state_generation(), for the _freq family. */
unsigned int ainr_state_generation_freq(const AinrFreqCtx *ctx);

/* As ainr_preprocess() for N frames each of est/app re/im. A bin that is NaN/Inf or beyond 2^63 * sqrt(fft) refuses the
 * block (AINR_ERR_NONFINITE_INPUT) before any frame is consumed: state untouched, no block open, so no run and no
 * postprocess_freq; queued frames come out a block late. */
int ainr_preprocess_freq(AinrFreqCtx *ctx, const float *est_re, const float *est_im,
                         const float *app_re, const float *app_im, StreamWork *work);

/* As ainr_postprocess(), writing N frames of enhanced spectrum (out_re/out_im: N * n_bins floats each). */
int ainr_postprocess_freq(AinrFreqCtx *ctx, int run_status, float *out_re, float *out_im);

#ifdef __cplusplus
}
#endif

#endif /* AINR_H */
