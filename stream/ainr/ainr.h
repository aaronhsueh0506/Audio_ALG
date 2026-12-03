/* AINR customer interface. The customer sets {sr, fft, hop_in}, the model (model_id, AINR_MODEL_ID_*) and the grid's
 * ERB tables; the library resolves the model's grid, N = hop_in / (fft / 2) and graph. Files (graph, ERB tables)
 * and the accelerator (open graph, move tensors, run, read back) stay the sample's:
 *
 *     AinrConfig cfg = { sr, fft, hop_in };  cfg.model_id = AINR_MODEL_ID_FULL;
 *     ainr_get_mem_size(&cfg, &req);  ainr_get_graph_info(&cfg, &gi);   // gi.file, gi.ports, gi.erb_file
 *     ...load gi.erb_file (ainr_erb_file.h) into erb_fwd / erb_inv; cfg.erb_fwd, cfg.erb_inv, cfg.n_erb = gi.n_erb...
 *     ...allocate req.bytes at req.alignment...  ainr_init(&cfg, pool, req.bytes, &ctx);   // no SDK, no file
 *     ...open gi.file, seed the state sync from ainr_state_generation()...
 *     for each block of hop_in samples:
 *         ainr_preprocess(ctx, pcm_in, &work);          // work.action: SUBMIT or BYPASS
 *         ...SUBMIT: run the accelerator on work (state sync and readback recovery are the sample's);
 *            BYPASS: no accelerator call...
 *         ainr_postprocess(ctx, run_status, pcm_out);   // hop_in valid samples, BYPASS block included
 *     the output trails the input by gi.queue_frames + 1 model hops
 *
 * Run status and state generation: see STREAM_RUN_*. The accelerator's state is zero when the generation
 * is seeded after init. The status of a BYPASS block is not read.
 *
 * A block whose run did not succeed still calls ainr_postprocess() with its run status. A config without a graph is
 * refused by ainr_get_graph_info() (AINR_ERR_NO_GRAPH) before any SDK call. Every successful preprocess pairs with one
 * postprocess, a SUBMIT block also with one run. A BYPASS block occurs only at N == 1, among the first blocks after
 * init or reset of a model with a mask lookahead (work.action says which): no job, its work is all zero
 * (state_generation included), its output is silence. At N > 1 every block is one SUBMIT job whose graph reads N + 2
 * feature frames (the block's N and the two before) and returns N heads, for frames the mask lookahead earlier. The
 * output has the latency of N == 1; with a mask lookahead the first block's first heads are before the stream start
 * (silence), so the accelerator's state has seen that many more frames than at N == 1. StreamWork has the same size in every archive variant: a client linked to the wrong
 * variant sees another input_count/output_count, not an overrun. A context is used from one thread at a time. */

#ifndef AINR_H
#define AINR_H

#include <stddef.h>
#include <stdint.h>

/* Types the AI products share with their caller: the pool request, the reported graph, the block's work and the run
 * status. The same guarded block is in every AI product header, so two of them compile in one unit. */
#ifndef STREAM_COMMON_RUN_H
#define STREAM_COMMON_RUN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define STREAM_WORK_MAX_INPUTS  5   /* largest signal count of a registered graph */
#define STREAM_WORK_MAX_OUTPUTS 3   /* largest head count of a registered graph */
#define STREAM_MAX_IN_PORTS     18  /* largest port lists of a graph, states included */
#define STREAM_MAX_OUT_PORTS    17

/* Pool size and alignment a library needs for one config. */
typedef struct StreamMemReq {
    uint64_t bytes;
    uint32_t alignment;
} StreamMemReq;

/* ONNX logical shape of one graph port (lower rank: leading axes 1); elements = b * c * h * w. peer: for a state
 * port, the index of the same state on the other side (an input's output index, an output's input index); -1 for a
 * signal or a head. */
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

/* Row-major float32 view in the ONNX logical order [b][c][h][w], w innermost; elements == b * c * h * w. */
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

/* One block: inputs[] are the graph's signals in order, outputs[] its heads; the recurrent state stays in the
 * accelerator. The views are valid until the paired postprocess; do not write the inputs. Before a run, zero the
 * accelerator's state when state_generation differs from its value at the last zeroing (0 on a BYPASS block). */
typedef struct StreamWork {
    StreamWorkAction action;
    StreamTensorIn   inputs[STREAM_WORK_MAX_INPUTS];
    int              input_count;
    StreamTensorOut  outputs[STREAM_WORK_MAX_OUTPUTS];
    int              output_count;
    unsigned int     state_generation;
} StreamWork;

/* Status of a SUBMIT block, passed to postprocess (ignored on BYPASS): OK = every head written by a completed
 * run; NOT_STARTED = no run started, the accelerator state untouched; any other value = the state may be dirty.
 * The library advances the state generation whenever the device state may no longer be the one to continue from
 * (reset, refused commit, a dirty status, a model restart); before a run, zero the accelerator's state when the
 * generation differs from the value at the last zeroing. */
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

#define AINR_ALIGNMENT 16u

/* The models of this library; AinrConfig.model_id names the one a context runs. AINR_MODEL_ID_NONE (0) and any other
 * value are refused with AINR_ERR_MODEL_ID: there is no default model. */
#define AINR_MODEL_ID_NONE    0
#define AINR_MODEL_ID_FULL    1   /* band mask and deep filter; 16 kHz / 256 and 48 kHz / 1024 */
#define AINR_MODEL_ID_LITE    2   /* band mask only, a smaller graph; 48 kHz / 1024 */
#define AINR_MODEL_ID_FULL_L0 3   /* the full model trained without mask lookahead (one hop less latency); 16, 32 and 48 kHz */

typedef struct AinrConfig {
    int sr;        /* Hz */
    int fft;       /* FFT size; model_hop = fft / 2 */
    int hop_in;    /* new PCM samples per call: a positive multiple of model_hop, N = hop_in / model_hop */
    /* The grid's ERB tables, borrowed for the context's life (get_mem_size does not read them): erb_fwd bin-major
     * [n_bins][n_erb], erb_inv band-major [n_erb][n_bins], n_bins = fft / 2 + 1, as ainr_erb_file.h loads them.
     * n_erb is the tables' band count; init refuses one other than the grid's (AinrGraphInfo.n_erb). */
    const float *erb_fwd;
    const float *erb_inv;
    int          n_erb;
    int          model_id;   /* AINR_MODEL_ID_*; NONE is refused */
} AinrConfig;

enum {
    AINR_OK = 0,
    AINR_ERR_NULL = -1,
    AINR_ERR_MODEL_ID = -2,                     /* cfg->model_id is AINR_MODEL_ID_NONE, no model of this library, or not of this archive variant */
    AINR_ERR_GRID = -3,                         /* the model has no grid for (sr, fft) */
    AINR_ERR_IN_HOP = -4,                       /* hop_in is not a positive multiple of model_hop */
    AINR_ERR_FRAMES_PER_CALL = -6,              /* N beyond the model's maximum (64) */
    AINR_ERR_POOL = -7,                         /* pool too small or misaligned */
    AINR_ERR_ERB_TABLES = -8,                   /* erb_fwd / erb_inv NULL, n_erb not the grid's, a non-finite or negative forward value, or an inverse that is not a partition of unity */
    AINR_ERR_SEQUENCE = -9,                     /* preprocess/postprocess not called in pairs */
    AINR_ERR_NONFINITE_INPUT = -10,             /* _freq bin NaN/Inf or beyond 2^63 * sqrt(fft); NaN/Inf atten_lim */
    AINR_ERR_NO_GRAPH = -11                     /* the configuration is valid but no graph is registered for it */
};

/* Short text for a status code, for a log line. Never NULL. */
const char *ainr_status_text(int code);

/* The graph a configuration runs and what the sample needs before init: the file to open under the sample's model
 * directory, the model's ID (cfg->model_id, for logs), N, the ports in order (StreamWiring; a state port's peer is its
 * other end), the ERB table file of the grid (fb_<sr>_<n_erb>.bin) with its n_bins x n_erb, and queue_frames: the
 * final PCM trails the input by queue_frames + 1 model hops (_freq: after the caller's own ISTFT), for every N. The
 * strings are the library's, valid for the program's life. */
typedef struct AinrGraphInfo {
    const char   *file;
    int           model_id;
    int           frames;
    StreamWiring  ports;
    const char   *erb_file;
    int           n_bins, n_erb;
    int           queue_frames;
} AinrGraphInfo;

/* ---- PCM family ----
 * int16 in and out (/ 32768 in, clipped out): a float caller pays one 16-bit requantization, about 1 LSB, per side. */

typedef struct AinrCtx AinrCtx;

/* Pool size and alignment for cfg: AINR_OK (req filled) or an AINR_ERR_* (req untouched). Checked in order:
 * the model, its grid, hop_in divisibility, N range. */
int ainr_get_mem_size(const AinrConfig *cfg, StreamMemReq *req);

/* The graph of cfg (either family; reads model_id, sr, fft and hop_in only), before ainr_init(): AINR_OK (info filled),
 * ainr_get_mem_size()'s refusals in its order, then AINR_ERR_NO_GRAPH; info is zeroed on a refusal. */
int ainr_get_graph_info(const AinrConfig *cfg, AinrGraphInfo *info);

/* Constructs in the pool (AINR_ALIGNMENT-aligned, >= ainr_get_mem_size() bytes) over cfg's ERB tables. AINR_OK sets
 * *ctx; an AINR_ERR_* leaves *ctx NULL, and a small or misaligned pool or missing tables leave the pool unwritten. */
int ainr_init(const AinrConfig *cfg, void *pool, size_t pool_bytes, AinrCtx **ctx);

/* Back to the start: state zeroed, generation advanced, an open call dropped; ERB tables kept. */
void ainr_reset(AinrCtx *ctx);

/* Attenuation limit of |atten_lim_db| dB (sign ignored; 0 disables, the default), between blocks only.
 * AINR_ERR_SEQUENCE while a preprocess awaits its postprocess, AINR_ERR_NONFINITE_INPUT for NaN/Inf,
 * AINR_ERR_NULL for NULL; else 0. Kept by ainr_reset(). The _freq variant is the same. */
int ainr_set_atten_lim(AinrCtx *ctx, float atten_lim_db);

/* Current state generation (0 for NULL): seeds the sample's sync after init or reset; see the run-status rule above.
 * All-zero bytes are quantized zero: the port check refuses a fixed-point state port with zero_point != 0. */
unsigned int ainr_state_generation(const AinrCtx *ctx);

/* One block in: exactly cfg->hop_in samples. AINR_OK: work SUBMIT holds the block's one job (run it, then ainr_postprocess()),
 * work BYPASS holds none (skip the accelerator, call ainr_postprocess() all the same). AINR_ERR_SEQUENCE (no postprocess
 * since the last call) or AINR_ERR_NULL: no block is open. */
int ainr_preprocess(AinrCtx *ctx, const int16_t *pcm_in, StreamWork *work);

/* Closes the block with its run status: 0 commits, anything else bypasses with a near-identity pass-through. Returns 0 with hop_in samples in pcm_out either way;
 * AINR_ERR_SEQUENCE without a matching preprocess (pcm_out untouched). */
int ainr_postprocess(AinrCtx *ctx, int run_status, int16_t *pcm_out);

/* ---- Spectrum -> spectrum ("_freq") family ----
 * Same config, graph and StreamWork as the PCM family; only the data crossing the block boundary differs.
 * Spectra are AUDIO scale (AcStft/AcIstft with scale 1.0, ac_stft_config_default(), the PCM scaled as
 * int16 / 32768), frame-major, oldest first, N frames of n_bins. The caller owns the analysis and synthesis:
 * it supplies an estimate spectrum E (features, mask, deep filter) and an apply spectrum P (what mask, deep
 * filter and attenuation limit act on) and does the ISTFT/OLA of the result; E == P (same pointers) is the
 * single-spectrum case. After ainr_reset_freq() reset the analyser too (ac_stft_reset()). A bypass delivers
 * P-aligned near-identity. Direct (non-bridge) caller: an upstream restart at input frame f belongs to the output
 * frame f + queue_frames (position f + queue_frames of the delivered frames, block (f + queue_frames) / N); clear the
 * caller's synthesis (ac_istft_reset()) just before pushing it. Through AinrBridge,
 * ainr_bridge_reset_synthesis() on the hop of the event is that same point; the model keeps running. */

typedef struct AinrFreqCtx AinrFreqCtx;

/* As ainr_get_mem_size(), for the spectrum -> spectrum family: a smaller pool, with no analysis, synthesis or PCM
 * buffer in it. */
int ainr_get_mem_size_freq(const AinrConfig *cfg, StreamMemReq *req);

/* As ainr_init(), for the spectrum -> spectrum family. */
int ainr_init_freq(const AinrConfig *cfg, void *pool, size_t pool_bytes, AinrFreqCtx **ctx);

/* As ainr_reset(), for the spectrum -> spectrum family. */
void ainr_reset_freq(AinrFreqCtx *ctx);

/* As ainr_set_atten_lim(), for the spectrum -> spectrum family. */
int ainr_set_atten_lim_freq(AinrFreqCtx *ctx, float atten_lim_db);

/* As ainr_state_generation(), for the spectrum -> spectrum family. */
unsigned int ainr_state_generation_freq(const AinrFreqCtx *ctx);

/* As ainr_preprocess() for N frames each of est/app re/im. A bin that is NaN/Inf or beyond 2^63 * sqrt(fft) (its feature
 * power would overflow) refuses the block (AINR_ERR_NONFINITE_INPUT) before any frame is consumed: state untouched, no
 * block open, so no run and no postprocess_freq; queued frames come out a block late. */
int ainr_preprocess_freq(AinrFreqCtx *ctx, const float *est_re, const float *est_im,
                         const float *app_re, const float *app_im, StreamWork *work);

/* Closes the block like ainr_postprocess(), writing N frames of enhanced spectrum (out_re/out_im: N * n_bins
 * floats each). */
int ainr_postprocess_freq(AinrFreqCtx *ctx, int run_status, float *out_re, float *out_im);

#ifdef __cplusplus
}
#endif

#endif /* AINR_H */
