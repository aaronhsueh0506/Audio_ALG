/* AIAEC customer interface. The caller sets {sr, fft, hop_in, model_id} (AIAEC_MODEL_ID_*); the library resolves
 * N = hop_in / (fft / 2) and the graph ports. The accelerator (open graph, move tensors, run, read back) and every file
 * are the sample's. Every successful preprocess pairs with one postprocess, a SUBMIT block also with one run; a BYPASS
 * block has no run and its work is all zero. Run status and state generation: see STREAM_RUN_*. The output trails the
 * input by one model hop (fft / 2 samples), every model and N. A context is used from one thread at a time.
 *
 *     AiaecConfig cfg = { sr, fft, hop_in, AIAEC_MODEL_ID_E2E };
 *     aiaec_get_mem_size(&cfg, &req);  aiaec_get_graph_info(&cfg, &gi);   // gi.ports
 *     ...allocate the pool...
 *     aiaec_init(&cfg, pool, req.bytes, &ctx);                  // pool: req.bytes at req.alignment; no SDK, no file
 *     per block of hop_in samples:
 *         aiaec_preprocess(ctx, &in, &work);                    // work.action: SUBMIT or BYPASS
 *         ...SUBMIT: the sample's accelerator run on work; BYPASS: no accelerator call...
 *         aiaec_postprocess(ctx, run_status, pcm_out);          // once per successful preprocess, BYPASS included
 */

#ifndef AIAEC_H
#define AIAEC_H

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

/* AiaecConfig.model_id; 0 and any other value are refused with AIAEC_ERR_MODEL_ID (there is no default model). HYBRID
 * takes its residual input from aiaec_front.h. */
#define AIAEC_MODEL_ID_E2E    1    /* takes the microphone and the far end (AIAEC_INPUT_MIC_FAR) */
#define AIAEC_MODEL_ID_HYBRID 10   /* takes a linear AEC's residual and the far end (AIAEC_INPUT_RESIDUAL_FAR) */

typedef struct AiaecConfig {
    int sr;        /* Hz */
    int fft;       /* FFT size; model_hop = fft / 2 */
    int hop_in;    /* new samples per channel per call: a positive multiple of model_hop; N = hop_in / model_hop */
    int model_id;  /* AIAEC_MODEL_ID_* */
} AiaecConfig;

enum {
    AIAEC_OK = 0,
    AIAEC_ERR_NULL = -1,
    AIAEC_ERR_MODEL_ID = -2,          /* cfg->model_id is 0 or no model of this library */
    AIAEC_ERR_GRID = -3,              /* the model has no grid for (sr, fft) */
    AIAEC_ERR_IN_HOP = -4,            /* hop_in is not a positive multiple of model_hop */
    AIAEC_ERR_FRAMES_PER_CALL = -5,   /* N is outside the supported range */
    AIAEC_ERR_POOL = -6,              /* pool too small or misaligned */
    AIAEC_ERR_SEQUENCE = -7,          /* preprocess/postprocess not called in pairs */
    AIAEC_ERR_INPUT_KIND = -8,        /* AiaecInput.kind does not match the configured model */
    AIAEC_ERR_INPUT_SIZE = -9,        /* samples != hop_in, or (residual input) event_count != N */
    /* NaN/Inf in an input plane of a _freq input, or in a float residual input a sample beyond 2^112 (int16 PCM is not
     * checked); before any state write: no block is open, the generation does not move */
    AIAEC_ERR_NONFINITE_INPUT = -10,
    AIAEC_ERR_NO_GRAPH = -11          /* no graph for (sr, fft, N); refused by every entry, both families */
};

/* Short text for a status code, for a log line. Never NULL. */
const char *aiaec_status_text(int code);

/* The residual input's per-model-hop event from the linear AEC. An event hop is changed, or solid going false -> true
 * after an earlier hop (previous solid carried across blocks); the model restarts there (analysis and synthesis keep
 * running) and the hop's output is the residual spectrum. */
typedef struct AiaecAlignEvent {
    int changed;
    int solid;
} AiaecAlignEvent;

/* The signal shape an AiaecInput carries (AiaecGraphInfo.input_kind names the configured model's); a mismatch is
 * AIAEC_ERR_INPUT_KIND. */
typedef enum AiaecInputKind {
    AIAEC_INPUT_MIC_FAR      = 1,
    AIAEC_INPUT_RESIDUAL_FAR = 2
} AiaecInputKind;

/* The graph of a configuration, before init: model_id (= cfg->model_id), frames (= N), the ports in order
 * (StreamWiring; a state port's peer is its other end) and the input kind. */
typedef struct AiaecGraphInfo {
    int             model_id;
    int             frames;
    StreamWiring    ports;
    AiaecInputKind  input_kind;
} AiaecGraphInfo;

/* One block's input, tagged by kind; samples per channel must equal cfg->hop_in. MIC_FAR: int16 mic and far.
 * RESIDUAL_FAR: full-scale float residual_in (the linear AEC's error hop, not via int16), far_in (raw far), events
 * oldest first with event_count == N; aiaec_front.h produces them. */
typedef struct AiaecInput {
    AiaecInputKind kind;
    int            samples;
    union {
        struct {
            const int16_t *mic_in;
            const int16_t *far_in;
        } mic_far;
        struct {
            const float             *residual_in;
            const float             *far_in;
            const AiaecAlignEvent   *events;
            int                      event_count;
        } residual_far;
    } u;
} AiaecInput;

/* ---- PCM family ----
 * PCM in, PCM out; both analysis STFTs and the synthesis ISTFT are inside. */

typedef struct AiaecCtx AiaecCtx;

/* Pool size and alignment for cfg: AIAEC_OK (req filled) or an AIAEC_ERR_* (req untouched). Checked in order: the
 * model, the grid, hop_in divisibility, N within the supported range, a graph for N. */
int aiaec_get_mem_size(const AiaecConfig *cfg, StreamMemReq *req);

/* The graph of cfg (either family), before aiaec_init(): AIAEC_OK (info filled) or aiaec_get_mem_size()'s refusals in
 * its order; info is zeroed on a refusal. */
int aiaec_get_graph_info(const AiaecConfig *cfg, AiaecGraphInfo *info);

/* Constructs in the pool (req.alignment-aligned, >= aiaec_get_mem_size() bytes). AIAEC_OK sets *ctx; else an
 * AIAEC_ERR_* with *ctx NULL, by the same check order and then AIAEC_ERR_POOL. */
int aiaec_init(const AiaecConfig *cfg, void *pool, size_t pool_bytes, AiaecCtx **ctx);

/* Back to the start: state zeroed, generation advanced, an open block discarded. */
void aiaec_reset(AiaecCtx *ctx);

/* Current state generation (0 for NULL): seeds the sample's state sync; the accelerator's state is zero at the value
 * read after init or reset (see STREAM_RUN_*). */
unsigned int aiaec_state_generation(const AiaecCtx *ctx);

/* One block in. AIAEC_OK: work is filled and exactly one aiaec_postprocess() must follow. A refusal opens no block and
 * changes no state; checked in order: NULL / SEQUENCE, INPUT_KIND, INPUT_SIZE, NULL input, NONFINITE_INPUT. */
int aiaec_preprocess(AiaecCtx *ctx, const AiaecInput *input, StreamWork *work);

/* Closes the block with its run status (read on SUBMIT only; ERR_SEQUENCE writes nothing); pcm_out gets hop_in samples.
 * A failed run or non-finite result (an unwritten head too) is bypassed (MIC_FAR silence, RESIDUAL_FAR the residual
 * spectrum). The generation advances on a dirty status or non-finite result, on NOT_STARTED only for an event frame. */
int aiaec_postprocess(AiaecCtx *ctx, int run_status, int16_t *pcm_out);

/* ---- Spectrum -> spectrum ("_freq") family ----
 * Same config, graph and StreamWork as the PCM family; the enhanced spectrum comes out, with no STFT / ISTFT inside.
 * Spectra are audio scale (AcStft / AcIstft defaults: PCM as int16 / 32768, sqrt-Hann, unnormalised rfft), frame-major,
 * oldest first, N frames of n_bins = fft / 2 + 1 floats per plane, real and imaginary separate. */

/* One block's spectra, tagged by kind; frames must equal N, every plane holds frames * n_bins floats. MIC_FAR: mic,
 * far. RESIDUAL_FAR: err_* is the linear AEC's error spectrum (not the raw capture), far_* the raw far; event_count ==
 * N, oldest first. */
typedef struct AiaecFreqInput {
    AiaecInputKind kind;
    int            frames;
    union {
        struct {
            const float *mic_re, *mic_im;
            const float *far_re, *far_im;
        } mic_far;
        struct {
            const float             *err_re, *err_im;
            const float             *far_re, *far_im;
            const AiaecAlignEvent   *events;
            int                      event_count;
        } residual_far;
    } u;
} AiaecFreqInput;

typedef struct AiaecFreqCtx AiaecFreqCtx;

/* As aiaec_get_mem_size(), for the _freq family: no FFT, STFT / ISTFT or PCM scratch in the pool. */
int aiaec_get_mem_size_freq(const AiaecConfig *cfg, StreamMemReq *req);

/* As aiaec_init(), for the _freq family. */
int aiaec_init_freq(const AiaecConfig *cfg, void *pool, size_t pool_bytes, AiaecFreqCtx **ctx);

/* As aiaec_reset(), for the _freq family. */
void aiaec_reset_freq(AiaecFreqCtx *ctx);

/* As aiaec_state_generation(), for the _freq family. */
unsigned int aiaec_state_generation_freq(const AiaecFreqCtx *ctx);

/* As aiaec_preprocess() with frames for samples; the NONFINITE refusal covers the four planes (N * n_bins floats each).
 * An event restarts only the model: do not reset the caller's analysers or ISTFT. */
int aiaec_preprocess_freq(AiaecFreqCtx *ctx, const AiaecFreqInput *input, StreamWork *work);

/* As aiaec_postprocess(), writing the block's N enhanced frames to out_re / out_im (N * n_bins floats each), for the
 * block opened by aiaec_preprocess_freq(). Through an AcIstft(AC_OLA_ACCUMULATE, ispec_scale 1) they equal the PCM
 * family's pcm_out. */
int aiaec_postprocess_freq(AiaecFreqCtx *ctx, int run_status, float *out_re, float *out_im);

#ifdef __cplusplus
}
#endif

#endif /* AIAEC_H */
