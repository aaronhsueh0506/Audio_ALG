/* AIAEC customer interface. The caller sets {sr, fft, hop_in, model_id}: the model (AIAEC_MODEL_ID_*, one archive
 * holds them all) and the grid; the compiled-in catalog resolves N = hop_in / (fft / 2), the delay depth and the graph.
 * The accelerator (open the graph, move tensors, run, read back) and every file are the sample's:
 *
 *     AiaecConfig cfg = { sr, fft, hop_in, AIAEC_MODEL_ID_E2E };
 *     aiaec_get_mem_size(&cfg, &req);  aiaec_get_graph_info(&cfg, &gi);   // gi.file, gi.ports: the graph to open
 *     ...allocate...  aiaec_init(&cfg, pool, req.bytes, &ctx);             // no SDK, no file
 *     per block of hop_in samples:
 *         aiaec_preprocess(ctx, &in, &work);        // work.action: SUBMIT or BYPASS
 *         ...SUBMIT: the sample's accelerator run on work; BYPASS: no accelerator call...
 *         aiaec_postprocess(ctx, run_status, pcm_out);   // once per successful preprocess, failed run or BYPASS included
 *     the output trails the input by one model hop (fft / 2 samples), every model, every N.
 *
 * Run status and state generation: see STREAM_RUN_*. The status of a BYPASS block is not read.
 * STREAM_RUN_NOT_STARTED leaves the generation alone, except for a residual-input packet with an event frame: the
 * restart the graph never applied advances it once.
 *
 * Work (StreamWork): inputs are the signals in graph order, outputs the heads (NaN-filled, so a head the accelerator
 * leaves unwritten counts as non-finite); a BYPASS block's work is all zero (a residual-input N = 1 event hop). The
 * shapes are gi.ports'. An event hop restarts only the model: the analysis and synthesis keep running and its pcm_out
 * is the hop's residual spectrum through them.
 *
 * Refusals of a preprocess, in this order, before any state change and with no block opened: NULL / SEQUENCE,
 * INPUT_KIND, INPUT_SIZE, NULL input, NONFINITE_INPUT (a NaN or Inf in any plane of a _freq input; for the float PCM
 * residual input a sample beyond AIAEC_PCM_LIMIT_BITS too; int16 PCM has no check).
 *
 * The residual input (AIAEC_INPUT_RESIDUAL_FAR) takes the linear AEC's float residual, the raw far of the same hop and
 * one AiaecAlignEvent per model hop: a pipeline with its own AEC passes them directly; a standalone sample links
 * front/ (libaiaec_front.a) and calls aiaec_front_preprocess(). A configuration with no registered grid or hop_in, or N
 * outside the model stream's range, is refused by aiaec_get_mem_size(), aiaec_get_graph_info() and aiaec_init(); one
 * without a graph by aiaec_get_graph_info(). The PCM (no suffix) and "_freq" families share configuration, catalog and
 * graph; both fill a StreamWork. A context is used from one thread at a time. */

#ifndef AIAEC_H
#define AIAEC_H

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

/* One block: inputs[] are the graph's signals in order, outputs[] its heads (the entries past the counts are zero);
 * the recurrent state stays in the accelerator. The views are valid until the paired postprocess; do not write the
 * inputs. Before a run, zero the accelerator's state when state_generation differs from its value at the last zeroing
 * (0 on a BYPASS block). */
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

#define AIAEC_ALIGNMENT 16u

/* The models of this library; AiaecConfig.model_id names the one a context runs. AIAEC_MODEL_ID_NONE (0) and any
 * other value are refused with AIAEC_ERR_MODEL_ID: there is no default model. */
#define AIAEC_MODEL_ID_NONE   0
#define AIAEC_MODEL_ID_E2E    1    /* end to end: the model takes the microphone and the far end (AIAEC_INPUT_MIC_FAR) */
#define AIAEC_MODEL_ID_HYBRID 10   /* the model takes a linear AEC's residual and the far end (AIAEC_INPUT_RESIDUAL_FAR) */

typedef struct AiaecConfig {
    int sr;        /* Hz */
    int fft;       /* FFT size; model_hop = fft / 2 */
    int hop_in;    /* new samples per channel per call: a positive multiple of model_hop; N = hop_in / model_hop */
    int model_id;  /* AIAEC_MODEL_ID_*; NONE is refused */
} AiaecConfig;

enum {
    AIAEC_OK = 0,
    AIAEC_ERR_NULL = -1,
    AIAEC_ERR_MODEL_ID = -2,          /* cfg->model_id is AIAEC_MODEL_ID_NONE or no model of this library */
    AIAEC_ERR_GRID = -3,              /* no catalog entry for (model, sr, fft) */
    AIAEC_ERR_IN_HOP = -4,            /* hop_in is not a positive multiple of model_hop */
    AIAEC_ERR_FRAMES_PER_CALL = -5,   /* N = hop_in / model_hop is outside the model stream's range */
    AIAEC_ERR_POOL = -6,              /* pool too small or misaligned */
    AIAEC_ERR_SEQUENCE = -7,          /* preprocess/postprocess not called in pairs */
    AIAEC_ERR_INPUT_KIND = -8,        /* AiaecInput.kind does not match the configured model (before any state write) */
    AIAEC_ERR_INPUT_SIZE = -9,        /* samples != hop_in, or (residual input) event_count != N (before any state write) */
    AIAEC_ERR_NONFINITE_INPUT = -10,  /* NaN/Inf in an input plane, or a residual PCM sample beyond AIAEC_PCM_LIMIT_BITS
                                       * (before any state write: no block is open, the generation does not move) */
    AIAEC_ERR_NO_GRAPH = -11          /* the configuration is valid but no graph is registered for it */
};

/* Largest accepted |sample| of the float PCM residual_in and far_in, as IEEE bits: 2^112, so the analysis
 * spectra (at most fft * |sample|) stay finite for every grid. Spectrum bins of the _freq family only have to be finite. */
#define AIAEC_PCM_LIMIT_BITS 0x77800000u

/* Short text for a status code, for a log line. Never NULL. */
const char *aiaec_status_text(int code);

/* The residual input's per-model-hop event from the linear AEC. An event hop is changed, or solid going false -> true
 * after an earlier hop (previous solid carried across blocks); the model restarts there and the hop's frame is the
 * residual spectrum. */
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

/* The graph a configuration runs: the file to open under the sample's model directory, the model's ID (cfg->model_id,
 * for logs), N, the input kind and the ports in order (StreamWiring; a state port's peer is its other end). The file
 * string is the library's, valid for the program's life. */
typedef struct AiaecGraphInfo {
    const char     *file;
    int             model_id;
    int             frames;
    AiaecInputKind  input_kind;
    StreamWiring    ports;
} AiaecGraphInfo;

/* One block's input, tagged by kind; samples per channel must equal cfg->hop_in. MIC_FAR: int16 mic and far.
 * RESIDUAL_FAR: full-scale float residual_in (the AEC's error hop, not via int16), far_in (raw far), events oldest
 * first with event_count == N. */
typedef struct AiaecInput {
    AiaecInputKind kind;
    int                 samples;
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

/* ---------------------------------------------------------------------------------------------
 * PCM block family: PCM in, PCM out, both analysis STFTs and the synthesis ISTFT inside.
 * ------------------------------------------------------------------------------------------- */

typedef struct AiaecCtx AiaecCtx;

/* Exact pool size for cfg: AIAEC_OK (req filled) or an AIAEC_ERR_* (req untouched). Check order: the model, the grid,
 * hop_in divisibility, N within the model stream's range. */
int aiaec_get_mem_size(const AiaecConfig *cfg, StreamMemReq *req);

/* The graph of cfg (either family), before aiaec_init(): AIAEC_OK (info filled), aiaec_get_mem_size()'s refusals in its
 * order, then AIAEC_ERR_NO_GRAPH; info is zeroed on a refusal. */
int aiaec_get_graph_info(const AiaecConfig *cfg, AiaecGraphInfo *info);

/* Constructs in caller memory (aligned to req.alignment, pool_bytes >= get_mem_size()): AIAEC_OK with
 * *ctx set, else an AIAEC_ERR_* with *ctx NULL. Same check order, then AIAEC_ERR_POOL; no file I/O. */
int aiaec_init(const AiaecConfig *cfg, void *pool, size_t pool_bytes, AiaecCtx **ctx);

/* Back to the start: state zeroed, generation advanced, an open block discarded. */
void aiaec_reset(AiaecCtx *ctx);

/* Current state generation; 0 for a NULL ctx. */
unsigned int aiaec_state_generation(const AiaecCtx *ctx);

/* One block in. AIAEC_OK: work is filled and exactly one aiaec_postprocess() must follow; a refusal (above) opens no block. */
int aiaec_preprocess(AiaecCtx *ctx, const AiaecInput *input, StreamWork *work);

/* Closes the block with its run status (read on SUBMIT only; ERR_SEQUENCE writes nothing); pcm_out gets hop_in samples.
 * A failed run or non-finite result is bypassed (MIC_FAR silence, RESIDUAL_FAR the residual spectrum); the generation
 * moves as described above, and for a non-finite result too. */
int aiaec_postprocess(AiaecCtx *ctx, int run_status, int16_t *pcm_out);

/* ---------------------------------------------------------------------------------------------
 * _freq family (AiaecFreqInput spectra in, no STFT / ISTFT): the same hop_in, catalog and StreamWork as the
 * PCM family; the enhanced spectrum comes out.
 * ------------------------------------------------------------------------------------------- */

/* Spectra: frame-major, oldest first, N frames of n_bins = fft / 2 + 1 floats per plane, real and imaginary separate, in
 * audio scale (AcStft / AcIstft defaults: int16 / 32768, sqrt-Hann, unnormalised rfft). */

/* One block's spectra, tagged by kind; frames must equal N, every plane holds frames * n_bins floats. MIC_FAR: mic, far.
 * RESIDUAL_FAR: err_* is the linear AEC's error spectrum (its analysis seam, not the raw capture), far_* the raw far;
 * event_count == N, oldest first. */
typedef struct AiaecFreqInput {
    AiaecInputKind kind;
    int                 frames;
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

/* As aiaec_get_mem_size(), for the _freq family; the pool holds no FFT, STFT / ISTFT or PCM scratch. */
int aiaec_get_mem_size_freq(const AiaecConfig *cfg, StreamMemReq *req);

/* As aiaec_init(), for the _freq family. */
int aiaec_init_freq(const AiaecConfig *cfg, void *pool, size_t pool_bytes, AiaecFreqCtx **ctx);

void aiaec_reset_freq(AiaecFreqCtx *ctx);
unsigned int aiaec_state_generation_freq(const AiaecFreqCtx *ctx);

/* As aiaec_preprocess() with frames for samples; the NONFINITE refusal covers the four planes (N * n_bins floats each). An
 * event restarts only the model: the caller's analysers and ISTFT keep running (do not reset the ISTFT), and
 * the output equals the PCM family's through the same AcStft / AcIstft. */
int aiaec_preprocess_freq(AiaecFreqCtx *ctx, const AiaecFreqInput *input, StreamWork *work);

/* As aiaec_postprocess(), writing the block's N enhanced frames to out_re / out_im (N * n_bins floats each), for the
 * block opened by aiaec_preprocess_freq(). Through an AcIstft(AC_OLA_ACCUMULATE, ispec_scale 1) they equal the PCM family's
 * pcm_out. */
int aiaec_postprocess_freq(AiaecFreqCtx *ctx, int run_status, float *out_re, float *out_im);

#ifdef __cplusplus
}
#endif

#endif /* AIAEC_H */
