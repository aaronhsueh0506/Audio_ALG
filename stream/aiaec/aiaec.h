/* AIAEC customer interface. The library resolves N = hop_in / (fft / 2) and the graph; the accelerator and every file
 * are the caller's. The output trails the input by one model hop (fft / 2 samples). One thread per context.
 *
 *     AiaecConfig cfg = { sr, fft, hop_in, AIAEC_MODEL_ID_E2E };
 *     aiaec_get_mem_size(&cfg, &req);  aiaec_get_graph_info(&cfg, &gi);   // allocate req.bytes at req.alignment
 *     aiaec_init(&cfg, pool, req.bytes, &ctx);
 *     per block: aiaec_preprocess(ctx, &in, &work);              // SUBMIT: run the graph on work; BYPASS: no run
 *                aiaec_postprocess(ctx, run_status, pcm_out);    // once per successful preprocess
 */

#ifndef AIAEC_H
#define AIAEC_H

#include <stddef.h>
#include <stdint.h>

/* Shared run contract: the same guarded block is in every AI product header. */
#ifndef STREAM_COMMON_RUN_H
#define STREAM_COMMON_RUN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Largest counts of any graph: signals and heads of a block, then whole port lists (states included). */
#define STREAM_WORK_MAX_INPUTS  5
#define STREAM_WORK_MAX_OUTPUTS 3
#define STREAM_MAX_IN_PORTS     18
#define STREAM_MAX_OUT_PORTS    17

typedef struct StreamMemReq {
    uint64_t bytes;
    uint32_t alignment;
} StreamMemReq;

/* One graph port, [b][c][h][w] with leading 1s for a lower rank. peer: a state's index at the other end, else -1. */
typedef struct StreamPortShape {
    unsigned int b, c, h, w;
    size_t       elements;
    int          peer;
} StreamPortShape;

/* Inputs: signals, then states; outputs: heads, then states. State k is input signal_in_count + k and output
 * head_out_count + k, one shape at both ends. */
typedef struct StreamWiring {
    int             signal_in_count;
    int             head_out_count;
    int             input_count;
    int             output_count;
    StreamPortShape inputs[STREAM_MAX_IN_PORTS];
    StreamPortShape outputs[STREAM_MAX_OUT_PORTS];
} StreamWiring;

/* Row-major float32 view, [b][c][h][w], w innermost. */
typedef struct StreamTensorIn {
    const float *data;
    size_t elements;
    unsigned int w, h, c, b;
} StreamTensorIn;

/* Written by the accelerator. Preprocess NaN-fills it, so an unwritten element is caught as non-finite. */
typedef struct StreamTensorOut {
    float *data;
    size_t elements;
    unsigned int w, h, c, b;
} StreamTensorOut;

typedef enum StreamWorkAction {
    STREAM_WORK_BYPASS = 0,   /* no run; postprocess still follows */
    STREAM_WORK_SUBMIT = 1    /* run the graph once */
} StreamWorkAction;

/* One block: the graph's signals and heads in port order; the states stay in the accelerator. The views are valid
 * until the paired postprocess. state_generation is 0 on BYPASS. */
typedef struct StreamWork {
    StreamWorkAction action;
    StreamTensorIn   inputs[STREAM_WORK_MAX_INPUTS];
    int              input_count;
    StreamTensorOut  outputs[STREAM_WORK_MAX_OUTPUTS];
    int              output_count;
    unsigned int     state_generation;
} StreamWork;

/* Run status for postprocess, ignored on BYPASS: OK = every head written; NOT_STARTED = state untouched; else the state
 * may be dirty. Before a run, zero the accelerator state (all-zero bytes) when state_generation differs from its value
 * at the last zeroing. */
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

/* AiaecConfig.model_id; no default (0 is AIAEC_ERR_MODEL_ID). */
#define AIAEC_MODEL_ID_E2E    1    /* mic and far (AIAEC_INPUT_MIC_FAR) */
#define AIAEC_MODEL_ID_HYBRID 10   /* a linear AEC's residual and far (AIAEC_INPUT_RESIDUAL_FAR; aiaec_front_*) */

typedef struct AiaecConfig {
    int sr;        /* Hz */
    int fft;       /* model_hop = fft / 2 */
    int hop_in;    /* samples per channel per call, a multiple of model_hop; N = hop_in / model_hop */
    int model_id;  /* AIAEC_MODEL_ID_* */
} AiaecConfig;

enum {
    AIAEC_OK = 0,
    AIAEC_ERR_NULL = -1,
    AIAEC_ERR_MODEL_ID = -2,          /* model_id 0 or unknown */
    AIAEC_ERR_GRID = -3,              /* no grid for (sr, fft) */
    AIAEC_ERR_IN_HOP = -4,            /* hop_in not a positive multiple of model_hop */
    AIAEC_ERR_FRAMES_PER_CALL = -5,   /* N out of range */
    AIAEC_ERR_POOL = -6,              /* pool too small or misaligned */
    AIAEC_ERR_SEQUENCE = -7,          /* preprocess / postprocess not paired */
    AIAEC_ERR_INPUT_KIND = -8,        /* input kind not the model's */
    AIAEC_ERR_INPUT_SIZE = -9,        /* samples != hop_in, or event_count != N */
    AIAEC_ERR_NONFINITE_INPUT = -10,  /* NaN/Inf in a _freq plane, or a float input sample beyond 2^112 */
    AIAEC_ERR_NO_GRAPH = -11          /* no graph for (sr, fft, N) */
};

/* Log text for a status code; never NULL. */
const char *aiaec_status_text(int code);

/* Per-hop alignment state of the linear AEC. A hop restarts the model if changed, or if solid after a hop that was
 * not (across blocks; the hop before the first after init or reset counts as solid). That hop outputs the residual. */
typedef struct AiaecAlignEvent {
    int changed;
    int solid;
} AiaecAlignEvent;

/* Must equal gi.input_kind. */
typedef enum AiaecInputKind {
    AIAEC_INPUT_MIC_FAR      = 1,
    AIAEC_INPUT_RESIDUAL_FAR = 2
} AiaecInputKind;

/* frames = N. */
typedef struct AiaecGraphInfo {
    int             model_id;
    int             frames;
    StreamWiring    ports;
    AiaecInputKind  input_kind;
} AiaecGraphInfo;

/* samples = hop_in per channel. RESIDUAL_FAR: the linear AEC's full-scale float error (not via int16), the raw far and
 * N events, oldest first; aiaec_front_preprocess() builds it internally, a caller with its own linear AEC fills
 * it for aiaec_preprocess(). */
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

/* ---- PCM family ---- */

typedef struct AiaecCtx AiaecCtx;

/* AIAEC_OK fills req; a refusal leaves it untouched. Check order: model, grid, hop_in, N range, graph. */
int aiaec_get_mem_size(const AiaecConfig *cfg, StreamMemReq *req);

/* Either family. Refuses as aiaec_get_mem_size() and zeroes info. */
int aiaec_get_graph_info(const AiaecConfig *cfg, AiaecGraphInfo *info);

/* Pool: req.alignment-aligned, >= req.bytes. Refuses as aiaec_get_mem_size(), then AIAEC_ERR_POOL; *ctx NULL. */
int aiaec_init(const AiaecConfig *cfg, void *pool, size_t pool_bytes, AiaecCtx **ctx);

/* State zeroed, generation advanced, an open block dropped. */
void aiaec_reset(AiaecCtx *ctx);

/* 0 for NULL. Read after init or reset with the accelerator state zeroed: the first "last zeroing" value. */
unsigned int aiaec_state_generation(const AiaecCtx *ctx);

/* AIAEC_OK opens a block that one postprocess closes. A refusal changes no state; check order: NULL / SEQUENCE,
 * INPUT_KIND, INPUT_SIZE, NULL input, NONFINITE_INPUT. */
int aiaec_preprocess(AiaecCtx *ctx, const AiaecInput *input, StreamWork *work);

/* hop_in samples out. A failed run or a non-finite head gives a zero spectrum (MIC_FAR) or the residual spectrum.
 * AIAEC_ERR_SEQUENCE with no open block writes nothing. */
int aiaec_postprocess(AiaecCtx *ctx, int run_status, int16_t *pcm_out);

/* ---- Linear AEC front end of AIAEC_MODEL_ID_HYBRID, in libaiaec_front.a, which links the AEC library ----
 * A caller of the end-to-end model links neither. cfg as for aiaec_init(); per block aiaec_front_preprocess() takes the
 * place of aiaec_preprocess() and aiaec_postprocess() closes the block. */

#define AIAEC_FRONT_ALIGNMENT 16u

enum {
    AIAEC_FRONT_ERR_AEC = -202   /* the AEC library refused the config or a hop */
};

typedef struct AiaecFront AiaecFront;

/* AIAEC_OK fills req; a refusal leaves it untouched: NULL, MODEL_ID, INPUT_KIND (a model without residual input),
 * GRID, IN_HOP, or AIAEC_FRONT_ERR_AEC (the AEC refused). */
int aiaec_front_get_mem_size(const AiaecConfig *cfg, StreamMemReq *req);

/* Pool: AIAEC_FRONT_ALIGNMENT-aligned, >= req.bytes. Refuses as get_mem_size, then AIAEC_ERR_POOL; *out NULL. */
int aiaec_front_init(const AiaecConfig *cfg, void *pool, size_t pool_bytes, AiaecFront **out);

/* hop_in int16 samples each, ctx from the same cfg: the linear AEC, then aiaec_preprocess() and its returns. A
 * refusal zeroes work; NULL or ctx-check refusals touch neither the AEC nor ctx. AIAEC_FRONT_ERR_AEC resets the AEC.
 * A non-finite residual is refused after the AEC ran: reset the front and ctx. */
int aiaec_front_preprocess(AiaecFront *f, AiaecCtx *ctx, const int16_t *mic, const int16_t *far, StreamWork *work);

/* The AEC back to its initial state; ctx untouched. */
void aiaec_front_reset(AiaecFront *f);

/* As aiaec_status_text(), plus AIAEC_FRONT_ERR_*. Never NULL. */
const char *aiaec_front_status_text(int code);

/* ---- _freq family: each entry as its PCM namesake, spectrum in and out ----
 * The caller owns STFT / ISTFT. Spectra at the AcStft defaults (PCM / 32768, sqrt-Hann, unnormalised rfft),
 * frame-major, oldest first, N frames of fft / 2 + 1 bins per plane. */

/* frames = N. RESIDUAL_FAR: the linear AEC's error spectrum, the raw far and N events, oldest first. */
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

int aiaec_get_mem_size_freq(const AiaecConfig *cfg, StreamMemReq *req);
int aiaec_init_freq(const AiaecConfig *cfg, void *pool, size_t pool_bytes, AiaecFreqCtx **ctx);
void aiaec_reset_freq(AiaecFreqCtx *ctx);
unsigned int aiaec_state_generation_freq(const AiaecFreqCtx *ctx);

/* An event restarts only the model: keep the caller's STFT / ISTFT running. */
int aiaec_preprocess_freq(AiaecFreqCtx *ctx, const AiaecFreqInput *input, StreamWork *work);

/* Through an AcIstft at its defaults (AC_OLA_ACCUMULATE, ispec_scale 1) the output equals the PCM family's. */
int aiaec_postprocess_freq(AiaecFreqCtx *ctx, int run_status, float *out_re, float *out_im);

#ifdef __cplusplus
}
#endif

#endif /* AIAEC_H */
