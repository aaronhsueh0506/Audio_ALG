/* AINR customer interface. The library resolves N = hop_in / (fft / 2) and the graph; the accelerator and every file
 * are the caller's. One thread per context.
 *
 *     AinrConfig cfg = { sr, fft, hop_in, AINR_MODEL_ID_FULL };
 *     ainr_get_mem_size(&cfg, &req);  ainr_get_graph_info(&cfg, &gi);
 *     ...ainr_fb_file_load() the gi.n_bins x gi.n_bands filterbank tables: cfg.fb_fwd, cfg.fb_inv,
 *        cfg.n_bands = gi.n_bands;
 *     ...allocate req.bytes at req.alignment...
 *     ainr_init(&cfg, pool, req.bytes, &ctx);
 *     per block: ainr_preprocess(ctx, pcm_in, &work);         // SUBMIT: run the graph on work; BYPASS: no run
 *                ainr_postprocess(ctx, run_status, pcm_out);  // once per successful preprocess
 */

#ifndef AINR_H
#define AINR_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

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

/* AinrConfig.model_id; no default (0 is AINR_ERR_MODEL_ID). */
#define AINR_MODEL_ID_FULL    1
#define AINR_MODEL_ID_LITE    2   /* a smaller graph */
#define AINR_MODEL_ID_FULL_L0 3   /* as FULL, one model hop less latency */

typedef struct AinrConfig {
    int sr;        /* Hz */
    int fft;       /* model_hop = fft / 2 */
    int hop_in;    /* samples per call, a multiple of model_hop; N = hop_in / model_hop */
    int model_id;  /* AINR_MODEL_ID_* */
    /* The grid's filterbank tables, fb_fwd [n_bins][n_bands] and fb_inv [n_bands][n_bins], borrowed for the
     * context's life (not needed before init); n_bands must equal gi.n_bands. */
    const float *fb_fwd;
    const float *fb_inv;
    int          n_bands;
} AinrConfig;

enum {
    AINR_OK = 0,
    AINR_ERR_NULL = -1,
    AINR_ERR_MODEL_ID = -2,          /* model_id 0 or unknown */
    AINR_ERR_GRID = -3,              /* no grid for (sr, fft) */
    AINR_ERR_IN_HOP = -4,            /* hop_in not a positive multiple of model_hop */
    AINR_ERR_FRAMES_PER_CALL = -5,   /* N out of range */
    AINR_ERR_POOL = -6,              /* pool too small or misaligned */
    AINR_ERR_SEQUENCE = -7,          /* preprocess / postprocess not paired */
    AINR_ERR_NONFINITE_INPUT = -10,  /* _freq bin NaN/Inf or beyond 2^63 * sqrt(fft); NaN/Inf atten_lim */
    AINR_ERR_NO_GRAPH = -11,         /* no graph for (sr, fft, N) */
    AINR_ERR_FB_TABLES = -12         /* NULL, wrong n_bands, bad forward values, inverse not a partition of unity */
};

/* Log text for a status code; never NULL. */
const char *ainr_status_text(int code);

/* frames = N. The output trails the input by queue_frames + 1 model hops (_freq: through the caller's ISTFT). */
typedef struct AinrGraphInfo {
    int           model_id;
    int           frames;
    StreamWiring  ports;
    int           n_bins, n_bands;
    int           queue_frames;
} AinrGraphInfo;

/* ---- PCM family: int16 in and out (scaled by 1/32768, clipped) ---- */

typedef struct AinrCtx AinrCtx;

/* AINR_OK fills req; a refusal leaves it untouched. Check order: model, grid, hop_in, N range, graph. */
int ainr_get_mem_size(const AinrConfig *cfg, StreamMemReq *req);

/* Either family; reads model_id, sr, fft and hop_in only. Refuses as ainr_get_mem_size() and zeroes info. */
int ainr_get_graph_info(const AinrConfig *cfg, AinrGraphInfo *info);

/* Pool: req.alignment-aligned, >= req.bytes. Refuses as ainr_get_mem_size(), then AINR_ERR_POOL, then
 * AINR_ERR_FB_TABLES; *ctx NULL. Only invalid table values are refused after the pool is written. */
int ainr_init(const AinrConfig *cfg, void *pool, size_t pool_bytes, AinrCtx **ctx);

/* State zeroed, generation advanced, an open block dropped. */
void ainr_reset(AinrCtx *ctx);

/* Limit of |atten_lim_db| dB, 0 = off (the default). Between blocks only (else AINR_ERR_SEQUENCE); kept by reset. */
int ainr_set_atten_lim(AinrCtx *ctx, float atten_lim_db);

/* 0 for NULL. Read after init or reset with the accelerator state zeroed: the first "last zeroing" value. */
unsigned int ainr_state_generation(const AinrCtx *ctx);

/* hop_in samples. AINR_OK opens a block (BYPASS: no run, silence out) that one postprocess closes; a refusal opens
 * none. */
int ainr_preprocess(AinrCtx *ctx, const int16_t *pcm_in, StreamWork *work);

/* hop_in samples out; a run status other than 0 gives a near-identity pass-through. AINR_ERR_SEQUENCE with no open
 * block (pcm_out untouched). */
int ainr_postprocess(AinrCtx *ctx, int run_status, int16_t *pcm_out);

/* ---- _freq family: each entry as its PCM namesake, spectrum in and out ----
 * The caller owns STFT / ISTFT. Spectra at the AcStft defaults (PCM / 32768, sqrt-Hann, unnormalised rfft),
 * frame-major, oldest first, N frames of n_bins; est may equal app (one spectrum). After ainr_reset_freq(), also reset
 * the caller's analyser (ac_stft_reset()). An upstream restart at input frame f: reset the caller's synthesis just
 * before it takes output frame f + queue_frames. */

typedef struct AinrFreqCtx AinrFreqCtx;

int ainr_get_mem_size_freq(const AinrConfig *cfg, StreamMemReq *req);
int ainr_init_freq(const AinrConfig *cfg, void *pool, size_t pool_bytes, AinrFreqCtx **ctx);
void ainr_reset_freq(AinrFreqCtx *ctx);
int ainr_set_atten_lim_freq(AinrFreqCtx *ctx, float atten_lim_db);
unsigned int ainr_state_generation_freq(const AinrFreqCtx *ctx);

/* A NaN/Inf or out-of-range bin refuses the block before any frame is taken (AINR_ERR_NONFINITE_INPUT); the queued
 * frames then come out one block later. */
int ainr_preprocess_freq(AinrFreqCtx *ctx, const float *est_re, const float *est_im,
                         const float *app_re, const float *app_im, StreamWork *work);

/* N * n_bins floats per plane; a run status other than 0 gives app near-identity. */
int ainr_postprocess_freq(AinrFreqCtx *ctx, int run_status, float *out_re, float *out_im);

/* Header-only, for the sample (no library archive reads a file): the filterbank tables of one grid (gi.n_bins,
 * gi.n_bands) from their file: int32 n_bins, int32 n_bands, forward and inverse float32, both bin-major. fb_fwd gets
 * [n_bins][n_bands], fb_inv [n_bands][n_bins]. 0, or -1 on an open failure, other dimensions or size; init checks the
 * values. */
static inline int ainr_fb_file_load(const char *path, int n_bins, int n_bands, float *fb_fwd, float *fb_inv)
{
    FILE *fp;
    int32_t hdr[2];
    float chunk[64];
    size_t want, done = 0, k;
    int rc = 0;

    if (!path || !fb_fwd || !fb_inv || n_bins <= 0 || n_bands <= 0) return -1;
    want = (size_t)n_bins * (size_t)n_bands;
    fp = fopen(path, "rb");
    if (!fp) return -1;
    if (fread(hdr, sizeof(int32_t), 2, fp) != 2 || hdr[0] != (int32_t)n_bins || hdr[1] != (int32_t)n_bands ||
        fread(fb_fwd, sizeof(float), want, fp) != want)
        rc = -1;
    while (rc == 0 && done < want) {   /* the inverse is stored bin-major: transposed a chunk at a time */
        size_t n = want - done < 64u ? want - done : 64u;
        if (fread(chunk, sizeof(float), n, fp) != n) { rc = -1; break; }
        for (k = 0; k < n; ++k) {
            size_t e = done + k;
            fb_inv[(e % (size_t)n_bands) * (size_t)n_bins + e / (size_t)n_bands] = chunk[k];
        }
        done += n;
    }
    if (rc == 0 && (fgetc(fp) != EOF || ferror(fp))) rc = -1;
    fclose(fp);
    return rc;
}

#ifdef __cplusplus
}
#endif

#endif /* AINR_H */
