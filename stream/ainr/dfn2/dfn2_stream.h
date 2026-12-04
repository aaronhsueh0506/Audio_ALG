/* DeepFilterNet2 model stream: optional HPF, AcStft/AcIstft (AC_OLA_ACCUMULATE) and the dfn2_prepost per-frame functions
 * around int16 PCM or spectra, grid.frames_per_call N in [1, 64]. One call is N hops: N pre_frame, one job, validate_run,
 * N post_frame (or post_frame_identity). N == 1: a job on every hop from hop L (io.action == STREAM_WORK_SUBMIT; the first
 * mask_lookahead hops after init or reset are STREAM_WORK_BYPASS). N > 1: every call is a SUBMIT.
 *
 *     StreamPoolDesc desc;  dfn2_stream_get_mem_size(&cfg, &desc);   // cfg.erb_fwd / erb_inv: the grid's tables (ainr_erb_file.h)
 *     ctx = dfn2_stream_init(&cfg, pool, desc.bytes, &desc);
 *     while (have N hops of int16 pcm_in) {
 *         DFN2HopIO io;
 *         if (dfn2_stream_pre_process(ctx, pcm_in, &io) != 1) break;   // -1 is a contract error
 *         int ai_rc = 0;
 *         if (io.action == STREAM_WORK_SUBMIT) {
 *             device_state_sync(io.state_generation);      // zero the accelerator state when the generation changed
 *             ai_rc = run_accelerator(&io.inputs, &io.outputs);
 *         }
 *         if (dfn2_stream_post_process(ctx, ai_rc, pcm_out) != 1) break;
 *     }
 *
 * Run status and state generation: STREAM_RUN_* in stream_run.h; device_state_sync is the caller's code on accelerator
 * memory this stream never touches. A BYPASS call emits silence and ignores the status passed to post_process. The output
 * trails the input by mask_lookahead + df_lookahead hops for every N. A caller with its own analysis and synthesis uses
 * the _freq entries; cfg.freq_only then keeps the HPF, STFT/ISTFT and PCM buffers out of the pool. */

#ifndef DFN2_STREAM_H
#define DFN2_STREAM_H

#include <stddef.h>
#include <stdint.h>

#include "dfn2_prepost.h"   /* DFN2Grid, DFN2PrepostInputs/Outputs */
#include "stream_mem.h"     /* StreamPoolDesc, STREAM_ERR_CONTRACT, STREAM_ERR_RANGE */
#include "stream_run.h"     /* StreamWorkAction, STREAM_RUN_OK, STREAM_RUN_NOT_STARTED, STREAM_RUN_FAILED */

#ifdef __cplusplus
extern "C" {
#endif

#define DFN2_STREAM_LAYOUT_VERSION 9u   /* bump with build_flags_hash on any pool/carve/descriptor change */
#define DFN2_STREAM_ALIGNMENT      16u  /* the one alignment of every module (audiolib mem_align.h) */

typedef struct DFN2StreamConfig {
    DFN2Grid grid;             /* dfn2_grid_make(); frames_per_call in [1, 64] */
    float    atten_lim_db;     /* |x| dB limit, sign ignored; 0 disables, as dfn2_prepost */
    int      hpf_enable;       /* optional input high-pass, applied before analysis only */
    float    hpf_cutoff_hz;    /* > 0, read only when hpf_enable */
    /* Non-zero: a spectrum-only context. Only the _freq entries run (the PCM entries return -1) and the pool holds no
     * FFT, STFT/ISTFT or PCM buffer; hpf_enable must be 0. 0: both entry families. */
    int      freq_only;
    /* Required by init, borrowed for the stream's life; get_mem_size does not read them. erb_fwd bin-major
     * [n_bins][n_erb], erb_inv band-major [n_erb][n_bins], as ainr_erb_file.h loads them. */
    const float *erb_fwd;
    const float *erb_inv;
} DFN2StreamConfig;

typedef struct DFN2Stream DFN2Stream;

/* The pool descriptor for cfg (freq_only included): 0, or -1 (desc untouched) on NULL, an invalid grid, a non-finite
 * atten_lim_db, a bad hpf_cutoff_hz, or freq_only with hpf_enable. */
int dfn2_stream_get_mem_size(const DFN2StreamConfig *cfg, StreamPoolDesc *desc);

/* Constructs in the pool (DFN2_STREAM_ALIGNMENT-aligned, >= desc->bytes): HPF (if enabled), STFT/ISTFT and DFN2Prepost,
 * no heap; starts reset. desc is required and must equal what get_mem_size gives for cfg (another grid, model,
 * freq_only or build is refused). NULL on a refusal, a NULL or invalid erb_fwd/erb_inv (dfn2_erb_tables_valid()). */
DFN2Stream *dfn2_stream_init(const DFN2StreamConfig *cfg, void *pool, size_t pool_bytes, const StreamPoolDesc *desc);

/* Back to the start: HPF, STFT/ISTFT (when the context has them) and DFN2Prepost reset (state zeroed, generation
 * advanced); ERB tables kept. */
void dfn2_stream_reset(DFN2Stream *s);

/* Generation of the recurrent state (dfn2_prepost_state_generation()); 0 for NULL. */
unsigned int dfn2_stream_state_generation(const DFN2Stream *s);

/* Attenuation limit of |atten_lim_db| dB (sign ignored; 0 disables), between calls only; 0, or -1 on NULL, a
 * non-finite value or a call awaiting its post_process. Kept by reset. */
int dfn2_stream_set_atten_lim(DFN2Stream *s, float atten_lim_db);

/* Frames of the last post_process / post_process_freq that carry an enhanced spectrum (0..N; the rest are zero); 0 for NULL. */
int dfn2_stream_valid_frames(const DFN2Stream *s);

/* The tensor views of one open call and the generation the accelerator's state must match; valid until the paired post. */
typedef struct DFN2HopIO {
    StreamWorkAction   action;      /* SUBMIT: run the accelerator. BYPASS: no job; inputs, outputs and generation are 0 */
    DFN2PrepostInputs  inputs;
    DFN2PrepostOutputs outputs;
    unsigned int       state_generation;   /* reload the accelerator's state with quantized zero if it differs */
} DFN2HopIO;

/* N hops of PCM in (N * cfg.grid.hop samples): int16 -> float, HPF, STFT, pre_frame x N, views on a SUBMIT. 1 with *io
 * filled, STREAM_ERR_CONTRACT on NULL args, a call awaiting its post_process or a freq_only context. */
int dfn2_stream_pre_process(DFN2Stream *s, const int16_t *pcm_in, DFN2HopIO *io);

/* Closes the call, once per pre_process: on SUBMIT ai_rc 0 commits, STREAM_RUN_NOT_STARTED bypasses, any other value
 * bypasses and advances the generation (ignored on BYPASS); N hops drain to pcm_out through the ISTFT. 1, or
 * STREAM_ERR_CONTRACT without a pending pre_process or on a freq_only context. */
int dfn2_stream_post_process(DFN2Stream *s, int ai_rc, int16_t *pcm_out);

/* As dfn2_stream_pre_process() on spectra, for either kind of context: est and app are N * n_bins floats each,
 * frame-major, AUDIO scale (the stream applies dfn2_stft_scale()); est drives features and heads, app is what mask,
 * deep filter and attenuation limit act on (est == app: one spectrum). State untouched on a refusal:
 * STREAM_ERR_RANGE for a bin that is non-finite or beyond 2^63 at model scale, else STREAM_ERR_CONTRACT. */
int dfn2_stream_pre_process_freq(DFN2Stream *s, const float *est_re, const float *est_im,
                                 const float *app_re, const float *app_im, DFN2HopIO *io);

/* As dfn2_stream_post_process(), writing the N enhanced frames to re/im (N * n_bins floats each, AUDIO scale) instead of
 * an ISTFT. 1, or STREAM_ERR_CONTRACT. */
int dfn2_stream_post_process_freq(DFN2Stream *s, int ai_rc, float *re, float *im);

#ifdef __cplusplus
}
#endif

#endif /* DFN2_STREAM_H */
