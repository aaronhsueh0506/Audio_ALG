/* DFN2 stream: optional HPF, AcStft / AcIstft (AC_OLA_ACCUMULATE) and the dfn2_prepost per-frame functions around int16
 * PCM or spectra. One call is N = grid.frames_per_call hops (N in [1, 64]): N pre_frame, one job, validate_run, N
 * post_frame. N == 1: a job on every hop from hop mask_lookahead (action SUBMIT); the first mask_lookahead hops after init
 * or reset are BYPASS and emit silence. N > 1: every call is a SUBMIT. The output trails the input by mask_lookahead +
 * df_lookahead hops for every N. Run status and state generation: stream_run.h.
 *
 *     ctx = dfn2_stream_init(&cfg, pool, desc.bytes, &desc);   // desc from dfn2_stream_get_mem_size()
 *     while (have N hops of int16 pcm_in) {
 *         if (dfn2_stream_pre_process(ctx, pcm_in, &io) != 1) break;
 *         ai_rc = 0;
 *         if (io.action == STREAM_WORK_SUBMIT) { sync_state(io.state_generation); ai_rc = run(&io.inputs, &io.outputs); }
 *         if (dfn2_stream_post_process(ctx, ai_rc, pcm_out) != 1) break;
 *     } */

#ifndef DFN2_STREAM_H
#define DFN2_STREAM_H

#include <stddef.h>
#include <stdint.h>

#include "dfn2_process.h"   /* DFN2Grid, DFN2PrepostInputs/Outputs */
#include "stream_mem.h"     /* StreamPoolDesc, STREAM_ERR_CONTRACT, STREAM_ERR_RANGE */
#include "stream_run.h"     /* StreamWorkAction, STREAM_RUN_* */

#ifdef __cplusplus
extern "C" {
#endif

#define DFN2_STREAM_LAYOUT_VERSION 9u   /* bump with build_flags_hash on any pool/carve/descriptor change */
#define DFN2_STREAM_ALIGNMENT 16u       /* pool alignment, bytes */

typedef struct DFN2StreamConfig {
    DFN2Grid grid;             /* dfn2_grid_make(); frames_per_call in [1, 64] */
    float    atten_lim_db;     /* |x| dB limit, sign ignored; 0 disables */
    int      hpf_enable;       /* input high-pass, applied before the analysis only */
    float    hpf_cutoff_hz;    /* > 0, read only when hpf_enable */
    /* Non-zero: a spectrum-only stream. Only the _freq entries run (the PCM entries return STREAM_ERR_CONTRACT and change
     * nothing) and the pool holds no HPF, FFT, STFT / ISTFT or PCM scratch; hpf_enable must be 0. 0: both entry families. */
    int      freq_only;
    /* Required by init (get_mem_size ignores them), borrowed for the stream's life: erb_fwd bin-major [n_bins][n_erb],
     * erb_inv band-major [n_erb][n_bins], as ainr_erb_file_load() loads them. */
    const float *erb_fwd;
    const float *erb_inv;
} DFN2StreamConfig;

typedef struct DFN2Stream DFN2Stream;

/* Fills desc, the exact pool size for cfg: 0, or -1 with desc untouched on NULL or an invalid cfg (grid, non-finite
 * atten_lim_db, bad hpf_cutoff_hz, freq_only with hpf_enable). */
int dfn2_stream_get_mem_size(const DFN2StreamConfig *cfg, StreamPoolDesc *desc);

/* Constructs in caller memory (DFN2_STREAM_ALIGNMENT-aligned, >= desc->bytes), starts reset; no heap, no stdio. `desc` is
 * what get_mem_size gave for this cfg, passed back unchanged and compared whole. NULL on a bad config, a NULL or different
 * desc, a misaligned or undersized pool, or a NULL or invalid erb_fwd / erb_inv (dfn2_erb_tables_valid()). */
DFN2Stream *dfn2_stream_init(const DFN2StreamConfig *cfg, void *pool, size_t pool_bytes, const StreamPoolDesc *desc);

/* Back to the start: HPF, framing (when the stream has it) and DFN2Prepost reset, state generation advanced; the ERB
 * tables and atten_lim_db are kept. */
void dfn2_stream_reset(DFN2Stream *s);

/* Generation of the recurrent state; 0 for NULL. */
unsigned int dfn2_stream_state_generation(const DFN2Stream *s);

/* Sets the attenuation limit to |atten_lim_db| dB (0 disables), between calls only: 0, or -1 on NULL, a non-finite value
 * or a call awaiting its post_process. */
int dfn2_stream_set_atten_lim(DFN2Stream *s, float atten_lim_db);

/* Frames of the last post_process / post_process_freq with an enhanced spectrum (0..N; the rest are zero); 0 for NULL. */
int dfn2_stream_valid_frames(const DFN2Stream *s);

/* The tensor views of one open call and the generation the accelerator's state must match; valid until post_process. */
typedef struct DFN2HopIO {
    StreamWorkAction   action;      /* SUBMIT: run the accelerator. BYPASS: no job; inputs, outputs and generation are 0 */
    DFN2PrepostInputs  inputs;
    DFN2PrepostOutputs outputs;
    unsigned int       state_generation;   /* zero the accelerator's state when it differs from its value at the last zeroing */
} DFN2HopIO;

/* N hops of PCM in (N * hop samples, oldest first): HPF, STFT, pre_frame per hop, views on a SUBMIT. Returns 1 with io
 * filled; STREAM_ERR_CONTRACT on NULL args, a freq_only stream or a call awaiting its post_process. */
int dfn2_stream_pre_process(DFN2Stream *s, const int16_t *pcm_in, DFN2HopIO *io);

/* Closes the call, once per pre_process: on SUBMIT ai_rc 0 commits, STREAM_RUN_NOT_STARTED bypasses, any other value
 * bypasses and advances the generation (ai_rc ignored on BYPASS); writes N hops to pcm_out. Returns 1; STREAM_ERR_CONTRACT
 * on NULL args, no pre_process pending or a freq_only stream: pcm_out untouched, a pending call stays open. */
int dfn2_stream_post_process(DFN2Stream *s, int ai_rc, int16_t *pcm_out);

/* Spectrum entries, for a caller with its own analysis and / or synthesis: N frames of n_bins floats per plane, frame-major,
 * oldest first, AUDIO scale (the stream applies dfn2_stft_scale()); they may be paired with the PCM entries. */

/* As dfn2_stream_pre_process(), for either kind of stream, on spectra: est drives the features and heads, app is what
 * mask, deep filter and attenuation limit act on (est == app: one spectrum). STREAM_ERR_RANGE, nothing changed, for a bin
 * that is non-finite or beyond 2^63 at model scale; STREAM_ERR_CONTRACT on NULL args or a pending post_process. */
int dfn2_stream_pre_process_freq(DFN2Stream *s, const float *est_re, const float *est_im,
                                 const float *app_re, const float *app_im, DFN2HopIO *io);

/* As dfn2_stream_post_process(), but re / im (N * n_bins floats each) receive the enhanced spectra and no ISTFT runs.
 * Returns 1, or STREAM_ERR_CONTRACT with no pre_process pending. */
int dfn2_stream_post_process_freq(DFN2Stream *s, int ai_rc, float *re, float *im);

#ifdef __cplusplus
}
#endif

#endif /* DFN2_STREAM_H */
