/* DeepVQE-S stream: two analysis AcStft (mic, far), one AcIstft (AC_OLA_ACCUMULATE) and the DeepVqePrepost per-frame
 * functions. One call is N = grid.frames_per_call hops (N in [1, 64]) and always one job (action SUBMIT): N pre_frame,
 * the job, validate_run, N post_frame. A call's output is its own N hops: nothing is queued across calls, there is no
 * start-up case, and the PCM delay is one hop of framing whatever N. Run status and state generation: stream_run.h; each
 * generation advance also empties the CCM ring. Any status but 0 fails CLOSED: the call's spectra are zero, but the
 * overlap-add still carries the previous hop, so pcm_out is not fully zero except on the first bypass.
 *
 *     ctx = deepvqe_stream_init(&cfg, pool, desc.bytes, &desc);   // desc from deepvqe_stream_get_mem_size()
 *     rc = deepvqe_stream_pre_process(ctx, mic_in, far_in, &io);   // N * hop int16 each
 *     sync_state(io.state_generation);  ai_rc = run(&io.inputs, &io.outputs);
 *     deepvqe_stream_post_process(ctx, ai_rc, pcm_out);             // N * hop samples */

#ifndef DEEPVQE_STREAM_H
#define DEEPVQE_STREAM_H

#include <stddef.h>
#include <stdint.h>

#include "deepvqe_process.h"   /* DeepVqeGrid, DeepVqePrepostInputs/Outputs, DeepVqeStateId */
#include "stream_mem.h"        /* StreamPoolDesc, STREAM_ERR_CONTRACT, STREAM_ERR_RANGE */
#include "stream_run.h"        /* StreamWorkAction, STREAM_RUN_* */

#ifdef __cplusplus
extern "C" {
#endif

#define DEEPVQE_STREAM_LAYOUT_VERSION 7u   /* bump with build_flags_hash on any pool/carve/descriptor change */
#define DEEPVQE_STREAM_ALIGNMENT 16u       /* pool alignment, bytes */

typedef struct DeepVqeStreamConfig {
    DeepVqeGrid grid;   /* deepvqe_grid_make(); frames_per_call in [1, 64] */
    /* Non-zero: a spectrum-only stream. Only the _freq entries run (the PCM entries return STREAM_ERR_CONTRACT and change
     * nothing) and the pool holds no FFT, STFT / ISTFT or PCM scratch. 0: both entry families. */
    int freq_only;
} DeepVqeStreamConfig;

typedef struct DeepVqeStream DeepVqeStream;

/* Fills desc, the exact pool size for cfg: 0, or -1 with desc untouched on NULL or an invalid grid. */
int deepvqe_stream_get_mem_size(const DeepVqeStreamConfig *cfg, StreamPoolDesc *desc);

/* Constructs in caller memory (DEEPVQE_STREAM_ALIGNMENT-aligned, >= desc->bytes), starts reset; no heap, no stdio. `desc`
 * is what get_mem_size gave for this cfg, passed back unchanged and compared whole. NULL on a bad config, a NULL or
 * different desc, or a misaligned or undersized pool. */
DeepVqeStream *deepvqe_stream_init(const DeepVqeStreamConfig *cfg, void *pool, size_t pool_bytes,
                                   const StreamPoolDesc *desc);

/* Back to the start: framing (when the stream has it) and DeepVqePrepost reset, state generation advanced, CCM ring
 * cleared. */
void deepvqe_stream_reset(DeepVqeStream *s);

/* Generation of the recurrent state; 0 for NULL. */
unsigned int deepvqe_stream_state_generation(const DeepVqeStream *s);

/* The tensor views of one open call and the generation the accelerator's state must match; valid until post_process. */
typedef struct DeepVqeHopIO {
    StreamWorkAction      action;   /* always STREAM_WORK_SUBMIT */
    DeepVqePrepostInputs  inputs;
    DeepVqePrepostOutputs outputs;
    unsigned int          state_generation;   /* zero the accelerator's state when it differs from its value at the last zeroing */
} DeepVqeHopIO;

/* N hops of PCM in (mic_in, far_in: N * hop samples each, oldest first, no HPF): STFT, pre_frame per hop, views. Returns 1
 * with io filled; STREAM_ERR_CONTRACT on NULL args, a freq_only stream or a call awaiting its post_process. */
int deepvqe_stream_pre_process(DeepVqeStream *s, const int16_t *mic_in, const int16_t *far_in, DeepVqeHopIO *io);

/* Closes the call, once per pre_process: ai_rc 0 commits, anything else fails closed; writes N hops to pcm_out. Returns 1;
 * STREAM_ERR_CONTRACT on NULL args, no pre_process pending or a freq_only stream: pcm_out untouched, a pending call stays
 * open. */
int deepvqe_stream_post_process(DeepVqeStream *s, int ai_rc, int16_t *pcm_out);

/* Spectrum entries, for a caller with its own analysis and / or synthesis: N frames of n_bins floats per plane, frame-major,
 * oldest first, the stream's scale (unnormalised rfft of a sqrt-Hann n_fft block of full-scale float audio); they may be
 * paired with the PCM entries. */

/* As deepvqe_stream_pre_process(), for either kind of stream, with the N hops' mic and far spectra supplied (the analysis
 * STFTs are not touched). STREAM_ERR_RANGE, nothing changed, for a bin that is not finite; STREAM_ERR_CONTRACT on NULL
 * args or a pending post_process. */
int deepvqe_stream_pre_process_freq(DeepVqeStream *s, const float *mic_re, const float *mic_im,
                                    const float *far_re, const float *far_im, DeepVqeHopIO *io);

/* As deepvqe_stream_post_process(), but re / im (N * n_bins floats each) receive the enhanced spectra and no ISTFT runs.
 * Returns 1, or STREAM_ERR_CONTRACT with no pre_process pending. */
int deepvqe_stream_post_process_freq(DeepVqeStream *s, int ai_rc, float *re, float *im);

#ifdef __cplusplus
}
#endif

#endif /* DEEPVQE_STREAM_H */
