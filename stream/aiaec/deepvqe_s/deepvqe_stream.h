/* DeepVQE-S PCM stream: two analysis AcStft (mic, far) and one AcIstft (AC_OLA_ACCUMULATE) around lib/aiaec/deepvqe_s's
 * DeepVqePrepost per-frame functions; the stream sequences them. One call carries grid.frames_per_call = N frames, N in
 * [1, 64], and one accelerator job:
 *
 *     rc = deepvqe_stream_pre_process(ctx, mic_in, far_in, &io);   // N * hop int16 each; -1: contract error
 *     device_state_sync(io.state_generation); ai_rc = run_accelerator(&io.inputs, &io.outputs);
 *     deepvqe_stream_post_process(ctx, ai_rc, pcm_out);             // N * hop samples
 *
 * pre analyses the N hops, runs pre_frame on each and publishes the views (action is always SUBMIT); post closes the call
 * (ai_rc 0 commits, otherwise it fails closed) and synthesises its N frames: a call's output is its own N frames, nothing
 * is queued across calls, and there is no start-up case. The PCM delay is one hop of framing whatever N.
 *
 * Run status (stream_run.h): 0 = every head written; STREAM_RUN_NOT_STARTED = the device state was not touched; any other
 * value = it may be dirty. The library advances the state generation whenever the device state may no longer be the one to
 * continue from (reset, refused commit, a dirty status); each advance also empties the CCM ring. Before a run, zero the
 * accelerator's state when io.state_generation differs from the value at the last zeroing; it is written every call, also
 * with the optional registered state.
 * A status other than 0 fails CLOSED: the batch's spectra are zero, but the overlap-add still carries the previous hop, so
 * pcm_out is not fully zero except on the first bypass. */

#ifndef DEEPVQE_STREAM_H
#define DEEPVQE_STREAM_H

#include <stddef.h>
#include <stdint.h>

#include "deepvqe_prepost.h"   /* DeepVqeGrid, DeepVqePrepostInputs/Outputs, DeepVqeStateId */
#include "stream_mem.h"        /* StreamPoolDesc, STREAM_ERR_CONTRACT, STREAM_ERR_RANGE */
#include "stream_run.h"        /* StreamWorkAction, STREAM_RUN_* */

#ifdef __cplusplus
extern "C" {
#endif

#define DEEPVQE_STREAM_LAYOUT_VERSION 7u   /* bump with build_flags_hash on any pool/carve/descriptor change */
#define DEEPVQE_STREAM_ALIGNMENT 16u

typedef struct DeepVqeStreamConfig {
    DeepVqeGrid grid;   /* deepvqe_grid_make(); frames_per_call in [1, 64] */
    /* Non-zero: a spectrum-only stream. Only the _freq entries run (the PCM entries return STREAM_ERR_CONTRACT and change
     * nothing) and the pool holds no FFT, STFT / ISTFT or PCM scratch. 0: both entry families. */
    int freq_only;
    /* Optional borrowed state registration by DeepVqeStateId (see deepvqe_prepost.h): every pointer non-NULL with a
     * nonzero count, or all NULL / 0 (the accelerator owns its state). Not in the pool size; the mode is in the hash. */
    float  *state[DEEPVQE_STATE_COUNT];
    size_t  state_elements[DEEPVQE_STATE_COUNT];
} DeepVqeStreamConfig;

typedef struct DeepVqeStream DeepVqeStream;

/* Exact pool size for cfg, as the descriptor init compares. -1 (desc untouched) on NULL, an invalid grid, or a partial
 * state registration. */
int deepvqe_stream_get_mem_size(const DeepVqeStreamConfig *cfg, StreamPoolDesc *desc);

/* Constructs in caller memory (DEEPVQE_STREAM_ALIGNMENT-aligned, >= desc->bytes), starts reset; no heap, no stdio. `desc`
 * is what get_mem_size gave for this cfg, passed back unchanged and compared whole. NULL on a bad config, a NULL or
 * different desc, or a misaligned / undersized pool. */
DeepVqeStream *deepvqe_stream_init(const DeepVqeStreamConfig *cfg, void *pool, size_t pool_bytes,
                                   const StreamPoolDesc *desc);

/* Back to the start: framing (when the stream has it) and DeepVqePrepost reset (registered state zeroed, generation
 * advanced, CCM ring cleared). */
void deepvqe_stream_reset(DeepVqeStream *s);

/* Generation of the recurrent state; 0 for NULL. */
unsigned int deepvqe_stream_state_generation(const DeepVqeStream *s);

/* The tensor views of one open call and the generation the accelerator's state must match; valid until post_process. */
typedef struct DeepVqeHopIO {
    StreamWorkAction      action;   /* always STREAM_WORK_SUBMIT */
    DeepVqePrepostInputs  inputs;
    DeepVqePrepostOutputs outputs;
    unsigned int          state_generation;
} DeepVqeHopIO;

/* N hops in (mic_in, far_in: N * hop samples each, oldest first, no HPF): analysis, pre_frame per frame, views.
 * Returns 1 with io filled, STREAM_ERR_CONTRACT on NULL args, a freq_only stream, or a call before the matching
 * post_process. */
int deepvqe_stream_pre_process(DeepVqeStream *s, const int16_t *mic_in, const int16_t *far_in, DeepVqeHopIO *io);

/* Closes the call (ai_rc 0 commits, else it fails closed), writes its N frames, oldest first, to pcm_out (N * hop
 * samples). Returns 1; STREAM_ERR_CONTRACT, pcm_out untouched, with no pre_process pending or on a freq_only stream. */
int deepvqe_stream_post_process(DeepVqeStream *s, int ai_rc, int16_t *pcm_out);

/* Spectrum-domain entries, for a caller that keeps analysis and / or synthesis outside: the stream's own scale (unnormalised
 * rfft of a sqrt-Hann n_fft block of full-scale float audio), N frames of n_bins floats per plane, frame-major, oldest
 * first; the same conventions as the PCM pair, which may be paired with them. cfg.freq_only keeps the FFT, STFT / ISTFT
 * and PCM scratch out. */

/* As deepvqe_stream_pre_process(), with the N frames' mic and far spectra supplied (the analysis STFTs are not touched).
 * STREAM_ERR_RANGE, nothing changed, when a bin of the four planes is not finite. */
int deepvqe_stream_pre_process_freq(DeepVqeStream *s, const float *mic_re, const float *mic_im,
                                    const float *far_re, const float *far_im, DeepVqeHopIO *io);

/* As deepvqe_stream_post_process(), but re / im (N * n_bins floats each) receive the enhanced spectra and no ISTFT runs. */
int deepvqe_stream_post_process_freq(DeepVqeStream *s, int ai_rc, float *re, float *im);

#ifdef __cplusplus
}
#endif

#endif /* DEEPVQE_STREAM_H */
