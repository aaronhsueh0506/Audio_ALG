/* Align-ULCNet PCM stream: two analysis AcStft (linear error, raw far), one AcIstft (AC_OLA_ACCUMULATE), lib/aiaec/ulcnet's
 * UlcnetPrepost per-frame functions under the call lifecycle (submit / bypass, tensor views, finish, restart), input range
 * checks and alignment reset / reprime; no HPF. A post-filter BEHIND a linear AEC: the inputs are its linear-error hops and
 * the raw far, never raw mic. One call carries grid.frames_per_call = N hops (N in [1, 64]) and at most one accelerator job:
 *
 *     rc = ulcnet_stream_pre_process(ctx, err_in, far_in, events, &io);   // N * hop floats each, N events; -1: contract error
 *     if (io.action == STREAM_WORK_SUBMIT) { device_state_sync(io.state_generation); ai_rc = run_accelerator(&io.inputs, &io.outputs); }
 *     ulcnet_stream_post_process(ctx, ai_rc, pcm_out);                     // N * hop samples
 *
 * Run status and state generation: STREAM_RUN_* in stream_run.h.
 * N == 1, alignment: events[0].changed, or .solid going false -> true after an earlier hop, restarts the model (state,
 * generation) and arms ULCNET_STREAM_REPRIME_FRAMES identity hops: that hop is BYPASS (io.action, no job). The analysis and
 * synthesis keep running: the PCM entries give the samples of the spectrum entries around an AcStft / AcIstft.
 * N > 1: events[k] is hop k's event, edge rule as above with the previous solid carried across calls; the graph resets the
 * model before an event hop and bypasses it (generation unchanged), the job is always SUBMIT. A failed or non-finite job
 * passes all N error spectra through; a NOT_STARTED job with an event hop advances the generation too (the restart the
 * graph would have applied).
 * Fail-OPEN: a bypassed frame is the linear-error spectrum unchanged; a hop whose mask, state or enhanced spectrum is not
 * finite is bypassed and advances the generation, as does a dirty status.
 * Input range: a pre_process entry refuses a spectrum bin that is NaN or Inf (PCM entry: a sample that is NaN or beyond 2^112)
 * with STREAM_ERR_RANGE before anything moves; the next call equals one that never saw it.
 *
 * A caller with its own analysis and synthesis uses the _freq entries; cfg.freq_only then keeps the FFT, STFT / ISTFT and
 * PCM scratch out of the pool. */

#ifndef ULCNET_STREAM_H
#define ULCNET_STREAM_H

#include <stddef.h>
#include <stdint.h>

#include "ulcnet_prepost.h"   /* UlcnetGrid, UlcnetPrepostInputs/Outputs */
#include "stream_mem.h"       /* StreamPoolDesc, STREAM_ERR_CONTRACT, STREAM_ERR_RANGE */
#include "stream_run.h"       /* StreamWorkAction, STREAM_RUN_* */

#ifdef __cplusplus
extern "C" {
#endif

#define ULCNET_STREAM_LAYOUT_VERSION 7u   /* bump with build_flags_hash on any pool/carve/descriptor change */
#define ULCNET_STREAM_ALIGNMENT 16u
/* Identity hops after an alignment boundary: each frame spans two hops, so only the boundary hop's frame straddles it. */
#define ULCNET_STREAM_REPRIME_FRAMES 1u

/* Alignment event of a hop from the caller's linear AEC. A 4-channel unit passes delay.changed and delay.solid of its
 * front frame; a mono lane maps AecLinearView.delay_state (changed = CHANGED, solid = not UNLOCKED). */
typedef struct UlcnetStreamEvent {
    int changed;
    int solid;
} UlcnetStreamEvent;

typedef struct UlcnetStreamConfig {
    UlcnetGrid grid;   /* ulcnet_grid_make(); frames_per_call in [1, ULCNET_MODEL_MAX_FRAMES_PER_CALL] */
    /* Non-zero: a spectrum-only stream. Only the _freq entries run (the PCM entries return STREAM_ERR_CONTRACT and change
     * nothing) and the pool holds no FFT, STFT / ISTFT or PCM scratch. 0: both entry families. */
    int freq_only;
} UlcnetStreamConfig;

typedef struct UlcnetStream UlcnetStream;

/* Exact pool size for cfg, as the descriptor init compares. -1 (desc untouched) on NULL or an invalid grid. */
int ulcnet_stream_get_mem_size(const UlcnetStreamConfig *cfg, StreamPoolDesc *desc);

/* Constructs in caller memory (ULCNET_STREAM_ALIGNMENT-aligned, >= desc->bytes), starts reset; no heap, no stdio. `desc` is
 * what get_mem_size gave for this cfg, passed back unchanged and compared whole. NULL on a bad config, a NULL or different
 * desc, or a misaligned / undersized pool. */
UlcnetStream *ulcnet_stream_init(const UlcnetStreamConfig *cfg, void *pool, size_t pool_bytes, const StreamPoolDesc *desc);

/* Back to the start: framing (when the stream has it) and UlcnetPrepost reset (generation advanced), reprime countdown
 * and the alignment-edge memory cleared. An alignment event restarts only the model. */
void ulcnet_stream_reset(UlcnetStream *s);

/* Generation of the recurrent state; 0 for NULL. */
unsigned int ulcnet_stream_state_generation(const UlcnetStream *s);

/* The tensor views of one open call and the generation the accelerator's state must match. On BYPASS (a reprime hop at
 * N == 1) inputs and outputs are zeroed and the generation is 0; valid until post_process. */
typedef struct UlcnetHopIO {
    StreamWorkAction     action;   /* SUBMIT: run the accelerator. BYPASS: no job */
    UlcnetPrepostInputs  inputs;
    UlcnetPrepostOutputs outputs;
    unsigned int         state_generation;
} UlcnetHopIO;

/* N hops of full-scale float err_in and far_in (N * hop samples each, oldest first) and their N events: alignment-edge
 * check (may restart the model), analysis hop by hop, pre_frame per frame, views. Returns 1 with io filled;
 * STREAM_ERR_CONTRACT on NULL args, a freq_only stream, or a call before the matching post_process; STREAM_ERR_RANGE for
 * an input sample out of range. */
int ulcnet_stream_pre_process(UlcnetStream *s, const float *err_in, const float *far_in, const UlcnetStreamEvent *events,
                              UlcnetHopIO *io);

/* Once per pre_process. ai_rc is read only on a SUBMIT call (STREAM_RUN_OK commits, anything else bypasses, fail OPEN).
 * pcm_out is N full hops (return 1), a bypass or alignment-event hop included (its frame is the error spectrum).
 * STREAM_ERR_CONTRACT with nothing open or NULL arguments; a freq_only stream: pcm_out untouched, call still open. */
int ulcnet_stream_post_process(UlcnetStream *s, int ai_rc, int16_t *pcm_out);

/* As ulcnet_stream_pre_process() on either kind of stream, with the N hops' linear-error and raw-far spectra supplied
 * (frame-major, N * n_bins floats per plane, the stream's scale: unnormalised rfft of a sqrt-Hann n_fft block of full-scale
 * float audio). An edge restarts only the model; the caller's analysers and ISTFT are not restarted. */
int ulcnet_stream_pre_process_freq(UlcnetStream *s, const float *err_re, const float *err_im, const float *far_re,
                                   const float *far_im, const UlcnetStreamEvent *events, UlcnetHopIO *io);

/* As ulcnet_stream_post_process(), but re / im (N * n_bins floats each) receive the enhanced spectra and no ISTFT runs. */
int ulcnet_stream_post_process_freq(UlcnetStream *s, int ai_rc, float *re, float *im);

#ifdef __cplusplus
}
#endif

#endif /* ULCNET_STREAM_H */
