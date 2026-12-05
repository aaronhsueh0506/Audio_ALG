/* Align-ULCNet stream: two analysis AcStft (linear error, raw far), one AcIstft (AC_OLA_ACCUMULATE) and the UlcnetPrepost
 * per-frame functions; no HPF. A post-filter BEHIND a linear AEC: the inputs are its linear-error hops and the raw far,
 * never raw mic. One call is N = grid.frames_per_call hops (N in [1, 64]) and at most one job. An alignment event
 * (events[k].changed, or .solid going false -> true after an earlier hop) restarts the model only: N == 1 makes that hop a
 * BYPASS and arms ULCNET_STREAM_REPRIME_FRAMES identity hops; N > 1 resets before the event hop and bypasses it inside one
 * SUBMIT, the generation unchanged (STREAM_RUN_NOT_STARTED on it advances it). Fail-OPEN: a bypassed frame, or any of the N
 * on a failed or non-finite job, is the linear-error spectrum unchanged. Run status and state generation: stream_run.h.
 *
 *     ctx = ulcnet_stream_init(&cfg, pool, desc.bytes, &desc);   // desc from ulcnet_stream_get_mem_size()
 *     rc = ulcnet_stream_pre_process(ctx, err_in, far_in, events, &io);   // N * hop floats each, N events
 *     ai_rc = 0;
 *     if (io.action == STREAM_WORK_SUBMIT) { sync_state(io.state_generation); ai_rc = run(&io.inputs, &io.outputs); }
 *     ulcnet_stream_post_process(ctx, ai_rc, pcm_out);                    // N * hop samples */

#ifndef ULCNET_STREAM_H
#define ULCNET_STREAM_H

#include <stddef.h>
#include <stdint.h>

#include "ulcnet_process.h"   /* UlcnetGrid, UlcnetPrepostInputs/Outputs */
#include "stream_mem.h"       /* StreamPoolDesc, STREAM_ERR_CONTRACT, STREAM_ERR_RANGE */
#include "stream_run.h"       /* StreamWorkAction, STREAM_RUN_* */

#ifdef __cplusplus
extern "C" {
#endif

#define ULCNET_STREAM_LAYOUT_VERSION 7u   /* bump with build_flags_hash on any pool/carve/descriptor change */
#define ULCNET_STREAM_ALIGNMENT 16u       /* pool alignment, bytes */
/* Identity hops after an alignment boundary: only the boundary hop's frame straddles it. */
#define ULCNET_STREAM_REPRIME_FRAMES 1u

/* Alignment event of one hop, from the caller's linear AEC: changed = a new alignment generation, solid = the alignment is
 * locked. */
typedef struct UlcnetStreamEvent {
    int changed;
    int solid;
} UlcnetStreamEvent;

typedef struct UlcnetStreamConfig {
    UlcnetGrid grid;   /* ulcnet_grid_make(); frames_per_call in [1, 64] */
    /* Non-zero: a spectrum-only stream. Only the _freq entries run (the PCM entries return STREAM_ERR_CONTRACT and change
     * nothing) and the pool holds no FFT, STFT / ISTFT or PCM scratch. 0: both entry families. */
    int freq_only;
} UlcnetStreamConfig;

typedef struct UlcnetStream UlcnetStream;

/* Fills desc, the exact pool size for cfg: 0, or -1 with desc untouched on NULL or an invalid grid. */
int ulcnet_stream_get_mem_size(const UlcnetStreamConfig *cfg, StreamPoolDesc *desc);

/* Constructs in caller memory (ULCNET_STREAM_ALIGNMENT-aligned, >= desc->bytes), starts reset; no heap, no stdio. `desc` is
 * what get_mem_size gave for this cfg, passed back unchanged and compared whole. NULL on a bad config, a NULL or different
 * desc, or a misaligned or undersized pool. */
UlcnetStream *ulcnet_stream_init(const UlcnetStreamConfig *cfg, void *pool, size_t pool_bytes, const StreamPoolDesc *desc);

/* Back to the start: framing (when the stream has it) and UlcnetPrepost reset, state generation advanced, reprime
 * countdown and alignment-edge memory cleared. */
void ulcnet_stream_reset(UlcnetStream *s);

/* Generation of the recurrent state; 0 for NULL. */
unsigned int ulcnet_stream_state_generation(const UlcnetStream *s);

/* The tensor views of one open call and the generation the accelerator's state must match; valid until post_process. */
typedef struct UlcnetHopIO {
    StreamWorkAction     action;   /* SUBMIT: run the accelerator. BYPASS: no job; inputs, outputs and generation are 0 */
    UlcnetPrepostInputs  inputs;
    UlcnetPrepostOutputs outputs;
    unsigned int         state_generation;   /* zero the accelerator's state when it differs from its value at the last zeroing */
} UlcnetHopIO;

/* N hops of full-scale float err_in and far_in (N * hop samples each, oldest first) and N events: edge check, STFT,
 * pre_frame per hop, views. Returns 1 with io filled; STREAM_ERR_CONTRACT on NULL args, a freq_only stream or a pending
 * post_process; STREAM_ERR_RANGE, nothing changed, for a NaN sample or one beyond 2^112. */
int ulcnet_stream_pre_process(UlcnetStream *s, const float *err_in, const float *far_in, const UlcnetStreamEvent *events,
                              UlcnetHopIO *io);

/* Closes the call, once per pre_process; ai_rc is read only on SUBMIT: STREAM_RUN_OK commits, any other status or a
 * non-finite result bypasses (fail OPEN). Writes N full hops to pcm_out. Returns 1; STREAM_ERR_CONTRACT on NULL args, no
 * pre_process pending or a freq_only stream: pcm_out untouched, a pending call stays open. */
int ulcnet_stream_post_process(UlcnetStream *s, int ai_rc, int16_t *pcm_out);

/* Spectrum entries, for a caller with its own analysis and / or synthesis: N frames of n_bins floats per plane, frame-major,
 * oldest first, the stream's scale (unnormalised rfft of a sqrt-Hann n_fft block of full-scale float audio); they may be
 * paired with the PCM entries. */

/* As ulcnet_stream_pre_process(), for either kind of stream, with the N hops' linear-error and raw-far spectra supplied;
 * STREAM_ERR_RANGE, nothing changed, for a bin that is not finite; STREAM_ERR_CONTRACT on NULL args or a pending
 * post_process. */
int ulcnet_stream_pre_process_freq(UlcnetStream *s, const float *err_re, const float *err_im, const float *far_re,
                                   const float *far_im, const UlcnetStreamEvent *events, UlcnetHopIO *io);

/* As ulcnet_stream_post_process(), but re / im (N * n_bins floats each) receive the enhanced spectra and no ISTFT runs.
 * Returns 1, or STREAM_ERR_CONTRACT with no pre_process pending. */
int ulcnet_stream_post_process_freq(UlcnetStream *s, int ai_rc, float *re, float *im);

#ifdef __cplusplus
}
#endif

#endif /* ULCNET_STREAM_H */
