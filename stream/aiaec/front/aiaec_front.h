/* Front end of the residual-input model (AIAEC_MODEL_ID_HYBRID): the linear AEC that turns the microphone and far end
 * into what aiaec_preprocess() takes (the AEC's full-scale float residual, the raw far of the same hop, one alignment
 * event per model hop). A pipeline with its own linear AEC passes those to aiaec_preprocess() directly. Own unit,
 * libaiaec_front.a: it links the AEC library and libaiaec.a. A standalone sample sets the same {sr, fft, hop_in,
 * AIAEC_MODEL_ID_HYBRID} as for aiaec_init() and nothing else.
 *
 *     AiaecConfig cfg = { sr, fft, hop_in, AIAEC_MODEL_ID_HYBRID };
 *     aiaec_front_get_mem_size(&cfg, &req);                         // pool: req.alignment, req.bytes
 *     aiaec_front_init(&cfg, pool, req.bytes, &f);                  // no file, no SDK
 *     per block: aiaec_front_preprocess(f, ctx, mic, far, &work);   // the linear AEC, then aiaec_preprocess()
 *                ...SUBMIT: the sample's accelerator run; BYPASS: none...
 *                aiaec_postprocess(ctx, run_status, pcm_out);       // exactly once per successful preprocess
 */

#ifndef AIAEC_FRONT_H
#define AIAEC_FRONT_H

#include <stddef.h>
#include <stdint.h>

#include "aiaec.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AIAEC_FRONT_ALIGNMENT 16u

enum {
    AIAEC_FRONT_ERR_AEC = -202   /* the AEC library refused the resolved configuration, or a hop of the block */
};

typedef struct AiaecFront AiaecFront;

/* Pool size for cfg: AIAEC_OK (req filled) or an AIAEC_ERR_* (req untouched): AIAEC_ERR_NULL, _MODEL_ID (0 or unknown),
 * _INPUT_KIND (a model that takes no residual), _GRID, _IN_HOP, or AIAEC_FRONT_ERR_AEC. */
int aiaec_front_get_mem_size(const AiaecConfig *cfg, StreamMemReq *req);

/* Constructs in the pool (AIAEC_FRONT_ALIGNMENT-aligned, pool_bytes >= get_mem_size()): AIAEC_OK with *out set, else a
 * status of get_mem_size() or AIAEC_ERR_POOL with *out NULL. */
int aiaec_front_init(const AiaecConfig *cfg, void *pool, size_t pool_bytes, AiaecFront **out);

/* One block, mic and far int16 of cfg.hop_in samples: the linear AEC, then aiaec_preprocess() (same returns; ctx: same
 * config, no block open). Success owes one postprocess, a refusal zeroes work and owes none. NULL / precheck refusal:
 * AEC and ctx untouched; _ERR_AEC: AEC reset; non-finite residual: refused after the AEC ran, reset front and ctx. */
int aiaec_front_preprocess(AiaecFront *f, AiaecCtx *ctx, const int16_t *mic, const int16_t *far, StreamWork *work);

/* Back to the initial AEC state. The block context is not touched. */
void aiaec_front_reset(AiaecFront *f);

/* Short text for any status the front or the block entry returns (AIAEC_FRONT_ERR_* here, the rest as
 * aiaec_status_text()). Never NULL. */
const char *aiaec_front_status_text(int code);

#ifdef __cplusplus
}
#endif

#endif /* AIAEC_FRONT_H */
