/* Linear AEC front end of AIAEC_MODEL_ID_HYBRID; links the AEC library. cfg as for aiaec_init(); per block
 * aiaec_front_preprocess() takes the place of aiaec_preprocess() and aiaec_postprocess() closes the block. */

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

#ifdef __cplusplus
}
#endif

#endif /* AIAEC_FRONT_H */
