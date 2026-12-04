/* Test fixture of the front tests: a block context and a front over one Align-ULCNet config, each on a pool of exactly its
 * size. Header-only; not part of the library. */

#ifndef AIAEC_FRONT_TEST_FIXTURE_H
#define AIAEC_FRONT_TEST_FIXTURE_H

#include <stdlib.h>
#include <string.h>

#include "aiaec.h"
#include "aiaec_front.h"
#include "stream_test.h"

typedef struct FrontPair {
    AiaecConfig cfg;
    AiaecCtx *ctx;
    AiaecFront *front;
    void *bpool, *fpool;
} FrontPair;

/* The block context and the front of sr / fft with n frames per call. A failed init is a CHECK, the member stays NULL. */
static inline void front_pair_make(FrontPair *p, int sr, int fft, int n)
{
    StreamMemReq req, freq;
    int err;
    memset(p, 0, sizeof(*p));
    p->cfg.sr = sr; p->cfg.fft = fft; p->cfg.hop_in = fft / 2 * n; p->cfg.model_id = AIAEC_MODEL_ID_HYBRID;
    CHECK(aiaec_get_mem_size(&p->cfg, &req) == AIAEC_OK, "N=%d block mem size", n);
    p->bpool = stream_test_alloc((size_t)req.bytes, req.alignment, -1);
    err = aiaec_init(&p->cfg, p->bpool, (size_t)req.bytes, &p->ctx);
    CHECK(err == AIAEC_OK && p->ctx != NULL, "N=%d block init err=%d", n, err);
    CHECK(aiaec_front_get_mem_size(&p->cfg, &freq) == AIAEC_OK, "N=%d front size", n);
    p->fpool = stream_test_alloc((size_t)freq.bytes, AIAEC_FRONT_ALIGNMENT, -1);
    err = aiaec_front_init(&p->cfg, p->fpool, (size_t)freq.bytes, &p->front);
    CHECK(p->front != NULL, "N=%d front init err=%d", n, err);
}

static inline void front_pair_free(FrontPair *p)
{
    free(p->bpool);
    free(p->fpool);
}

#endif /* AIAEC_FRONT_TEST_FIXTURE_H */
