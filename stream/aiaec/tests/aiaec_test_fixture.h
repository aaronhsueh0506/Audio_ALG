/* Host test fixture of the aiaec suites: the aligned pool allocator and the DeepVQE-S ccm_up weights every config needs.
 * Header-only; not part of the library. */

#ifndef AIAEC_TEST_FIXTURE_H
#define AIAEC_TEST_FIXTURE_H

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "deepvqe_test_weights.h"

/* 16-byte aligned block filled with 0xA5, so a pool the library fails to initialise shows up; exits on failure. */
static inline void *alloc_aligned(size_t bytes)
{
    void *p = NULL;
    if (posix_memalign(&p, 16, bytes) != 0) { fprintf(stderr, "alloc fail\n"); exit(1); }
    memset(p, 0xA5, bytes);
    return p;
}

/* AiaecConfig.ccm_up_weights for a DeepVQE-S test: the dense set (every head channel and window frame reaches the output) or
 * the identity set (head channel 0 = v gives v times the mic spectrum). Filled once per translation unit; Align-ULCNet
 * builds pass them too and ignore them. */
static inline const float *aiaec_test_dense_weights(void)
{
    static float w[DEEPVQE_CCM_UP_WEIGHTS];
    static int done;
    if (!done) { deepvqe_test_dense_weights(w); done = 1; }
    return w;
}

static inline const float *aiaec_test_identity_weights(void)
{
    static float w[DEEPVQE_CCM_UP_WEIGHTS];
    static int done;
    if (!done) { deepvqe_test_identity_weights(w); done = 1; }
    return w;
}

#endif /* AIAEC_TEST_FIXTURE_H */
