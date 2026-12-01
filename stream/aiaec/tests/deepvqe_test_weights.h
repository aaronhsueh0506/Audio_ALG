/* Test-only ccm_up weights and heads for DeepVQE-S (deepvqe_process.h). The accelerator now writes the input of the
 * host's ccm_up conv; these stand in for the weights the exporter writes beside the graph.
 *
 *   deepvqe_test_identity_weights: tap float 2 (current frame, centre bin, real) of both sub-pixel phases reads head
 *       channel 0 of the newest frame, every other weight 0. A head whose channel 0 is v everywhere then gives the CCM
 *       v times the identity: the enhanced spectrum is v * mic.
 *   deepvqe_test_dense_weights: every weight nonzero and distinct, so every tap follows every head channel of every
 *       frame in the window (a stale window or a wrong stride shows in the output).
 *   deepvqe_test_fill_head: a [1, HEAD_CHANNELS, N, head_bins] head with channel 0 = v and every other channel 0. */

#ifndef DEEPVQE_TEST_WEIGHTS_H
#define DEEPVQE_TEST_WEIGHTS_H

#include <math.h>
#include <stddef.h>
#include <string.h>

#include "deepvqe_process.h"

static inline void deepvqe_test_identity_weights(float *weights)
{
    int phase;
    memset(weights, 0, (size_t)DEEPVQE_CCM_UP_WEIGHTS * sizeof(float));
    for (phase = 0; phase < 2; ++phase) {
        const int out = phase * DEEPVQE_CCM_TAP_FLOATS + 2;
        weights[((size_t)out * DEEPVQE_HEAD_CHANNELS * DEEPVQE_CCM_UP_WINDOW + (DEEPVQE_CCM_UP_WINDOW - 1)) *
                    DEEPVQE_CCM_UP_FREQ_KERNEL + 1] = 1.0f;
    }
}

static inline void deepvqe_test_dense_weights(float *weights)
{
    size_t i;
    for (i = 0; i < (size_t)DEEPVQE_CCM_UP_WEIGHTS; ++i)
        weights[i] = (float)(0.02 * sin(0.731 * (double)i + 0.2));
}

static inline void deepvqe_test_fill_head(float *head, size_t elements, int frames_per_call, int n_bins, float v)
{
    const size_t channel = (size_t)frames_per_call * (size_t)deepvqe_head_bins(n_bins);
    size_t i;
    memset(head, 0, elements * sizeof(float));
    for (i = 0; i < channel && i < elements; ++i) head[i] = v;
}

#endif /* DEEPVQE_TEST_WEIGHTS_H */
