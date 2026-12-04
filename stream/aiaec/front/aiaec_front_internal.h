/* Private to libaiaec_front.a and its tests: one front block's output and the steps aiaec_front_preprocess() chains. */

#ifndef AIAEC_FRONT_INTERNAL_H
#define AIAEC_FRONT_INTERNAL_H

#include "aiaec_front.h"

#ifdef __cplusplus
extern "C" {
#endif

/* One block's output; pointers are front-owned (raw_far is the caller's far buffer), valid until the next process or
 * reset call. events: one per model hop, oldest first; event_count == hop_in / (fft / 2). */
typedef struct AiaecFrontOut {
    const float           *formed_hop;
    const float           *raw_far;
    const AiaecAlignEvent *events;
    int                    event_count;
    int                    samples;
} AiaecFrontOut;

/* One block, mic and far int16 of exactly hop_in samples each (else AIAEC_ERR_INPUT_SIZE): the linear AEC over the model
 * hops and its alignment events. int16 input is scaled by 1/32768 once. */
int aiaec_front_process_i16(AiaecFront *f, const int16_t *mic, const int16_t *far, int samples, AiaecFrontOut *out);

/* AecLinearDelayState (UNLOCKED 0, LOCKED 1, CHANGED 2) -> event: CHANGED -> changed and solid, LOCKED -> solid, else
 * neither (CHANGED is solid so the LOCKED hop after it is not a second event). */
AiaecAlignEvent aiaec_front_event_from_delay_state(int delay_state);

/* AIAEC_INPUT_RESIDUAL_FAR arm of AiaecInput from one front output. */
void aiaec_front_fill_align_input(const AiaecFrontOut *out, AiaecInput *in);

#ifdef __cplusplus
}
#endif

#endif /* AIAEC_FRONT_INTERNAL_H */
