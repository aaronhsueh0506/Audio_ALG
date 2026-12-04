/* Declarations of the rate bridge that are not customer API: the pool layout version and the diagnostics of the tests
 * and the pipeline examples. Include after ainr_bridge.h. */

#ifndef AINR_BRIDGE_INTERNAL_H
#define AINR_BRIDGE_INTERNAL_H

#include "ainr_bridge.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Carve layout version; bumped on any change of pool size, carve order or descriptor content. */
#define AINR_BRIDGE_LAYOUT_VERSION    2u
/* Denominator of ainr_bridge_added_delay_exact(): sixths of a host sample. */
#define AINR_BRIDGE_DELAY_DENOMINATOR 6

/* The added delay without the floor, *numerator / *denominator host samples (denominator always
 * AINR_BRIDGE_DELAY_DENOMINATOR). Host rate sr: numerator = (prefill + up latency) * 6 +
 * ((L + 1) * 512 + down latency in 48 kHz frames) * sr / 8000, an exact division. 0, or -1 on NULL. */
int ainr_bridge_added_delay_exact(const AinrBridge *b, int *numerator, int *denominator);
/* 48 kHz frames run in total and in the last hop. */
void ainr_bridge_get_counters(const AinrBridge *b, long long *frames_48k, int *last_hop_frames);
/* The host-grid hops the synthesis produced from the spectra of the last ainr_bridge_begin()
 * (hop_size floats each, before the resamplers). Valid until the next begin() or reset; NULL for an
 * output pointer you do not need. Returns 0, or -1 on NULL. */
int ainr_bridge_get_host_hops(const AinrBridge *b, const float **estimate_hop, const float **apply_hop);

#ifdef __cplusplus
}
#endif

#endif /* AINR_BRIDGE_INTERNAL_H */
