/* Sample-rate bridge from an 8 or 16 kHz host grid to the 48 kHz / 1024 model grid; the model is the caller's. Each
 * host hop carries 0, 1 or 2 model frames. Spectra at audio scale (1): a model with another scale applies it to the
 * views and its inverse to out_spec. No heap, no stdio.
 *
 *     ainr_bridge_begin(b, E, P);                          // host spectra in
 *     while (ainr_bridge_model_begin(b, &f) > 0) {         // a 48 kHz frame opens
 *         run_model(f.estimate_spec, f.apply_spec, f.out_spec);
 *         ainr_bridge_model_end(b);                        // f.out_spec goes back
 *     }
 *     ainr_bridge_finish(b, out_hop);                      // exactly one host hop out
 */

#ifndef AINR_BRIDGE_H
#define AINR_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#include "fft_wrapper.h"   /* Complex; include root: audiolib common/include */

#ifdef __cplusplus
extern "C" {
#endif

#define AINR_BRIDGE_MODEL_RATE 48000
#define AINR_BRIDGE_MODEL_FFT  1024
#define AINR_BRIDGE_MODEL_BINS 513
#define AINR_BRIDGE_MAX_LOOKAHEAD 16

typedef struct AinrBridgeConfig {
    int sample_rate;         /* Hz; a 48 kHz host needs no bridge */
    int fft_size;            /* 0 = the rate's default; hop = fft_size / 2 */
    /* Frames L the model trails its newest input by (its queue_frames), 0..AINR_BRIDGE_MAX_LOOKAHEAD. */
    int lookahead_frames;
} AinrBridgeConfig;

/* From ainr_bridge_get_mem_size(), back unchanged to ainr_bridge_init(); the caller reads only alignment and bytes. */
typedef struct AinrBridgeMemReq {
    uint32_t descriptor_version;
    uint32_t layout_version;
    uint32_t reserved0;
    uint32_t build_flags_hash;
    uint32_t alignment;
    uint32_t reserved1;
    uint64_t bytes;
} AinrBridgeMemReq;

typedef struct AinrBridge AinrBridge;

/* AINR_BRIDGE_MODEL_BINS bins per view, valid until ainr_bridge_model_end(); out_spec starts zeroed. */
typedef struct AinrBridgeFrame {
    const Complex *estimate_spec;
    const Complex *apply_spec;
    Complex *out_spec;
} AinrBridgeFrame;

AinrBridgeConfig ainr_bridge_default_config(int sample_rate, int lookahead_frames);

/* 0, or -1 (req untouched) for NULL or an unsupported config. */
int ainr_bridge_get_mem_size(const AinrBridgeConfig *cfg, AinrBridgeMemReq *req);

/* Pool: 16-byte aligned, >= req->bytes; req as get_mem_size filled it for cfg. 0 sets *out; -1 leaves *out NULL, and
 * a refused config, size, alignment or req leaves the pool unwritten. */
int ainr_bridge_init(const AinrBridgeConfig *cfg, void *pool, size_t pool_bytes, const AinrBridgeMemReq *req,
                     AinrBridge **out);

/* Clears the bridge (resamplers, FIFOs, overlap-adds); the model is the caller's to reset. */
void ainr_bridge_reset(AinrBridge *b);

/* Clears only the host-grid synthesis tails, before the begin of the hop where the upstream restarted; -1 on NULL or
 * mid-hop. */
int ainr_bridge_reset_synthesis(AinrBridge *b);

/* n_freqs bins each. -1 (nothing begun) for NULL, a hop already begun, or a bin non-finite or beyond 2^68. */
int ainr_bridge_begin(AinrBridge *b, const Complex *estimate_spec, const Complex *apply_spec);

/* 1 opens *frame, 0 = hop done, -1 = out of order. A frame with a bin beyond 2^68 is skipped (zero output). */
int ainr_bridge_model_begin(AinrBridge *b, AinrBridgeFrame *frame);

/* 0, or -1 with no open frame. */
int ainr_bridge_model_end(AinrBridge *b);

/* hop_size floats out. -1 (nothing changes) on NULL, out of order or a frame still due; ainr_bridge_reset()
 * recovers. */
int ainr_bridge_finish(AinrBridge *b, float *out_hop);

int ainr_bridge_hop_size(const AinrBridge *b);   /* -1 on NULL */
int ainr_bridge_n_freqs(const AinrBridge *b);    /* -1 on NULL */

/* Host samples added to the host's latency, floored (the exact value is up to 2/3 of a sample more). */
int ainr_bridge_added_delay_samples(const AinrBridge *b);

#ifdef __cplusplus
}
#endif

#endif /* AINR_BRIDGE_H */
