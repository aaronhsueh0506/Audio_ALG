/* Sample-rate bridge between a host on an 8 or 16 kHz grid and a model on the 48 kHz / 1024 / hop 512 grid. It holds
 * no model: the caller runs it between "take the model-rate spectra" and "put the enhanced spectrum back"; AEC, RES,
 * BF and comfort noise stay on the host grid. Per host hop the caller runs the model for every frame the hop carries
 * (0, 1 or 2). Delay added to the host's own output: ainr_bridge_added_delay_samples(), L = cfg.lookahead_frames being
 * the frames the caller's model trails its newest input by. The 48 kHz AcStft / AcIstft run at audiolib's default
 * scales (1); a model that expects normalised spectra applies its own scale to the views and the inverse to what it
 * puts back. Static pool of ainr_bridge_get_mem_size(); no heap, no stdio.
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
/* Largest accepted lookahead_frames. */
#define AINR_BRIDGE_MAX_LOOKAHEAD 16

/* Host grid (hop = fft_size / 2). */
typedef struct AinrBridgeConfig {
    int sample_rate;         /* Hz; a 48 kHz host calls the model directly */
    int fft_size;            /* 0 = the rate's default */
    int lookahead_frames;    /* model frames of delay L, 0..AINR_BRIDGE_MAX_LOOKAHEAD */
} AinrBridgeConfig;

/* The pool the bridge needs: filled by ainr_bridge_get_mem_size(), passed back unchanged to ainr_bridge_init(); the
 * fields other than alignment and bytes belong to the library. */
typedef struct AinrBridgeMemReq {
    uint32_t descriptor_version;
    uint32_t layout_version;
    uint32_t reserved0;
    uint32_t build_flags_hash;    /* the library's check word */
    uint32_t alignment;           /* 16 */
    uint32_t reserved1;
    uint64_t bytes;
} AinrBridgeMemReq;

typedef struct AinrBridge AinrBridge;

/* One open model frame. The views are valid until ainr_bridge_model_end(). */
typedef struct AinrBridgeFrame {
    const Complex *estimate_spec;   /* AINR_BRIDGE_MODEL_BINS bins from the host's estimate lane */
    const Complex *apply_spec;      /* the same from the apply lane                              */
    Complex *out_spec;              /* AINR_BRIDGE_MODEL_BINS bins to write; zero-filled at open */
} AinrBridgeFrame;

/* Host grid `sample_rate`, the rate-default fft size, `lookahead_frames` of model delay. */
AinrBridgeConfig ainr_bridge_default_config(int sample_rate, int lookahead_frames);

/* The pool for cfg: 0, or -1 (req untouched) on NULL, an unsupported rate or fft_size, or a lookahead_frames outside
 * 0..AINR_BRIDGE_MAX_LOOKAHEAD. */
int ainr_bridge_get_mem_size(const AinrBridgeConfig *cfg, AinrBridgeMemReq *req);

/* Constructs inside the pool (16-byte aligned, >= req->bytes); req is required and must equal what get_mem_size gave
 * for cfg. 0 sets *out and starts reset; -1 leaves *out NULL (a refusal of the config, size, alignment or descriptor
 * leaves the pool unwritten). */
int ainr_bridge_init(const AinrBridgeConfig *cfg, void *pool, size_t pool_bytes, const AinrBridgeMemReq *req,
                     AinrBridge **out);

/* Resets the resamplers, FIFOs, overlap-adds and the prefill. The model is the caller's to reset. */
void ainr_bridge_reset(AinrBridge *b);

/* Clears only the overlap-add tail and frame counter of the two host-grid synthesis objects (the added delay is
 * unchanged). Between hops, before ainr_bridge_begin() of the hop on which the host's serial moved. 0, or -1 on
 * NULL or while a hop is in progress (nothing is cleared). */
int ainr_bridge_reset_synthesis(AinrBridge *b);

/* Takes the host spectra (n_freqs bins each). 0, or -1 on NULL arguments, a hop already begun or a bin that is
 * non-finite or beyond 2^68 in magnitude (audio scale; the bridge is left idle). */
int ainr_bridge_begin(AinrBridge *b, const Complex *estimate_spec, const Complex *apply_spec);

/* 1 with the open frame in *frame, 0 when the hop has no further frame, -1 when no hop is begun or a frame is still
 * open. A frame with a bin beyond 2^68 in magnitude (the resamplers and windows can add gain) is not handed out: it is
 * closed with a zero out_spec and the next one is fetched. */
int ainr_bridge_model_begin(AinrBridge *b, AinrBridgeFrame *frame);

/* 0, or -1 when no frame is open. A frame must be answered with a full out_spec (zero until written). */
int ainr_bridge_model_end(AinrBridge *b);

/* Writes hop_size floats; 0, or -1 (nothing changes) on NULL, no hop begun, a frame still open or a due frame not
 * fetched. After a -1 from a frame the caller cannot answer, ainr_bridge_reset() is the way out. */
int ainr_bridge_finish(AinrBridge *b, float *out_hop);

int ainr_bridge_hop_size(const AinrBridge *b);      /* -1 on NULL */
int ainr_bridge_n_freqs(const AinrBridge *b);       /* -1 on NULL */
/* Host samples the bridge adds to the host's own latency: the floor of the exact value (the model term is whole only
 * when L + 1 is a multiple of 3, so the exact delay is the floored one plus 0, 1/3 or 2/3 of a sample). */
int ainr_bridge_added_delay_samples(const AinrBridge *b);

#ifdef __cplusplus
}
#endif

#endif /* AINR_BRIDGE_H */
