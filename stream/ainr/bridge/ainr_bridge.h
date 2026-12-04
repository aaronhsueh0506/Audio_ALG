/* Sample-rate bridge between a host whose own grid is 8 or 16 kHz and a model that runs on the
 * 48 kHz / 1024 / hop 512 grid. The bridge holds no model: the caller runs it between
 * "take the model-rate spectra" and "put the enhanced spectrum back". AEC, RES, BF and comfort noise
 * stay on the host grid. Per host hop:
 *   E, P (host spectra) -> iFFT + sqrt-Hann WOLA -> e[n], p[n] (host)
 *   -> resample up (x3 at 16 kHz, x6 at 8 kHz) -> 48 kHz FIFOs
 *   every 512 new 48 kHz samples: sqrt-Hann 1024/512 analysis of both -> one model frame
 *     the caller's model -> one 48 kHz spectrum -> iFFT + WOLA -> resample down
 *   -> host FIFO -> exactly one host hop out.
 *
 * Clocks: a fixed per-hop schedule (16 kHz/hop 128: 0,1,1,1 frames; 16 kHz/hop 256 and 8 kHz/hop 128:
 * 1,2), so a hop carries at most two model frames. The host output FIFO is prefilled with `prefill`
 * zeros (init derives it from the resamplers' tick counts).
 * Delay added to the host's own output: prefill + up group delay + (L + 1)*512*sr/48000 + down group
 * delay host samples, L = cfg.lookahead_frames, the frames the caller's model trails its newest input
 * by (the bridge cannot see them: the model hands back the spectrum of frame t - L). For L = 2: 16 kHz/
 * hop 128 -> 672 (42.0 ms), 16 kHz/hop 256 -> 629 (39.3 ms), 8 kHz/hop 128 -> 330 (41.3 ms), as
 * returned by ainr_bridge_added_delay_samples(), which floors the sum. The model term is a whole number
 * of host samples only when L + 1 is a multiple of 3; every other term is whole, so the exact delay
 * is the floored one plus 0, 1/3 or 2/3 of a sample (ainr_bridge_internal.h). The resamplers
 * are not an identity (pass-band response applied twice).
 * Post-chain reset of the host: the two host-grid synthesis objects
 * (estimate and apply lane) run at the top of ainr_bridge_begin() with no FIFO or lookahead between
 * the spectra and them, so ainr_bridge_reset_synthesis() on that hop, before its begin(), lands on
 * the hop the serial protocol demands. Everything downstream is a continuous time-domain stream and
 * is left alone.
 * Scales: the 48 kHz AcStft / AcIstft run at audiolib's default scales (1); a model that expects
 * normalised spectra applies its own scale to the views and the inverse to what it puts back.
 * Model grid: 48000 / 1024 / 512 / 513 bins are constants here (AINR_BRIDGE_MODEL_*); the FIFO
 * capacities, the schedule and the prefill calibration are written for them.
 * One host hop, phased (the caller runs the model for every frame the hop carries, 0, 1 or 2):
 *     ainr_bridge_begin(b, E, P);                          // WOLA + resample up
 *     while (ainr_bridge_model_begin(b, &f) > 0) {         // a 48 kHz frame opens
 *         run_model(f.estimate_spec, f.apply_spec, f.out_spec);
 *         ainr_bridge_model_end(b);                        // f.out_spec goes back
 *     }
 *     ainr_bridge_finish(b, out_hop);                      // one host hop out
 * Layer: stream/ (it frames with audiolib's AcStft / AcIstft, which lib/ model cores never do). It
 * embeds no model, so the library core or its stream _freq entries plug in alike.
 * Memory: static pool with the 32-byte descriptor of ainr_bridge_get_mem_size(); no heap, no stdio. */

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
#define AINR_BRIDGE_MODEL_HOP  512
#define AINR_BRIDGE_MODEL_BINS 513
/* Bit pattern of 2^68, the largest |bin| (audio scale) the bridge takes or hands out: the 2^63 bound of a model that
 * scales its spectra by 1/32. A non-finite bin compares above it. */
#define AINR_BRIDGE_BIN_LIMIT_BITS 0x61800000u
/* Largest accepted lookahead_frames. */
#define AINR_BRIDGE_MAX_LOOKAHEAD 16

/* Host grids: 8 kHz/256, 16 kHz/256 and 16 kHz/512 (hop = fft_size / 2). */
typedef struct AinrBridgeConfig {
    int sample_rate;         /* 8000 or 16000 (48000 hosts call the model directly) */
    int fft_size;            /* 0 = rate default (256); 16 kHz also 512             */
    int lookahead_frames;    /* model frames of delay L, 0..AINR_BRIDGE_MAX_LOOKAHEAD */
} AinrBridgeConfig;

/* The pool the bridge needs: filled by ainr_bridge_get_mem_size(), passed back unchanged to ainr_bridge_init(). */
typedef struct AinrBridgeMemReq {
    uint32_t descriptor_version;
    uint32_t layout_version;
    uint32_t reserved0;
    uint32_t build_flags_hash;    /* of the grid, FIFO caps and resampler pool sizes */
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

/* The pool for cfg: 0, or -1 (req untouched) on NULL, a rate other than 8000/16000, an fft_size the rate does not
 * offer, or a lookahead_frames outside 0..AINR_BRIDGE_MAX_LOOKAHEAD. */
int ainr_bridge_get_mem_size(const AinrBridgeConfig *cfg, AinrBridgeMemReq *req);
/* Constructs inside the pool (16-byte aligned, >= req->bytes); req is required and must equal what get_mem_size gave
 * for cfg. 0 sets *out; -1 leaves *out NULL (a refusal of the config, size, alignment or descriptor leaves the pool unwritten). Starts reset. */
int ainr_bridge_init(const AinrBridgeConfig *cfg, void *pool, size_t pool_bytes, const AinrBridgeMemReq *req,
                     AinrBridge **out);
/* Resets the resamplers, FIFOs, overlap-adds and the prefill. The model is the caller's to reset. */
void ainr_bridge_reset(AinrBridge *b);
/* Clears only the overlap-add tail and frame counter of the two host-grid synthesis objects (the added delay is
 * unchanged). Between hops, before ainr_bridge_begin() of the hop on which the serial moved. 0, or -1 on NULL or
 * while a hop is in progress (nothing is cleared). */
int ainr_bridge_reset_synthesis(AinrBridge *b);

/* Takes the host spectra (n_freqs bins each). 0, or -1 on NULL arguments, a hop already begun or a bin that is
 * non-finite or beyond AINR_BRIDGE_BIN_LIMIT_BITS (the bridge is left idle). */
int ainr_bridge_begin(AinrBridge *b, const Complex *estimate_spec, const Complex *apply_spec);
/* 1 with the open frame in *frame, 0 when the hop has no further frame, -1 when no hop is begun or a frame is
 * still open. A frame with a bin beyond AINR_BRIDGE_BIN_LIMIT_BITS (the resamplers and windows can add gain) is not
 * handed out: it is closed with a zero out_spec and the next one is fetched. */
int ainr_bridge_model_begin(AinrBridge *b, AinrBridgeFrame *frame);
/* 0, or -1 when no frame is open. A frame must be answered with a full out_spec (zero until written). */
int ainr_bridge_model_end(AinrBridge *b);
/* Writes hop_size floats; 0, or -1 (nothing changes) on NULL, no hop begun, a frame still open or a due frame not
 * fetched. After a -1 from a frame the caller cannot answer, ainr_bridge_reset() is the way out. */
int ainr_bridge_finish(AinrBridge *b, float *out_hop);

int ainr_bridge_hop_size(const AinrBridge *b);      /* -1 on NULL */
int ainr_bridge_n_freqs(const AinrBridge *b);       /* -1 on NULL */
/* Host samples the bridge adds to the host's own latency: the floor of the exact value. */
int ainr_bridge_added_delay_samples(const AinrBridge *b);

#ifdef __cplusplus
}
#endif

#endif /* AINR_BRIDGE_H */
