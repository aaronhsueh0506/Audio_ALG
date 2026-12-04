/* Host test fixture of the aiaec suites: the configs, pools and contexts they build, the fake accelerator heads, the
 * external framing a _freq caller owns and the reference-stream constructors. Header-only; not part of the library. */

#ifndef AIAEC_TEST_FIXTURE_H
#define AIAEC_TEST_FIXTURE_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aiaec.h"
#include "audio_stft.h"
#include "deepvqe_stream.h"
#include "fft_wrapper.h"
#include "s16_oracle.h"
#include "stream_test.h"
#include "ulcnet_stream.h"

#ifdef AIAEC_TEST_MODEL_ID
#define MODEL_E2E (AIAEC_TEST_MODEL_ID == AIAEC_MODEL_ID_E2E)
#define MODEL_HYBRID (AIAEC_TEST_MODEL_ID == AIAEC_MODEL_ID_HYBRID)
#else
#define MODEL_E2E 0
#define MODEL_HYBRID 0
#endif

/* 16-byte aligned block filled with 0xA5, so a pool the library fails to initialise shows up; exits on failure. */
static inline void *alloc_aligned(size_t bytes)
{
    void *p = NULL;
    if (posix_memalign(&p, 16, bytes) != 0) { fprintf(stderr, "alloc fail\n"); exit(1); }
    memset(p, 0xA5, bytes);
    return p;
}

static inline AiaecConfig make_cfg_sr(int sr, int fft, int n) {
    AiaecConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.sr = sr; cfg.fft = fft; cfg.hop_in = (fft / 2) * n; cfg.model_id = AIAEC_TEST_MODEL_ID;
    return cfg;
}

static inline AiaecConfig make_cfg(int fft, int n) {
    AiaecConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.sr = fft == 1024 ? 48000 : 16000; cfg.fft = fft; cfg.hop_in = (fft / 2) * n; cfg.model_id = AIAEC_TEST_MODEL_ID;
    return cfg;
}

static inline AiaecCtx *make_ctx(const AiaecConfig *cfg, void **pool_out, const char *who) {
    StreamMemReq req;
    AiaecCtx *ctx = NULL;
    int rc;
    *pool_out = NULL;
    if (aiaec_get_mem_size(cfg, &req) != AIAEC_OK) {
        CHECK(0, "%s: aiaec_get_mem_size failed", who);
        return NULL;
    }
    if (posix_memalign(pool_out, (size_t)req.alignment, (size_t)req.bytes) != 0) {
        CHECK(0, "%s: pool alloc failed", who);
        return NULL;
    }
    rc = aiaec_init(cfg, *pool_out, (size_t)req.bytes, &ctx);
    if (rc != AIAEC_OK || !ctx) CHECK(0, "%s: aiaec_init failed rc=%d (%s)", who, rc, aiaec_status_text(rc));
    return ctx;
}

/* Allows 2 LSB of int16 drift: the identity-delay sections compare the pipeline's own float->int16
 * conversion with this test's, which is not guaranteed to round identically; the shift being
 * measured is a whole-hop quantity, far coarser. */
static inline int pcm16_close(const int16_t *a, const int16_t *b, size_t n) {
    size_t i;
    for (i = 0; i < n; ++i) {
        int diff = (int)a[i] - (int)b[i];
        if (diff < -2 || diff > 2) return 0;
    }
    return 1;
}

/* Deterministic fakes keyed by a global hop/call counter, for same-N, same-sequence A/B comparisons
 * (two contexts fed bit-identical inputs and outputs in the same order must agree bit for bit). */
#if MODEL_E2E
static inline void fake_taps(long long ghop, float *dst, size_t n) {
    size_t i;
    for (i = 0; i < n; ++i)
        dst[i] = 0.05f * (float)(((ghop + (long long)i) % 37) - 18);
}
#endif

#if MODEL_HYBRID
static inline void fake_mask(long long ghop, float *dst, size_t n) {
    size_t i;
    for (i = 0; i < n; ++i)
        dst[i] = 0.1f * (float)(((ghop + (long long)i) % 23) - 11);
}
#endif

#if MODEL_E2E
/* A pure function of the input mic/far spectra, frame by frame: required wherever two drivers run
 * different frames_per_call (frame f of an N=4 batch and the N=1 hop with the same content must
 * produce the same taps). mic/far are [2][N][bins]: real plane, then imaginary plane. */
static inline void content_taps(const StreamWork *w, int n, float *taps) {
    const size_t bins = w->inputs[0].w;
    const int tapw = 18;
    const float *mic_re = w->inputs[0].data, *mic_im = mic_re + (size_t)n * bins;
    const float *far_re = w->inputs[1].data, *far_im = far_re + (size_t)n * bins;
    size_t f, b;
    int t;
    for (f = 0; f < (size_t)n; ++f)
        for (b = 0; b < bins; ++b) {
            float v = 0.01f * (mic_re[f * bins + b] + mic_im[f * bins + b] + far_re[f * bins + b] + far_im[f * bins + b]);
            for (t = 0; t < tapw; ++t) taps[(f * bins + b) * (size_t)tapw + (size_t)t] = v + 0.001f * (float)t;
        }
}

static inline void dv_input(AiaecInput *in, const int16_t *mic, const int16_t *far, int samples) {
    memset(in, 0, sizeof(*in));
    in->kind = AIAEC_INPUT_MIC_FAR;
    in->samples = samples;
    in->u.mic_far.mic_in = mic;
    in->u.mic_far.far_in = far;
}

static inline int dv_grid(int sr, int fft, int n, DeepVqeGrid *grid) {
    DeepVqeGridSpec spec;
    memset(&spec, 0, sizeof(spec));
    spec.sample_rate = sr; spec.n_fft = fft;
    spec.delay_depth = (int)ceilf(0.5f * (float)sr / (float)(fft / 2));
    spec.frames_per_call = n;
    return deepvqe_grid_make(&spec, grid) == DEEPVQE_GRID_OK ? 0 : -1;
}

static inline DeepVqeStream *dv_stream(const DeepVqeGrid *grid) {
    DeepVqeStreamConfig scfg;
    StreamPoolDesc sreq;
    void *pool = NULL;
    memset(&scfg, 0, sizeof(scfg));
    scfg.grid = *grid;
    if (deepvqe_stream_get_mem_size(&scfg, &sreq) != 0) return NULL;
    if (posix_memalign(&pool, (size_t)sreq.alignment, (size_t)sreq.bytes) != 0) return NULL;
    return deepvqe_stream_init(&scfg, pool, (size_t)sreq.bytes, &sreq);
}

#endif

/* CCM taps forced to (delay 0, centre frequency tap) = 1 + 0j: the accelerator is the identity on the mic. */
static inline void fill_identity_taps(float *taps, size_t elements, int n) {
    const size_t tapn = 9, bins = elements / (tapn * 2u * (size_t)n);
    size_t f, b;
    memset(taps, 0, elements * sizeof(float));
    for (f = 0; f < (size_t)n; ++f)
        for (b = 0; b < bins; ++b) taps[(f * bins + b) * tapn * 2u + 1u * 2u] = 1.0f;
}

#if MODEL_HYBRID
static inline void al_input(AiaecInput *in, const float *residual, const float *far, const AiaecAlignEvent *ev, int samples, int n_events) {
    memset(in, 0, sizeof(*in));
    in->kind = AIAEC_INPUT_RESIDUAL_FAR;
    in->samples = samples;
    in->u.residual_far.residual_in = residual;
    in->u.residual_far.far_in = far;
    in->u.residual_far.events = ev;
    in->u.residual_far.event_count = n_events;
}
#endif

/* One context per family on its own pool of exactly its size, followed by PAIR_CANARY bytes of 0xC3. */
enum { PAIR_CANARY = 64 };
typedef struct Pair {
    AiaecCtx *blk;
    AiaecFreqCtx *freq;
    void *p_blk, *p_freq;
    size_t b_blk, b_freq;
} Pair;

static inline void *pair_pool(size_t bytes) {
    unsigned char *p = (unsigned char *)alloc_aligned(bytes + PAIR_CANARY);
    memset(p + bytes, 0xC3, PAIR_CANARY);
    return p;
}

static inline int canary_intact(const void *pool, size_t bytes) {
    const unsigned char *p = (const unsigned char *)pool + bytes;
    size_t k;
    for (k = 0; k < PAIR_CANARY; ++k) if (p[k] != 0xC3) return 0;
    return 1;
}

static inline int pair_make(Pair *t, const AiaecConfig *cfg) {
    StreamMemReq rb, rf;
    int e;
    memset(t, 0, sizeof(*t));
    if (aiaec_get_mem_size(cfg, &rb) != AIAEC_OK || aiaec_get_mem_size_freq(cfg, &rf) != AIAEC_OK) {
        CHECK(0, "pair: get_mem_size failed for fft=%d hop_in=%d", cfg->fft, cfg->hop_in);
        return -1;
    }
    t->b_blk = (size_t)rb.bytes; t->b_freq = (size_t)rf.bytes;
    t->p_blk = pair_pool(t->b_blk); t->p_freq = pair_pool(t->b_freq);
    e = aiaec_init(cfg, t->p_blk, (size_t)rb.bytes, &t->blk);
    CHECK(e == AIAEC_OK && t->blk != NULL, "pair: init err=%d", e);
    e = aiaec_init_freq(cfg, t->p_freq, (size_t)rf.bytes, &t->freq);
    CHECK(e == AIAEC_OK && t->freq != NULL, "pair: init_freq err=%d", e);
    return t->blk && t->freq ? 0 : -1;
}

static inline void pair_free(Pair *t) {
    CHECK(canary_intact(t->p_blk, t->b_blk) && canary_intact(t->p_freq, t->b_freq),
          "pair: a context wrote past its pool (block/freq canary %d/%d)", canary_intact(t->p_blk, t->b_blk),
          canary_intact(t->p_freq, t->b_freq));
    free(t->p_blk); free(t->p_freq);
}

/* An external framing object of the customer's: default config, accumulate OLA, scale 1. */
typedef struct Frame { AcStft *stft; AcIstft *istft; void *mem_s, *mem_i; } Frame;

static inline void frame_make(Frame *f, int fft, int want_stft, int want_istft) {
    AcStftConfig sc;
    memset(f, 0, sizeof(*f));
    ac_stft_config_default(&sc, fft);
    sc.ola = AC_OLA_ACCUMULATE;
    if (want_stft) {
        f->mem_s = alloc_aligned(ac_stft_get_mem_size(&sc));
        f->stft = ac_stft_init(f->mem_s, ac_stft_get_mem_size(&sc), &sc);
        if (!f->stft) { fprintf(stderr, "stft init fail\n"); exit(1); }
    }
    if (want_istft) {
        f->mem_i = alloc_aligned(ac_istft_get_mem_size(&sc));
        f->istft = ac_istft_init(f->mem_i, ac_istft_get_mem_size(&sc), &sc);
        if (!f->istft) { fprintf(stderr, "istft init fail\n"); exit(1); }
    }
}

static inline void frame_free(Frame *f) { free(f->mem_s); free(f->mem_i); }

static inline void synth_frames(Frame *f, int n, int hop, int n_bins, const float *re, const float *im, int16_t *pcm_out,
                         float *scratch_hop) {
    int k, i;
    for (k = 0; k < n; ++k) {
        ac_istft_push_planar(f->istft, re + (size_t)k * (size_t)n_bins, im + (size_t)k * (size_t)n_bins, scratch_hop);
        for (i = 0; i < hop; ++i) pcm_out[(size_t)k * (size_t)hop + (size_t)i] = s16_oracle(scratch_hop[i]);
    }
}

/* Deterministic accelerator heads keyed by a block counter. */
static inline void fake_head(StreamWork *w, long long ghop) {
    size_t i;
    float *d;
    if (w->action != STREAM_WORK_SUBMIT) return;
    d = w->outputs[0].data;
    for (i = 0; i < w->outputs[0].elements; ++i)
        d[i] = MODEL_E2E ? 0.05f * (float)(((ghop + (long long)i) % 37) - 18)
                          : 0.1f * (float)(((ghop + (long long)i) % 23) - 11);
}

static inline void identity_head(StreamWork *w, int n) {
    fill_identity_taps(w->outputs[0].data, w->outputs[0].elements, n);
}

#endif /* AIAEC_TEST_FIXTURE_H */
