/* Host test fixture of the aiaec suites: the configs, pools and contexts they build, the input builders, the fake accelerator
 * heads, the external framing a _freq caller owns and the reference-stream constructors. Header-only; not part of the library. */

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
    return stream_test_alloc(bytes, 16u, 0xA5);
}

static inline AiaecConfig make_cfg_sr(int sr, int fft, int n) {
    AiaecConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.sr = sr; cfg.fft = fft; cfg.hop_in = (fft / 2) * n; cfg.model_id = AIAEC_TEST_MODEL_ID;
    return cfg;
}

static inline AiaecConfig make_cfg(int fft, int n) {
    return make_cfg_sr(fft == 1024 ? 48000 : 16000, fft, n);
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

/* Allows 2 LSB of int16 drift: the library's float->int16 conversion need not round like this test's. */
static inline int pcm16_close(const int16_t *a, const int16_t *b, size_t n) {
    size_t i;
    for (i = 0; i < n; ++i) {
        int diff = (int)a[i] - (int)b[i];
        if (diff < -2 || diff > 2) return 0;
    }
    return 1;
}

/* Deterministic fakes keyed by a global hop/call counter, for same-N A/B comparisons (equal inputs and outputs in the same
 * order must agree bit for bit). */
static inline void fake_taps(long long ghop, float *dst, size_t n) {
    size_t i;
    for (i = 0; i < n; ++i)
        dst[i] = 0.05f * (float)(((ghop + (long long)i) % 37) - 18);
}

static inline void fake_mask(long long ghop, float *dst, size_t n) {
    size_t i;
    for (i = 0; i < n; ++i)
        dst[i] = 0.1f * (float)(((ghop + (long long)i) % 23) - 11);
}

/* The PCM mic / far input of DeepVQE-S and the residual / far input with events of Align-ULCNet, and their _freq twins
 * over spectrum planes of `frames` frames. */
static inline void dv_input(AiaecInput *in, const int16_t *mic, const int16_t *far, int samples) {
    memset(in, 0, sizeof(*in));
    in->kind = AIAEC_INPUT_MIC_FAR;
    in->samples = samples;
    in->u.mic_far.mic_in = mic;
    in->u.mic_far.far_in = far;
}

static inline void dv_freq_input(AiaecFreqInput *in, const float *mic_re, const float *mic_im, const float *far_re,
                                 const float *far_im, int frames) {
    memset(in, 0, sizeof(*in));
    in->kind = AIAEC_INPUT_MIC_FAR;
    in->frames = frames;
    in->u.mic_far.mic_re = mic_re; in->u.mic_far.mic_im = mic_im;
    in->u.mic_far.far_re = far_re; in->u.mic_far.far_im = far_im;
}

static inline void al_input(AiaecInput *in, const float *residual, const float *far, const AiaecAlignEvent *ev, int samples, int n_events) {
    memset(in, 0, sizeof(*in));
    in->kind = AIAEC_INPUT_RESIDUAL_FAR;
    in->samples = samples;
    in->u.residual_far.residual_in = residual;
    in->u.residual_far.far_in = far;
    in->u.residual_far.events = ev;
    in->u.residual_far.event_count = n_events;
}

static inline void al_freq_input(AiaecFreqInput *in, const float *err_re, const float *err_im, const float *far_re,
                                 const float *far_im, const AiaecAlignEvent *ev, int frames, int n_events) {
    memset(in, 0, sizeof(*in));
    in->kind = AIAEC_INPUT_RESIDUAL_FAR;
    in->frames = frames;
    in->u.residual_far.err_re = err_re; in->u.residual_far.err_im = err_im;
    in->u.residual_far.far_re = far_re; in->u.residual_far.far_im = far_im;
    in->u.residual_far.events = ev;
    in->u.residual_far.event_count = n_events;
}

/* The stimulus of the block tests: mic[k] = ((k * 5 + ghop * 3) % 97 - 48) * 8 and far[k] = ((k * 11 + ghop * 7) % 89 - 44) * 8
 * as int16 (the 8x keeps a compare above the int16 rounding), or `gain` * 0.001 of the same sums as floats. */
static inline void fill_mic_far_pattern(int16_t *mic, int16_t *far, int count, long long ghop) {
    int k;
    for (k = 0; k < count; ++k) {
        mic[k] = (int16_t)((((long long)k * 5 + ghop * 3) % 97 - 48) * 8);
        far[k] = (int16_t)((((long long)k * 11 + ghop * 7) % 89 - 44) * 8);
    }
}

static inline void fill_mic_far_pattern_f(float *mic, float *far, int count, long long ghop, int gain) {
    int k;
    for (k = 0; k < count; ++k) {
        mic[k] = 0.001f * (float)((((long long)k * 5 + ghop * 3) % 97 - 48) * gain);
        far[k] = 0.001f * (float)((((long long)k * 11 + ghop * 7) % 89 - 44) * gain);
    }
}

/* mic[k] = (((k * 977) % 20001) - 10000) / div as int16. */
static inline void fill_mic_ramp(int16_t *mic, int count, int div) {
    int k;
    for (k = 0; k < count; ++k) mic[k] = (int16_t)((((k * 977) % 20001) - 10000) / div);
}

/* What a failed run does to a block, shared by the PCM and the _freq fail-closed tests. FAIL_STATUS: a dirty status (1)
 * over valid finite taps; FAIL_NONFINITE: status OK over taps that are not finite (the library refuses the commit);
 * FAIL_BOTH: both, one generation step; FAIL_NOT_STARTED: STREAM_RUN_NOT_STARTED over valid taps. */
typedef enum FailKind { FAIL_STATUS = 0, FAIL_NONFINITE = 1, FAIL_BOTH = 2, FAIL_NOT_STARTED = 3 } FailKind;

/* The run status that closes a block: OK unless it is the failed one, whose status is the kind's. */
static inline int fail_status(FailKind kind, int failed) {
    return !failed ? STREAM_RUN_OK : kind == FAIL_NOT_STARTED ? STREAM_RUN_NOT_STARTED : kind == FAIL_NONFINITE ? STREAM_RUN_OK : 1;
}

/* 1 when the failed block's taps are made non-finite. */
static inline int fail_poisons(FailKind kind) { return kind == FAIL_NONFINITE || kind == FAIL_BOTH; }

/* The generation step the failed block causes: none for a run that never started, else one (a status and a refused commit
 * together count once). */
static inline unsigned int expected_generation_step(FailKind kind) { return kind == FAIL_NOT_STARTED ? 0u : 1u; }

#if MODEL_E2E
/* A pure function of the mic/far spectra, frame by frame, so drivers of different frames_per_call give the same taps for
 * the same frame. mic/far are [2][N][bins]: real plane, then imaginary plane. */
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

/* One context per family on its own pool of exactly its size, between STREAM_TEST_GUARD canary bytes on each side (raw_* is
 * what to free). */
typedef struct Pair {
    AiaecCtx *blk;
    AiaecFreqCtx *freq;
    void *p_blk, *p_freq;
    unsigned char *raw_blk, *raw_freq;
    size_t b_blk, b_freq;
} Pair;

/* A guarded pool of `bytes` filled with 0xA5, so a pool the library fails to initialise shows up. */
static inline void *pair_pool(size_t bytes, unsigned char **raw) {
    unsigned char *p = stream_test_guarded_pool(bytes, raw);
    memset(p, 0xA5, bytes);
    return p;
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
    t->p_blk = pair_pool(t->b_blk, &t->raw_blk); t->p_freq = pair_pool(t->b_freq, &t->raw_freq);
    e = aiaec_init(cfg, t->p_blk, (size_t)rb.bytes, &t->blk);
    CHECK(e == AIAEC_OK && t->blk != NULL, "pair: init err=%d", e);
    e = aiaec_init_freq(cfg, t->p_freq, (size_t)rf.bytes, &t->freq);
    CHECK(e == AIAEC_OK && t->freq != NULL, "pair: init_freq err=%d", e);
    return t->blk && t->freq ? 0 : -1;
}

static inline void pair_free(Pair *t) {
    const int blk_ok = stream_test_guards_intact(t->raw_blk, t->b_blk), freq_ok = stream_test_guards_intact(t->raw_freq, t->b_freq);
    CHECK(blk_ok && freq_ok, "pair: a context wrote outside its pool (block/freq guards %d/%d)", blk_ok, freq_ok);
    free(t->raw_blk); free(t->raw_freq);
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
    if (w->action != STREAM_WORK_SUBMIT) return;
    if (MODEL_E2E) fake_taps(ghop, w->outputs[0].data, w->outputs[0].elements);
    else fake_mask(ghop, w->outputs[0].data, w->outputs[0].elements);
}

static inline void identity_head(StreamWork *w, int n) {
    fill_identity_taps(w->outputs[0].data, w->outputs[0].elements, n);
}

#endif /* AIAEC_TEST_FIXTURE_H */
