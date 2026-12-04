"""Equivalence and contract gates for the Align-ULCNet pre/post class.

``ulcnet_prepost.c`` owns no signal processing: it forwards the per-frame
functions of the model-I/O translation unit (``ulcnet_model_io.c``: the feature
front end, the tensor views and the mask application over the application's
recurrent state) behind one object, so the gate is that the class reproduces
the hand-composed path SAMPLE FOR SAMPLE: every comparison is ``memcmp`` on
fp32, never a tolerance. The call lifecycle belongs to the stream
(stream/aiaec/ulcnet/tests/lifecycle.c); the lib cases here drive the class
through ulcnet_lifecycle_driver.h, which stands in for it. The
framing is built from audiolib directly (sqrt-Hann, center 0, hop = n_fft / 2)
with envelope-normalised synthesis; the application's contract is
AC_OLA_ACCUMULATE. Both paths use the same synthesis, but the hop-0 checks
(nothing is written on hop 0) hold only for the envelope-normalised mode, so
the mode is part of the verdict. The state is the
application's too: the driver is a float host that owns four NaN-filled
buffers per instance and registers them.

Cases, all in ONE driver selected by argv[1], the grid by argv[2]
(``grid=<sample rate>,<n_fft>``; audiolib and the model TUs are compiled once
for the module):

  equiv     the class vs analysis + front end + stand-in accelerator + back end + synthesis,
            hand-composed from the signal math alone
  poolsize  the pool follows the grid, not D
  lifecycle two pool instances of one config give identical output, and an instance reruns after a reset
  reject    _get_mem_size / _init reject-first validation
  reset     _reset really clears state (re-run reproduces the first run)
  frame     the per-frame functions: pre_frame / post_frame argument refusals
            change nothing, views is idempotent and re-NaN-fills the mask,
            validate_run refuses a poisoned run with one restart, post_frame
            reports a non-finite enhanced bin without touching state
  board     nothing registered (the accelerator owns the state): empty state
            views, generation 1 at init, a refused run advances it by one
            and the next hop recovers, the pool fences stay intact
  registration  all four state pairs or none: every partial registration is
            refused and changes nothing, then the full one is accepted and runs
  grid      ulcnet_grid_make / ulcnet_grid_validate: each documented status

The accelerator stand-in is deterministic and input-dependent, so a class that
dropped a ring advance would diverge rather than agree.
"""

import os
import re
import shutil
import subprocess

import pytest


_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ULCNET_DIR = os.path.join(os.path.dirname(_THIS_DIR), '..', 'lib', 'aiaec', 'ulcnet')
_AC_DIR = os.path.abspath(
    os.path.join(_THIS_DIR, '..', '..', '..', 'audiolib', 'common'))
_AC_INCLUDE = os.path.join(_AC_DIR, 'include')

_SOURCES = ('ulcnet_prepost.c', 'ulcnet_model_io.c', 'ulcnet_grid.c', 'ulcnet_process.c')

_GRID_16K = 'grid=16000,512'
_GRID_48K = 'grid=48000,1024'

_DRIVER = r'''
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "audio_stft.h"
#include "ulcnet_lifecycle_driver.h"
#include "ulcnet_prepost.h"
#include "ulcnet_process.h"

#define CHECK(x) do { if (!(x)) { \
    fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__, #x); \
    return 1; \
} } while (0)

/* State table of the shipped graph (pinned to the exporter by
 * test_export_streaming_ulcnet.py): the library knows none of it, the host does. */
#define STATE_CHANNELS 32
#define STATE_SCORE_FRAMES 5
#define STATE_GRU_ROWS 4
#define STATE_GRU_HIDDEN 128
#define STATE_TA_BINS(n_bins) (((n_bins) + 9) / 10)

#define D          8
#define HOPS       400
#define SHORT_HOPS 40
#define BINS_MAX   513
#define HOP_MAX    512
#define N_FFT_MAX  1024
#define TA_MAX     52

/* The grid under test (run-time): argument grid=<sample rate>,<n_fft>. */
static UlcnetGrid grid;
#define BINS   ((size_t)grid.n_bins)
#define HOP    ((size_t)grid.hop)
#define N_FFT  grid.n_fft
#define FEATURE ((size_t)STATE_TA_BINS(grid.n_bins))

static UlcnetGrid grid_with_depth(int depth) {
    const UlcnetGridSpec spec = { .sample_rate = grid.sample_rate,
                                  .n_fft = grid.n_fft, .delay_depth = depth,
                                  .frames_per_call = 1 };
    UlcnetGrid made;
    if (ulcnet_grid_make(&spec, &made) != ULCNET_GRID_OK) made.n_fft = 0;
    return made;
}

/* The application's recurrent state: four buffers filled with NaN, so an
 * instance that did not zero what it was handed shows up. Every instance of a
 * case has its own. */
typedef struct Host {
    float key[STATE_CHANNELS * D * TA_MAX];
    float value[STATE_CHANNELS * D * TA_MAX];
    float logit[STATE_CHANNELS * STATE_SCORE_FRAMES * D];
    float gru[STATE_GRU_ROWS * STATE_GRU_HIDDEN];
} Host;

static void host_make(Host *host) {
    size_t i;
    for (i = 0; i < sizeof host->key / sizeof host->key[0]; ++i) {
        host->key[i] = NAN;
        host->value[i] = NAN;
    }
    for (i = 0; i < sizeof host->logit / sizeof host->logit[0]; ++i) host->logit[i] = NAN;
    for (i = 0; i < sizeof host->gru / sizeof host->gru[0]; ++i) host->gru[i] = NAN;
}

static void host_register(Host *host, UlcnetPrepostConfig *cfg) {
    cfg->key_history = host->key;
    cfg->key_history_elements = (size_t)STATE_CHANNELS * D * FEATURE;
    cfg->value_history = host->value;
    cfg->value_history_elements = (size_t)STATE_CHANNELS * D * FEATURE;
    cfg->logit_history = host->logit;
    cfg->logit_history_elements = (size_t)STATE_CHANNELS * STATE_SCORE_FRAMES * D;
    cfg->h_gru = host->gru;
    cfg->h_gru_elements = (size_t)STATE_GRU_ROWS * STATE_GRU_HIDDEN;
}

/* The graph's window shift, performed by the stand-in accelerator: every
 * state input is read (the caller stages `now` from them) before any state
 * output is written, and each *_out is the input's own memory. K/V windows
 * are newest-first (X = cat(new, W[0:D-1])), the logit window oldest-first
 * (X = cat(W[1:5], new)). */
static void push_history(const UlcnetPrepostOutputs *out,
                         const float *key_now, const float *value_now,
                         const float *logit_now, size_t ta_bins,
                         size_t depth) {
    const size_t channels = STATE_CHANNELS;
    const size_t score_frames = STATE_SCORE_FRAMES;
    size_t channel;
    for (channel = 0; channel < channels; ++channel) {
        float *key = out->key_history_out + channel * depth * ta_bins;
        float *value = out->value_history_out + channel * depth * ta_bins;
        float *logit = out->logit_history_out +
            channel * score_frames * depth;
        memmove(key + ta_bins, key, (depth - 1u) * ta_bins * sizeof(float));
        memcpy(key, key_now + channel * ta_bins, ta_bins * sizeof(float));
        memmove(value + ta_bins, value,
                (depth - 1u) * ta_bins * sizeof(float));
        memcpy(value, value_now + channel * ta_bins,
               ta_bins * sizeof(float));
        memmove(logit, logit + depth,
                (score_frames - 1u) * depth * sizeof(float));
        memcpy(logit + (score_frames - 1u) * depth,
               logit_now + channel * depth, depth * sizeof(float));
    }
}

/* Deterministic stand-in for the accelerator. Satisfies the FULL-WRITE
 * contract (every element of every output tensor) and is made
 * input-dependent so the rings and the in-place GRU hiddens actually
 * influence later frames. It reads every input into `acc` before it writes
 * any output, which is what an in-place runtime must do. The state views are
 * the registered buffers: an unregistered one fails the run. */
static int fake_run(void *user, const UlcnetPrepostInputs *in,
                    UlcnetPrepostOutputs *out) {
    static float key_now[STATE_CHANNELS * TA_MAX];
    static float value_now[STATE_CHANNELS * TA_MAX];
    static float logit_now[STATE_CHANNELS * D];
    size_t i;
    double acc = 0.0;
    (void)user;
    if (!in->key_history || !in->value_history || !in->logit_history || !in->h_gru ||
        in->key_history_elements != (size_t)STATE_CHANNELS * D * FEATURE ||
        in->h_gru_elements != (size_t)STATE_GRU_ROWS * STATE_GRU_HIDDEN)
        return -1;
    for (i = 0; i < in->spectrum_bins_elements; ++i)
        acc += in->error_mag[i] + 0.5 * in->far_mag[i];
    for (i = 0; i < in->key_history_elements; ++i)
        acc += 1e-3 * in->key_history[i];
    for (i = 0; i < in->value_history_elements; ++i)
        acc += 1e-3 * in->value_history[i];
    for (i = 0; i < in->logit_history_elements; ++i)
        acc += 1e-3 * in->logit_history[i];
    for (i = 0; i < in->h_gru_elements; ++i)
        acc += 1e-3 * in->h_gru[i];
    /* The graph's output is the planar complex mask: real plane, then
     * imaginary plane. */
    for (i = 0; i < BINS; ++i) {
        out->output[i] = (float)(0.5 + 0.25 * sin(acc + (double)i));
        out->output[BINS + i] = (float)(0.125 * cos(acc + (double)i));
    }
    for (i = 0; i < (size_t)STATE_CHANNELS * FEATURE; ++i) {
        key_now[i] = (float)(0.01 * sin(acc + 1.0 + (double)i));
        value_now[i] = (float)(0.01 * cos(acc + 2.0 + (double)i));
    }
    for (i = 0; i < (size_t)STATE_CHANNELS * D; ++i)
        logit_now[i] = (float)(0.01 * sin(acc + 3.0 + (double)i));
    for (i = 0; i < out->h_gru_elements; ++i) {
        out->h_gru_out[i] = (float)(0.5 * ((i & 1u) ?
            cos(acc + 5.0 + (double)i) : sin(acc + 4.0 + (double)i)));
    }
    push_history(out, key_now, value_now, logit_now, FEATURE, D);
    return 0;
}

static void fill_pcm(float *error, float *far, int samples) {
    unsigned state = 12345u;
    int i;
    for (i = 0; i < samples; ++i) {
        state = state * 1103515245u + 12345u;
        error[i] = (float)((int)((state >> 16) & 0x7fff) - 16384) / 32768.0f;
        state = state * 1103515245u + 12345u;
        far[i] = (float)((int)((state >> 16) & 0x7fff) - 16384) / 32768.0f;
    }
}

/* aligned_alloc wants a size that is a multiple of the alignment. */
static void *alloc_aligned(size_t alignment, size_t bytes) {
    size_t rounded = (bytes + alignment - 1u) / alignment * alignment;
    return aligned_alloc(alignment, rounded);
}

static FftHandle *make_fft(int fft_size, void **mem_out) {
    size_t bytes = fft_get_mem_size(fft_size);
    void *mem;
    if (bytes == 0) return NULL;
    mem = alloc_aligned(16u, bytes);
    if (!mem) return NULL;
    *mem_out = mem;
    return fft_init(mem, bytes, fft_size);
}

static int identical(const float *a, const float *b, size_t count) {
    return memcmp(a, b, count * sizeof(float)) == 0;
}

static int all_finite(const float *x, size_t count) {
    size_t i;
    for (i = 0; i < count; ++i) if (!isfinite(x[i])) return 0;
    return 1;
}

static float pcm_error[HOPS * HOP_MAX];
static float pcm_far[HOPS * HOP_MAX];
static float out_a[HOPS * HOP_MAX];
static float out_b[HOPS * HOP_MAX];
static float window[N_FFT_MAX];

/* One analysed hop per stream, and the spectra the class hands back. */
typedef struct HopSpectra {
    float er[BINS_MAX], ei[BINS_MAX], fr[BINS_MAX], fi[BINS_MAX];
} HopSpectra;
typedef struct HopOut {
    float re[BINS_MAX], im[BINS_MAX];
} HopOut;
static HopSpectra specs[HOPS];
static HopOut outs_a[HOPS], outs_b[HOPS];

/* Test framing from audiolib: sqrt-Hann, center 0, hop = n_fft / 2, unnormalised spectra, AC_OLA_ENV_NORM
 * synthesis (hop 0 emits nothing; the hop-0 checks below expect it, so the mode is part of the verdict). The contract
 * (ulcnet_prepost.h) is AC_OLA_ACCUMULATE, which writes a full hop on hop 0. */
typedef struct Framing {
    AcStft *error, *far;
    AcIstft *synthesis;
} Framing;

static void framing_config(AcStftConfig *sc, int center) {
    ac_stft_config_default(sc, N_FFT);
    sc->center = center;
    sc->ola = AC_OLA_ENV_NORM;
}

static AcStft *make_analysis(int center) {
    AcStftConfig sc;
    size_t bytes;
    framing_config(&sc, center);
    bytes = ac_stft_get_mem_size(&sc);
    return bytes ? ac_stft_init(alloc_aligned(16u, bytes), bytes, &sc) : NULL;
}

static AcIstft *make_synthesis(void) {
    AcStftConfig sc;
    size_t bytes;
    framing_config(&sc, 0);
    bytes = ac_istft_get_mem_size(&sc);
    return bytes ? ac_istft_init(alloc_aligned(16u, bytes), bytes, &sc) : NULL;
}

static int framing_make(Framing *f) {
    f->error = make_analysis(0);
    f->far = make_analysis(0);
    f->synthesis = make_synthesis();
    return f->error != NULL && f->far != NULL && f->synthesis != NULL;
}

/* center=False rolling analysis: one frame per hop, over the last N_FFT
 * samples. Deliberately expression-for-expression the same as
 * the center=False analysis of audiolib's AcStft, so this reference is
 * independent of it yet bit-comparable with it. */
static void ref_roll(FftHandle *fft, float *history, const float *hop_in,
                     float *out_re, float *out_im) {
    static float seg[N_FFT_MAX];
    static Complex spec[BINS_MAX];
    size_t k;
    memmove(history, history + HOP, (size_t)(N_FFT - grid.hop) * sizeof(float));
    memcpy(history + N_FFT - grid.hop, hop_in, HOP * sizeof(float));
    for (k = 0; k < (size_t)N_FFT; ++k) seg[k] = history[k] * window[k];
    fft_forward_scratch(fft, seg, spec);
    for (k = 0; k < BINS; ++k) {
        out_re[k] = spec[k].r;
        out_im[k] = spec[k].i;
    }
}

/* Analyse every hop of the test signal once, with audiolib's rolling analysis. */
static int build_specs(void) {
    Framing f;
    int hop;
    if (!framing_make(&f)) return -1;
    for (hop = 0; hop < HOPS; ++hop) {
        if (ac_stft_push_planar(f.error, pcm_error + (size_t)hop * HOP,
                                specs[hop].er, specs[hop].ei) != 1) return -1;
        if (ac_stft_push_planar(f.far, pcm_far + (size_t)hop * HOP,
                                specs[hop].fr, specs[hop].fi) != 1) return -1;
    }
    return 0;
}

/* One accelerator transaction through the class for the analysed hops
 * [first, first + count); the enhanced spectra land in `out`. */
static int drive_spec(UlcnetPrepost *p, int first, int count, HopOut *out) {
    UlLife life;
    int hop, rc = 0;
    if (ul_life_init(&life, p) != 0) return -1;
    for (hop = first; hop < first + count && rc == 0; ++hop) {
        UlcnetPrepostInputs inputs;
        UlcnetPrepostOutputs outputs;
        /* THE contract this class exists to guarantee: one spectrum in, exactly
         * one accelerator invocation, from the very first hop. */
        if (ul_life_pre(&life, specs[hop].er, specs[hop].ei, specs[hop].fr, specs[hop].fi, NULL) != 1 ||
            ul_life_views(&life, &inputs, &outputs) != 0 || fake_run(NULL, &inputs, &outputs) != 0 ||
            ul_life_finish(&life) != 0)
            rc = -1;
        else
            ul_life_out(&life, out[hop - first].re, out[hop - first].im);
    }
    ul_life_free(&life);
    return rc;
}

static int outs_identical(const HopOut *a, const HopOut *b, int count) {
    int hop;
    for (hop = 0; hop < count; ++hop)
        if (!identical(a[hop].re, b[hop].re, BINS) ||
            !identical(a[hop].im, b[hop].im, BINS)) return 0;
    return 1;
}

/* The pool of a config: its size and the alignment the library asks for (a test-side stand-in for the size query). */
typedef struct PoolReq {
    size_t bytes;
    size_t alignment;
} PoolReq;

static int pool_req(const UlcnetPrepostConfig *cfg, PoolReq *req) {
    const size_t bytes = ulcnet_prepost_get_mem_size(cfg);
    if (bytes == 0u) return -1;
    req->bytes = bytes;
    req->alignment = ULCNET_PREPOST_ALIGNMENT;
    return 0;
}

/* Class for the grid under test with a registered Host. */
static UlcnetPrepost *class_make(Host *host, void **pool_out,
                                 PoolReq *req_out) {
    UlcnetPrepostConfig cfg;
    PoolReq req;
    void *pool;
    UlcnetPrepost *p;
    if (ulcnet_prepost_config_defaults(&cfg, &grid) != 0) return NULL;
    host_make(host);
    host_register(host, &cfg);
    if (pool_req(&cfg, &req) != 0) return NULL;
    pool = alloc_aligned(req.alignment, (size_t)req.bytes);
    if (!pool) return NULL;
    p = ulcnet_prepost_init(&cfg, pool, (size_t)req.bytes);
    if (pool_out) *pool_out = pool;
    if (req_out) *req_out = req;
    return p;
}

static int bytes_are(const void *base, size_t count, unsigned char value) {
    const unsigned char *bytes = (const unsigned char *)base;
    size_t i;
    for (i = 0; i < count; ++i) if (bytes[i] != value) return 0;
    return 1;
}

/* ---- equiv: the class vs the hand-composed reference path ------------ */

static int case_equiv(FftHandle *fft) {
    static float error_mag[BINS_MAX], far_mag[BINS_MAX], error_cos[BINS_MAX], error_sin[BINS_MAX];
    static float error_ri[2 * BINS_MAX], mask[2 * BINS_MAX];
    void *pool;
    static Host host_a, host_b;
    static float hist_error[N_FFT_MAX], hist_far[N_FFT_MAX];
    Framing fa, fb;
    AcStft *centered;
    PoolReq req;
    UlcnetPrepost *p;
    UlLife life;
    int hop;

    /* path A -- the analysis, the front end, the stand-in accelerator on the tensors it is handed, the back end and the
     * synthesis, composed by hand from the signal math alone. */
    memset(&host_a, 0, sizeof host_a);   /* the registered state starts zeroed, as init leaves it */
    memset(hist_error, 0, sizeof hist_error);
    memset(hist_far, 0, sizeof hist_far);
    CHECK(framing_make(&fa) && framing_make(&fb));
    centered = make_analysis(1);
    CHECK(centered != NULL);
    for (hop = 0; hop < HOPS; ++hop) {
        static float error_re[BINS_MAX], error_im[BINS_MAX];
        static float far_re[BINS_MAX], far_im[BINS_MAX];
        static float enhanced_re[BINS_MAX], enhanced_im[BINS_MAX];
        static float c_re[2 * BINS_MAX], c_im[2 * BINS_MAX];
        float *slot = out_a + (size_t)hop * HOP;
        int centered_frames;
        UlcnetPrepostInputs inputs;
        UlcnetPrepostOutputs outputs;
        int wrote, bin;
        /* One frame per hop, both streams from the SAME hop index. */
        ref_roll(fft, hist_error, pcm_error + (size_t)hop * HOP,
                 error_re, error_im);
        ref_roll(fft, hist_far, pcm_far + (size_t)hop * HOP, far_re, far_im);
        /* audiolib's rolling analysis is that reference, bit for bit. */
        CHECK(identical(specs[hop].er, error_re, BINS));
        CHECK(identical(specs[hop].ei, error_im, BINS));
        CHECK(identical(specs[hop].fr, far_re, BINS));
        CHECK(identical(specs[hop].fi, far_im, BINS));
        /* The FRAMING claim the headers make ("centered frame k is
         * bit-identical to non-centered frame k-1"), pinned here rather
         * than asserted: the centered analysis's LAST frame on every hop is
         * memcmp-equal to the rolling frame of the same hop, on the real
         * centered AcStft and its documented 0 / 2 / 1 schedule. */
        centered_frames = ac_stft_push_planar(
            centered, pcm_error + (size_t)hop * HOP, c_re, c_im);
        CHECK(centered_frames == (hop == 0 ? 0 : hop == 1 ? 2 : 1));
        if (centered_frames > 0) {
            /* frame f of a push lands at f * n_bins */
            CHECK(identical(c_re + (size_t)(centered_frames - 1) * BINS, error_re, BINS));
            CHECK(identical(c_im + (size_t)(centered_frames - 1) * BINS, error_im, BINS));
        }
        for (bin = 0; bin < grid.n_bins; ++bin) {
            enhanced_re[bin] = NAN;
            enhanced_im[bin] = NAN;
        }
        ulcnet_front_end(grid.n_bins, error_re, error_im, far_re, far_im, error_mag, far_mag, error_cos,
                         error_sin, error_ri, mask);
        memset(&inputs, 0, sizeof inputs);
        memset(&outputs, 0, sizeof outputs);
        inputs.error_mag = error_mag; inputs.far_mag = far_mag;
        inputs.error_cos = error_cos; inputs.error_sin = error_sin;
        inputs.spectrum_bins_elements = BINS;
        inputs.key_history = host_a.key;
        inputs.key_history_elements = (size_t)STATE_CHANNELS * D * FEATURE;
        inputs.value_history = host_a.value;
        inputs.value_history_elements = (size_t)STATE_CHANNELS * D * FEATURE;
        inputs.logit_history = host_a.logit;
        inputs.logit_history_elements = (size_t)STATE_CHANNELS * STATE_SCORE_FRAMES * D;
        inputs.h_gru = host_a.gru;
        inputs.h_gru_elements = (size_t)STATE_GRU_ROWS * STATE_GRU_HIDDEN;
        outputs.output = mask;
        outputs.spectrum_ri_elements = 2u * BINS;
        outputs.key_history_out = host_a.key; outputs.key_history_elements = inputs.key_history_elements;
        outputs.value_history_out = host_a.value; outputs.value_history_elements = inputs.value_history_elements;
        outputs.logit_history_out = host_a.logit; outputs.logit_history_elements = inputs.logit_history_elements;
        outputs.h_gru_out = host_a.gru; outputs.h_gru_elements = inputs.h_gru_elements;
        CHECK(fake_run(NULL, &inputs, &outputs) == 0);
        ulcnet_back_end(grid.n_bins, error_ri, mask, mask + BINS, enhanced_re, enhanced_im);
        if (!all_finite(mask, 2u * BINS) || !all_finite(enhanced_re, BINS) || !all_finite(enhanced_im, BINS)) {
            memcpy(enhanced_re, error_re, sizeof enhanced_re);
            memcpy(enhanced_im, error_im, sizeof enhanced_im);
        }
        /* One frame per hop: nothing on hop 0 (its block lies inside the
         * trimmed half window), a full hop from hop 1 on. */
        wrote = ac_istft_push_planar(fa.synthesis, enhanced_re,
                                     enhanced_im, slot);
        CHECK(wrote == (hop == 0 ? 0 : grid.hop));
        if (wrote == 0) memset(slot, 0, HOP * sizeof(float));
    }

    /* path B -- the class, fed the same analysed spectra */
    p = class_make(&host_b, &pool, &req);
    CHECK(p != NULL);
    CHECK(ulcnet_prepost_grid(p) != NULL);
    CHECK(ulcnet_prepost_grid(p)->delay_depth == D);
    CHECK(ul_life_init(&life, p) == 0);
    for (hop = 0; hop < HOPS; ++hop) {
        static float enhanced_re[BINS_MAX], enhanced_im[BINS_MAX];
        float *slot = out_b + (size_t)hop * HOP;
        int wrote;
        UlcnetPrepostInputs inputs;
        UlcnetPrepostOutputs outputs;
        CHECK(ul_life_pre(&life, specs[hop].er, specs[hop].ei,
                          specs[hop].fr, specs[hop].fi, NULL) == 1);
        CHECK(ul_life_views(&life, &inputs, &outputs) == 0);
        CHECK(fake_run(NULL, &inputs, &outputs) == 0);
        CHECK(ul_life_finish(&life) == 0);
        ul_life_out(&life, enhanced_re, enhanced_im);
        wrote = ac_istft_push_planar(fb.synthesis, enhanced_re, enhanced_im, slot);
        CHECK(wrote == (hop == 0 ? 0 : grid.hop));
        if (wrote == 0) memset(slot, 0, HOP * sizeof(float));
    }

    printf("pool: class %llu B (D=%d, %d bins)\n", (unsigned long long)req.bytes, D, grid.n_bins);
    /* The reference is not silence -- otherwise byte-identity is vacuous. */
    CHECK(!identical(out_a, out_b + 1, HOPS * HOP - 1));
    CHECK(identical(out_a, out_b, HOPS * HOP));

    ul_life_free(&life);
    free(pool);
    return 0;
}

/* ---- poolsize: the pool follows the grid, not D ----------------------- */

/* The pool size of a registered config on another grid. */
static int bytes_for_grid(const UlcnetGridSpec *spec, Host *host, size_t *bytes) {
    UlcnetPrepostConfig other_cfg;
    PoolReq req;
    UlcnetGrid other;
    if (ulcnet_grid_make(spec, &other) != ULCNET_GRID_OK ||
        ulcnet_prepost_config_defaults(&other_cfg, &other) != 0) return -1;
    host_register(host, &other_cfg);
    if (pool_req(&other_cfg, &req) != 0) return -1;
    *bytes = (size_t)req.bytes;
    return 0;
}

static int case_poolsize(void) {
    UlcnetPrepostConfig cfg, cfg_deep;
    PoolReq req, req_deep;
    UlcnetGrid grid_deep = grid_with_depth(2 * D);
    const UlcnetGridSpec rate_spec = { .sample_rate = 2 * grid.sample_rate,
                                       .n_fft = grid.n_fft, .delay_depth = D, .frames_per_call = 1 };
    const UlcnetGridSpec fft_spec = { .sample_rate = grid.sample_rate,
                                      .n_fft = 2 * grid.n_fft, .delay_depth = D, .frames_per_call = 1 };
    static Host host;
    size_t bytes_rate, bytes_fft;
    void *pool;
    UlcnetPrepost *p;

    CHECK(grid_deep.n_fft != 0);
    CHECK(ulcnet_prepost_config_defaults(&cfg, &grid) == 0);
    CHECK(ulcnet_prepost_config_defaults(&cfg_deep, &grid_deep) == 0);
    host_make(&host);
    host_register(&host, &cfg);
    host_register(&host, &cfg_deep);
    CHECK(pool_req(&cfg, &req) == 0);
    CHECK(pool_req(&cfg_deep, &req_deep) == 0);
    CHECK(bytes_for_grid(&rate_spec, &host, &bytes_rate) == 0);
    CHECK(bytes_for_grid(&fft_spec, &host, &bytes_fft) == 0);

    /* The pool follows the grid, not D. */
    printf("pool = %llu B\n", (unsigned long long)req.bytes);
    CHECK(req_deep.bytes == req.bytes);
    /* Another sample rate keeps the size; another n_fft moves it. */
    CHECK(bytes_rate == (size_t)req.bytes);
    CHECK(bytes_fft != (size_t)req.bytes);

    /* An instance in exactly that pool is zeroed. */
    pool = alloc_aligned(req.alignment, (size_t)req.bytes);
    CHECK(pool != NULL);
    host_make(&host);
    p = ulcnet_prepost_init(&cfg, pool, (size_t)req.bytes);
    CHECK(p != NULL && host.gru[0] == 0.0f);
    free(pool);
    return 0;
}

/* ---- lifecycle: pool instances of one config -------------------------- */

static int case_lifecycle(void) {
    UlcnetPrepostConfig cfg;
    PoolReq req;
    UlcnetPrepost *first, *second;
    static Host host_first, host_second;
    void *pool;

    CHECK(ulcnet_prepost_config_defaults(&cfg, &grid) == 0);
    host_make(&host_first);
    host_register(&host_first, &cfg);
    CHECK(pool_req(&cfg, &req) == 0);
    pool = alloc_aligned(req.alignment, (size_t)req.bytes);
    CHECK(pool != NULL);
    first = ulcnet_prepost_init(&cfg, pool, (size_t)req.bytes);
    CHECK(first != NULL);
    CHECK(ulcnet_prepost_grid(first)->delay_depth == D);
    CHECK(drive_spec(first, 0, SHORT_HOPS, outs_a) == 0);

    /* A second instance of the same config is the same object. */
    host_make(&host_second);
    host_register(&host_second, &cfg);
    second = class_make(&host_second, NULL, NULL);
    CHECK(second != NULL);
    CHECK(drive_spec(second, 0, SHORT_HOPS, outs_b) == 0);
    CHECK(outs_identical(outs_a, outs_b, SHORT_HOPS));
    /* ...and the output is not silence or constant. */
    CHECK(!identical(outs_a[SHORT_HOPS - 1].re, outs_a[SHORT_HOPS - 2].re, BINS));

    /* A reset instance runs again from the start. */
    ulcnet_prepost_reset(second);
    CHECK(drive_spec(second, 0, SHORT_HOPS, outs_b) == 0);
    CHECK(outs_identical(outs_a, outs_b, SHORT_HOPS));

    free(pool);

    /* Accessors on NULL. */
    CHECK(ulcnet_prepost_grid(NULL) == NULL);
    ulcnet_prepost_reset(NULL);
    return 0;
}

/* ---- reject: reject-first validation --------------------------------- */

static int case_reject(void) {
    UlcnetPrepostConfig cfg;
    PoolReq req;
    UlcnetGrid bad_grid, edge;
    static Host host;
    void *pool;

    /* The accepting case first, so the refusals below are not vacuous. */
    CHECK(ulcnet_prepost_config_defaults(&cfg, &grid) == 0);
    host_make(&host);
    host_register(&host, &cfg);
    CHECK(pool_req(&cfg, &req) == 0);
    CHECK(req.bytes > 0u);

    CHECK(ulcnet_prepost_get_mem_size(NULL) == 0u);
    CHECK(ulcnet_prepost_config_defaults(NULL, &grid) == -1);
    CHECK(ulcnet_prepost_config_defaults(&cfg, NULL) == -1);
    host_register(&host, &cfg);

    /* An invalid grid has no pool. */
    bad_grid = grid;
    bad_grid.n_bins += 1;
    CHECK(ulcnet_prepost_config_defaults(&cfg, &bad_grid) == -1);
    CHECK(ulcnet_prepost_config_defaults(&cfg, &grid) == 0);
    host_register(&host, &cfg);
    cfg.grid = bad_grid;
    CHECK(ulcnet_prepost_get_mem_size(&cfg) == 0u);
    cfg.grid = grid;

    /* D outside [MIN_D, MAX_D]. */
    bad_grid = grid;
    bad_grid.delay_depth = ULCNET_GRID_MIN_D - 1;
    cfg.grid = bad_grid;
    CHECK(ulcnet_prepost_get_mem_size(&cfg) == 0u);
    bad_grid.delay_depth = ULCNET_GRID_MAX_D + 1;
    cfg.grid = bad_grid;
    CHECK(ulcnet_prepost_get_mem_size(&cfg) == 0u);
    bad_grid.delay_depth = 0;
    cfg.grid = bad_grid;
    CHECK(ulcnet_prepost_get_mem_size(&cfg) == 0u);
    CHECK(ulcnet_prepost_config_defaults(&cfg, &bad_grid) == -1);
    /* Both ends of the range are accepted. */
    edge = grid_with_depth(ULCNET_GRID_MIN_D);
    CHECK(edge.n_fft != 0 && ulcnet_prepost_config_defaults(&cfg, &edge) == 0);
    CHECK(pool_req(&cfg, &req) == 0);
    edge = grid_with_depth(ULCNET_GRID_MAX_D);
    CHECK(edge.n_fft != 0 && ulcnet_prepost_config_defaults(&cfg, &edge) == 0);
    CHECK(pool_req(&cfg, &req) == 0);

    /* _init: NULL pool, undersized pool, misaligned pool. */
    CHECK(ulcnet_prepost_config_defaults(&cfg, &grid) == 0);
    host_register(&host, &cfg);
    CHECK(pool_req(&cfg, &req) == 0);
    pool = alloc_aligned(req.alignment, (size_t)req.bytes + req.alignment);
    CHECK(pool != NULL);
    CHECK(ulcnet_prepost_init(&cfg, NULL, (size_t)req.bytes) == NULL);
    CHECK(ulcnet_prepost_init(&cfg, pool, (size_t)req.bytes - 1u) == NULL);
    CHECK(ulcnet_prepost_init(&cfg, (unsigned char *)pool + 1,
                               (size_t)req.bytes) == NULL);
    CHECK(ulcnet_prepost_init(&cfg, pool, (size_t)req.bytes) != NULL);

    /* The per-frame calls refuse NULL, a bad slot and an event at one frame, and change nothing. */
    {
        UlcnetPrepost *p = ulcnet_prepost_init(&cfg, pool, (size_t)req.bytes);
        UlcnetPrepostInputs inputs;
        UlcnetPrepostOutputs outputs;
        static float got_re[BINS_MAX], got_im[BINS_MAX];
        const uint32_t generation = p ? ulcnet_prepost_state_generation(p) : 0u;
        CHECK(p != NULL);
        CHECK(ulcnet_prepost_pre_frame(NULL, 0, specs[0].er, specs[0].ei,
                                       specs[0].fr, specs[0].fi, 0) == ULCNET_PREPOST_ERR_ARG);
        CHECK(ulcnet_prepost_pre_frame(p, 0, NULL, specs[0].ei,
                                       specs[0].fr, specs[0].fi, 0) == ULCNET_PREPOST_ERR_ARG);
        CHECK(ulcnet_prepost_pre_frame(p, 0, specs[0].er, specs[0].ei,
                                       specs[0].fr, NULL, 0) == ULCNET_PREPOST_ERR_ARG);
        CHECK(ulcnet_prepost_pre_frame(p, 1, specs[0].er, specs[0].ei,
                                       specs[0].fr, specs[0].fi, 0) == ULCNET_PREPOST_ERR_ARG);
        CHECK(ulcnet_prepost_pre_frame(p, -1, specs[0].er, specs[0].ei,
                                       specs[0].fr, specs[0].fi, 0) == ULCNET_PREPOST_ERR_ARG);
        CHECK(ulcnet_prepost_pre_frame(p, 0, specs[0].er, specs[0].ei,
                                       specs[0].fr, specs[0].fi, 1) == ULCNET_PREPOST_ERR_ARG);
        CHECK(ulcnet_prepost_views(NULL, &inputs, &outputs) == -1);
        CHECK(ulcnet_prepost_views(p, NULL, &outputs) == -1);
        CHECK(ulcnet_prepost_validate_run(NULL) == -1);
        CHECK(ulcnet_prepost_post_frame(NULL, 0, got_re, got_im) == ULCNET_PREPOST_ERR_ARG);
        CHECK(ulcnet_prepost_post_frame(p, 1, got_re, got_im) == ULCNET_PREPOST_ERR_ARG);
        CHECK(ulcnet_prepost_post_frame(p, 0, NULL, got_im) == ULCNET_PREPOST_ERR_ARG);
        ulcnet_prepost_zero_state(NULL);
        CHECK(ulcnet_prepost_state_generation(p) == generation);
    }

    free(pool);
    return 0;
}

/* ---- reset: state really cleared ------------------------------------- */

static int case_reset(void) {
    UlcnetPrepost *p;
    static Host host;
    void *pool;

    p = class_make(&host, &pool, NULL);
    CHECK(p != NULL);

    CHECK(drive_spec(p, 0, SHORT_HOPS, outs_a) == 0);
    /* Without the reset the second run continues from a warm state, so this
     * comparison has teeth: assert that it does NOT match first. */
    CHECK(drive_spec(p, 0, SHORT_HOPS, outs_b) == 0);
    CHECK(!outs_identical(outs_a, outs_b, SHORT_HOPS));

    CHECK(ulcnet_prepost_state_generation(p) == 1u);
    CHECK(ulcnet_prepost_state_generation(NULL) == 0u);
    ulcnet_prepost_reset(p);
    CHECK(ulcnet_prepost_state_generation(p) == 2u);
    /* One inference per spectrum, from the very first hop. */
    ulcnet_prepost_reset(p);
    CHECK(ulcnet_prepost_state_generation(p) == 3u);
    CHECK(drive_spec(p, 0, SHORT_HOPS, outs_b) == 0);
    CHECK(outs_identical(outs_a, outs_b, SHORT_HOPS));

    /* A reset between the features and the run of one hop restarts the state; the next full hop is the first one again. */
    {
        UlLife life;
        UlcnetPrepostInputs inputs;
        UlcnetPrepostOutputs outputs;
        CHECK(ul_life_init(&life, p) == 0);
        CHECK(ul_life_pre(&life, specs[0].er, specs[0].ei, specs[0].fr, specs[0].fi, NULL) == 1);
        CHECK(ul_life_views(&life, &inputs, &outputs) == 0);
        ulcnet_prepost_reset(p);
        ul_life_free(&life);
        CHECK(drive_spec(p, 0, SHORT_HOPS, outs_b) == 0);
        CHECK(outs_identical(outs_a, outs_b, SHORT_HOPS));
    }

    free(pool);
    return 0;
}

/* ---- frame: the per-frame functions ---------------------------------- */

#define STATE_ZERO(host) (all_zero((host).key, (size_t)STATE_CHANNELS * D * FEATURE) && \
                          all_zero((host).value, (size_t)STATE_CHANNELS * D * FEATURE) && \
                          all_zero((host).logit, (size_t)STATE_CHANNELS * STATE_SCORE_FRAMES * D) && \
                          all_zero((host).gru, (size_t)STATE_GRU_ROWS * STATE_GRU_HIDDEN))

static int all_zero(const float *v, size_t n) {
    size_t i;
    for (i = 0; i < n; ++i) if (v[i] != 0.0f) return 0;
    return 1;
}

static int case_frame(void) {
    static Host host;
    static float re[BINS_MAX], im[BINS_MAX], keep_re[BINS_MAX], keep_im[BINS_MAX];
    UlcnetPrepost *p;
    void *pool;
    UlLife life;
    UlcnetPrepostInputs inputs;
    UlcnetPrepostOutputs outputs;
    uint32_t gen;
    size_t i;

    p = class_make(&host, &pool, NULL);
    CHECK(p != NULL && ul_life_init(&life, p) == 0);
    CHECK(drive_spec(p, 0, 3, outs_a) == 0);
    CHECK(!STATE_ZERO(host));

    /* views is idempotent: a second call hands out the same tensors and a clean NaN mask again. */
    CHECK(ul_life_pre(&life, specs[3].er, specs[3].ei, specs[3].fr, specs[3].fi, NULL) == 1);
    CHECK(ul_life_views(&life, &inputs, &outputs) == 0);
    CHECK(fake_run(NULL, &inputs, &outputs) == 0);
    CHECK(!isnan(outputs.output[0]));
    {
        UlcnetPrepostInputs again_in;
        UlcnetPrepostOutputs again_out;
        CHECK(ulcnet_prepost_views(p, &again_in, &again_out) == 0);
        CHECK(again_out.output == outputs.output && again_in.error_mag == inputs.error_mag &&
              again_in.key_history == inputs.key_history);
        for (i = 0; i < again_out.spectrum_ri_elements; ++i) CHECK(isnan(again_out.output[i]));
    }

    /* A run that left the mask unwritten is refused: state zeroed in the registered buffers, generation + 1 once. */
    gen = ulcnet_prepost_state_generation(p);
    CHECK(ulcnet_prepost_validate_run(p) == ULCNET_PREPOST_ERR_NONFINITE);
    CHECK(ulcnet_prepost_state_generation(p) == gen + 1u && STATE_ZERO(host));

    /* A finished run is accepted and writes nothing: no restart, state as the accelerator left it. */
    CHECK(drive_spec(p, 4, 1, outs_a) == 0);
    gen = ulcnet_prepost_state_generation(p);
    CHECK(!STATE_ZERO(host));
    CHECK(ul_life_pre(&life, specs[5].er, specs[5].ei, specs[5].fr, specs[5].fi, NULL) == 1);
    CHECK(ul_life_views(&life, &inputs, &outputs) == 0);
    CHECK(fake_run(NULL, &inputs, &outputs) == 0);
    CHECK(ulcnet_prepost_validate_run(p) == 0 && ulcnet_prepost_state_generation(p) == gen && !STATE_ZERO(host));

    /* post_frame: a slot outside the call is refused with out untouched; a mask that overflows the inverse power is
     * -2 and moves neither the state nor the generation (the caller restarts once per run). */
    for (i = 0; i < BINS; ++i) { re[i] = keep_re[i] = 7.0f; im[i] = keep_im[i] = 8.0f; }
    CHECK(ulcnet_prepost_post_frame(p, 1, re, im) == ULCNET_PREPOST_ERR_ARG);
    CHECK(identical(re, keep_re, BINS) && identical(im, keep_im, BINS));
    CHECK(ulcnet_prepost_post_frame(p, 0, re, im) == ULCNET_PREPOST_OK);
    outputs.output[1] = 3.0e30f;
    CHECK(ulcnet_prepost_validate_run(p) == 0);
    CHECK(ulcnet_prepost_post_frame(p, 0, re, im) == ULCNET_PREPOST_ERR_NONFINITE);
    CHECK(ulcnet_prepost_state_generation(p) == gen && !STATE_ZERO(host));
    ulcnet_prepost_zero_state(p);
    CHECK(ulcnet_prepost_state_generation(p) == gen + 1u && STATE_ZERO(host));

    /* The next hop starts from zero state: it equals a fresh instance's hop. */
    {
        static Host fresh_host;
        void *fresh_pool;
        UlcnetPrepost *fresh = class_make(&fresh_host, &fresh_pool, NULL);
        CHECK(fresh != NULL);
        CHECK(drive_spec(p, 6, 1, outs_a) == 0 && drive_spec(fresh, 6, 1, outs_b) == 0);
        CHECK(outs_identical(outs_a, outs_b, 1));
        CHECK(!identical(outs_a[0].re, specs[6].er, BINS));
        free(fresh_pool);
    }

    ul_life_free(&life);
    free(pool);
    return 0;
}


/* ---- board: nothing registered, the accelerator owns the state ------- */

#define FENCE 64u

/* The state views of a board instance are empty on both sides. */
static int views_empty(const UlcnetPrepostInputs *in, const UlcnetPrepostOutputs *out) {
    return !in->key_history && !in->value_history && !in->logit_history && !in->h_gru &&
           !in->key_history_elements && !in->value_history_elements &&
           !in->logit_history_elements && !in->h_gru_elements &&
           !out->key_history_out && !out->value_history_out && !out->logit_history_out &&
           !out->h_gru_out && !out->key_history_elements && !out->value_history_elements &&
           !out->logit_history_elements && !out->h_gru_elements;
}

/* One hop through a head-only stand-in (the mask depends on the hop only): returns finish's
 * status, or 2 when the boundary itself is wrong. `poison` leaves one mask element NaN. */
static int head_hop(UlLife *life, int hop, int empty, int poison) {
    UlcnetPrepostInputs in;
    UlcnetPrepostOutputs out;
    size_t i;
    if (ul_life_pre(life, specs[hop].er, specs[hop].ei, specs[hop].fr, specs[hop].fi, NULL) != 1) return 2;
    if (ul_life_views(life, &in, &out) != 0) return 2;
    if (out.spectrum_ri_elements != 2u * BINS || !isnan(out.output[0]) ||
        !isnan(out.output[2u * BINS - 1u])) return 2;
    if (empty && !views_empty(&in, &out)) return 2;
    for (i = 0; i < BINS; ++i) {
        out.output[i] = 0.5f + 0.25f * sinf((float)(i + (size_t)hop));
        out.output[BINS + i] = 0.125f * cosf((float)(i + (size_t)hop));
    }
    if (poison) out.output[BINS / 2u] = NAN;
    return ul_life_finish(life);
}

static int fences_intact(const unsigned char *raw, size_t bytes) {
    return bytes_are(raw, FENCE, 0xa5u) && bytes_are(raw + FENCE + bytes, FENCE, 0xa5u);
}

static int case_board(void) {
    UlcnetPrepostConfig cfg;
    PoolReq req;
    UlcnetPrepost *board, *twin;
    UlLife board_life, twin_life;
    static Host host;
    static HopOut got[4], ref[4];
    void *twin_pool;
    unsigned char *raw;
    size_t bytes;

    CHECK(ulcnet_prepost_config_defaults(&cfg, &grid) == 0);   /* nothing registered */
    CHECK(pool_req(&cfg, &req) == 0);
    bytes = (size_t)req.bytes;
    raw = (unsigned char *)alloc_aligned(req.alignment, bytes + 2u * FENCE);
    CHECK(raw != NULL);
    memset(raw, 0xa5, bytes + 2u * FENCE);
    board = ulcnet_prepost_init(&cfg, raw + FENCE, bytes);
    CHECK(board != NULL);
    /* The same hops through a float host with registered state: the signal path is the same. */
    twin = class_make(&host, &twin_pool, NULL);
    CHECK(twin != NULL);
    CHECK(ulcnet_prepost_state_generation(board) == 1u);
    CHECK(ulcnet_prepost_state_generation(twin) == 1u);
    CHECK(ul_life_init(&board_life, board) == 0 && ul_life_init(&twin_life, twin) == 0);

    /* Two healthy hops. */
    CHECK(head_hop(&board_life, 0, 1, 0) == 0 && head_hop(&twin_life, 0, 0, 0) == 0);
    ul_life_out(&board_life, got[0].re, got[0].im);
    ul_life_out(&twin_life, ref[0].re, ref[0].im);
    CHECK(head_hop(&board_life, 1, 1, 0) == 0 && head_hop(&twin_life, 1, 0, 0) == 0);
    ul_life_out(&board_life, got[1].re, got[1].im);
    ul_life_out(&twin_life, ref[1].re, ref[1].im);
    CHECK(outs_identical(got, ref, 2));
    CHECK(!identical(got[0].re, got[1].re, BINS) && !identical(got[0].re, specs[0].er, BINS));
    CHECK(ulcnet_prepost_state_generation(board) == 1u && fences_intact(raw, bytes));

    /* A non-finite mask: refused, the generation moves by exactly one (nothing registered
     * included), the hop is the error spectrum. */
    CHECK(head_hop(&board_life, 2, 1, 1) == -1 && head_hop(&twin_life, 2, 0, 1) == -1);
    CHECK(ulcnet_prepost_state_generation(board) == 2u);
    CHECK(ulcnet_prepost_state_generation(twin) == 2u);
    ul_life_out(&board_life, got[2].re, got[2].im);
    CHECK(identical(got[2].re, specs[2].er, BINS) && identical(got[2].im, specs[2].ei, BINS));
    CHECK(ulcnet_prepost_state_generation(board) == 2u && fences_intact(raw, bytes));

    /* The next hop recovers and matches the float host again. */
    CHECK(head_hop(&board_life, 3, 1, 0) == 0 && head_hop(&twin_life, 3, 0, 0) == 0);
    ul_life_out(&board_life, got[3].re, got[3].im);
    ul_life_out(&twin_life, ref[3].re, ref[3].im);
    CHECK(identical(got[3].re, ref[3].re, BINS) && identical(got[3].im, ref[3].im, BINS));
    CHECK(!identical(got[3].re, specs[3].er, BINS));
    CHECK(ulcnet_prepost_state_generation(board) == 2u && fences_intact(raw, bytes));

    ul_life_free(&board_life);
    ul_life_free(&twin_life);
    free(raw);
    free(twin_pool);
    return 0;
}

/* ---- registration: all four pairs or none ----------------------------- */

typedef struct Pair { float **pointer; size_t *count; } Pair;

static void pairs_of(UlcnetPrepostConfig *cfg, Pair pairs[4]) {
    pairs[0] = (Pair){ &cfg->key_history, &cfg->key_history_elements };
    pairs[1] = (Pair){ &cfg->value_history, &cfg->value_history_elements };
    pairs[2] = (Pair){ &cfg->logit_history, &cfg->logit_history_elements };
    pairs[3] = (Pair){ &cfg->h_gru, &cfg->h_gru_elements };
}

/* shape 0: only pair k; 1: pair k pointer without count; 2: pair k count without pointer; 3: all but pair k. */
static void partial_registration(UlcnetPrepostConfig *cfg, int shape, int k) {
    Pair pairs[4];
    int j;
    pairs_of(cfg, pairs);
    for (j = 0; j < 4; ++j) {
        const int mine = j == k;
        if (shape == 1 && mine) *pairs[j].count = 0u;
        else if (shape == 2 && mine) *pairs[j].pointer = NULL;
        else if ((shape == 0 && !mine) || (shape == 3 && mine)) {
            *pairs[j].pointer = NULL;
            *pairs[j].count = 0u;
        }
    }
}

/* Every entry refuses with its documented status and changes nothing. */
static int registration_refused(const UlcnetPrepostConfig *cfg, void *pool, size_t bytes,
                                const Host *live, const Host *snapshot) {
    return ulcnet_prepost_get_mem_size(cfg) == 0u &&
           ulcnet_registration_check(cfg->key_history, cfg->key_history_elements, cfg->value_history,
                                     cfg->value_history_elements, cfg->logit_history, cfg->logit_history_elements,
                                     cfg->h_gru, cfg->h_gru_elements) == -1 &&
           ulcnet_prepost_init(cfg, pool, bytes) == NULL &&
           bytes_are(pool, bytes, 0xa5u) && memcmp(live, snapshot, sizeof *live) == 0;
}

static int case_registration(void) {
    UlcnetPrepostConfig full, none, cfg;
    PoolReq req, req_none;
    static Host host, snapshot;
    UlcnetPrepost *p;
    void *pool;
    size_t bytes;
    int shape, k;

    CHECK(ulcnet_prepost_config_defaults(&full, &grid) == 0);
    none = full;
    host_make(&host);
    host_register(&host, &full);
    /* The two accepted extremes first: the registration is not in the pool size. */
    CHECK(ulcnet_registration_check(full.key_history, full.key_history_elements, full.value_history,
                                    full.value_history_elements, full.logit_history, full.logit_history_elements,
                                    full.h_gru, full.h_gru_elements) == 0);
    CHECK(ulcnet_registration_check(NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u) == 0);
    CHECK(ulcnet_registration_check(host.key, (size_t)-1 / 2u, host.value, 1u, host.logit, 1u, host.gru, 1u) == -1);
    CHECK(pool_req(&full, &req) == 0);
    CHECK(pool_req(&none, &req_none) == 0);
    CHECK(memcmp(&req, &req_none, sizeof req) == 0);
    bytes = (size_t)req.bytes;
    pool = alloc_aligned(req.alignment, bytes);
    CHECK(pool != NULL);
    memset(pool, 0xa5, bytes);
    snapshot = host;

    for (shape = 0; shape < 4; ++shape) {
        for (k = 0; k < 4; ++k) {
            cfg = full;
            partial_registration(&cfg, shape, k);
            CHECK(registration_refused(&cfg, pool, bytes, &host, &snapshot));
        }
    }

    /* The full registration is accepted afterwards: buffers zeroed, generation 1, a frame runs. */
    p = ulcnet_prepost_init(&full, pool, bytes);
    CHECK(p != NULL);
    CHECK(bytes_are(host.key, full.key_history_elements * sizeof(float), 0u));
    CHECK(bytes_are(host.gru, full.h_gru_elements * sizeof(float), 0u));
    CHECK(ulcnet_prepost_state_generation(p) == 1u);
    CHECK(drive_spec(p, 0, 3, outs_a) == 0);
    CHECK(!bytes_are(host.gru, full.h_gru_elements * sizeof(float), 0u));
    free(pool);
    return 0;
}

/* ---- grid: ulcnet_grid_make / ulcnet_grid_validate -------------------- */

/* A refused _make returns the status and leaves the grid unchanged. */
#define MAKE_REFUSED(status, ...) do { \
    const UlcnetGridSpec refused_spec = { __VA_ARGS__, .frames_per_call = 1 }; \
    UlcnetGrid refused_out, refused_guard; \
    memset(&refused_out, 0xa5, sizeof refused_out); \
    refused_guard = refused_out; \
    CHECK(ulcnet_grid_make(&refused_spec, &refused_out) == (status)); \
    CHECK(memcmp(&refused_out, &refused_guard, sizeof refused_out) == 0); \
} while (0)

#define VALIDATE_AS(status, field, value) do { \
    UlcnetGrid bent = made; \
    bent.field = (value); \
    CHECK(ulcnet_grid_validate(&bent) == (status)); \
} while (0)

static int audiolib_builds(int n_fft) {
    AcStftConfig sc;
    ac_stft_config_default(&sc, n_fft);
    return ac_stft_get_mem_size(&sc) != 0u;
}

static int case_grid(void) {
    static const int bad_fft[] = { 0, -512, 8, 513, 1000, 16384 };
    UlcnetGridSpec spec = { .sample_rate = 16000, .n_fft = 512, .delay_depth = D, .frames_per_call = 1 };
    UlcnetGrid made;
    size_t i;

    /* Accepted, both ends of the depth range included; the derived fields are the rule. */
    CHECK(audiolib_builds(512) && audiolib_builds(1024));
    CHECK(ulcnet_grid_make(&spec, &made) == ULCNET_GRID_OK);
    CHECK(made.sample_rate == 16000 && made.n_fft == 512 && made.hop == 256 &&
          made.n_bins == 257 && made.delay_depth == D);
    spec.n_fft = 1024;
    spec.delay_depth = ULCNET_GRID_MIN_D;
    CHECK(ulcnet_grid_make(&spec, &made) == ULCNET_GRID_OK);
    CHECK(made.hop == 512 && made.n_bins == 513 && made.delay_depth == ULCNET_GRID_MIN_D);
    spec.delay_depth = ULCNET_GRID_MAX_D;
    CHECK(ulcnet_grid_make(&spec, &made) == ULCNET_GRID_OK);
    CHECK(made.delay_depth == ULCNET_GRID_MAX_D);

    CHECK(ulcnet_grid_make(&spec, NULL) == ULCNET_GRID_ERR_NULL);
    MAKE_REFUSED(ULCNET_GRID_ERR_SAMPLE_RATE, .sample_rate = 0, .n_fft = 512, .delay_depth = D);
    MAKE_REFUSED(ULCNET_GRID_ERR_SAMPLE_RATE, .sample_rate = -16000, .n_fft = 512, .delay_depth = D);
    for (i = 0; i < sizeof bad_fft / sizeof bad_fft[0]; ++i) {
        CHECK(!audiolib_builds(bad_fft[i]));
        MAKE_REFUSED(ULCNET_GRID_ERR_N_FFT, .sample_rate = 16000, .n_fft = bad_fft[i],
                     .delay_depth = D);
    }
    MAKE_REFUSED(ULCNET_GRID_ERR_DELAY_DEPTH, .sample_rate = 16000, .n_fft = 512,
                 .delay_depth = ULCNET_GRID_MIN_D - 1);
    MAKE_REFUSED(ULCNET_GRID_ERR_DELAY_DEPTH, .sample_rate = 16000, .n_fft = 512,
                 .delay_depth = ULCNET_GRID_MAX_D + 1);
    MAKE_REFUSED(ULCNET_GRID_ERR_DELAY_DEPTH, .sample_rate = 16000, .n_fft = 512, .delay_depth = 0);
    /* frames_per_call: [1, ULCNET_MODEL_MAX_FRAMES_PER_CALL], checked after the depth. */
    spec.n_fft = 512; spec.delay_depth = D;
    spec.frames_per_call = 0;
    CHECK(ulcnet_grid_make(&spec, &made) == ULCNET_GRID_ERR_FRAMES_PER_CALL);
    spec.frames_per_call = ULCNET_MODEL_MAX_FRAMES_PER_CALL + 1;
    CHECK(ulcnet_grid_make(&spec, &made) == ULCNET_GRID_ERR_FRAMES_PER_CALL);
    spec.frames_per_call = ULCNET_MODEL_MAX_FRAMES_PER_CALL;
    CHECK(ulcnet_grid_make(&spec, &made) == ULCNET_GRID_OK && made.frames_per_call == ULCNET_MODEL_MAX_FRAMES_PER_CALL);
    spec.frames_per_call = 1;
        /* The first failing check wins: sample rate, then n_fft, then the depth. */
    MAKE_REFUSED(ULCNET_GRID_ERR_SAMPLE_RATE, .sample_rate = 0, .n_fft = 0, .delay_depth = 0);
    MAKE_REFUSED(ULCNET_GRID_ERR_N_FFT, .sample_rate = 16000, .n_fft = 0, .delay_depth = 0);
    {
        UlcnetGrid untouched;
        memset(&untouched, 0xa5, sizeof untouched);
        made = untouched;
        CHECK(ulcnet_grid_make(NULL, &made) == ULCNET_GRID_ERR_NULL);
        CHECK(memcmp(&made, &untouched, sizeof made) == 0);
    }

    /* _validate: the same checks, then hop and n_bins must be what _make derives. */
    spec.n_fft = 512;
    spec.delay_depth = D;
    CHECK(ulcnet_grid_make(&spec, &made) == ULCNET_GRID_OK);
    CHECK(ulcnet_grid_validate(&made) == ULCNET_GRID_OK);
    CHECK(ulcnet_grid_validate(NULL) == ULCNET_GRID_ERR_NULL);
    VALIDATE_AS(ULCNET_GRID_ERR_SAMPLE_RATE, sample_rate, 0);
    VALIDATE_AS(ULCNET_GRID_ERR_N_FFT, n_fft, 0);
    VALIDATE_AS(ULCNET_GRID_ERR_N_FFT, n_fft, 513);
    VALIDATE_AS(ULCNET_GRID_ERR_DELAY_DEPTH, delay_depth, ULCNET_GRID_MIN_D - 1);
    VALIDATE_AS(ULCNET_GRID_ERR_DELAY_DEPTH, delay_depth, ULCNET_GRID_MAX_D + 1);
    VALIDATE_AS(ULCNET_GRID_ERR_FRAMES_PER_CALL, frames_per_call, 0);
    VALIDATE_AS(ULCNET_GRID_ERR_FRAMES_PER_CALL, frames_per_call, ULCNET_MODEL_MAX_FRAMES_PER_CALL + 1);
    VALIDATE_AS(ULCNET_GRID_ERR_INCONSISTENT, hop, made.hop + 1);
    VALIDATE_AS(ULCNET_GRID_ERR_INCONSISTENT, hop, made.n_fft);
    VALIDATE_AS(ULCNET_GRID_ERR_INCONSISTENT, n_bins, made.n_bins + 1);
    VALIDATE_AS(ULCNET_GRID_ERR_INCONSISTENT, n_bins, made.n_bins - 1);
    /* every status has a text; an unknown one too */
    for (i = 0; i < 8u; ++i) {
        const char *text = ulcnet_grid_status_text(-(int)i);
        CHECK(text != NULL && text[0] != 0 && (i == 7u) == (strcmp(text, "unknown status") == 0));
    }
    CHECK(strcmp(ulcnet_grid_status_text(ULCNET_GRID_OK), "ok") == 0 && ulcnet_grid_status_text(5) != NULL);
    return 0;
}

int main(int argc, char **argv) {
    void *fft_mem = NULL;
    FftHandle *fft;
    int status;
    int sample_rate = 0, n_fft = 0;

    if (argc != 3 || sscanf(argv[2], "grid=%d,%d", &sample_rate, &n_fft) != 2) {
        fprintf(stderr, "usage: %s <case> grid=<sample rate>,<n_fft>\n", argv[0]);
        return 2;
    }
    {
        const UlcnetGridSpec spec = { .sample_rate = sample_rate, .n_fft = n_fft,
                                      .delay_depth = D, .frames_per_call = 1 };
        CHECK(ulcnet_grid_make(&spec, &grid) == ULCNET_GRID_OK);
    }
    CHECK(grid.n_bins <= BINS_MAX && grid.hop <= HOP_MAX && FEATURE <= TA_MAX);
    ac_window_build(window, N_FFT);
    fill_pcm(pcm_error, pcm_far, (int)(HOPS * HOP));
    fft = make_fft(N_FFT, &fft_mem);
    CHECK(fft != NULL);
    CHECK(build_specs() == 0);

    if (strcmp(argv[1], "equiv") == 0)          status = case_equiv(fft);
    else if (strcmp(argv[1], "poolsize") == 0)  status = case_poolsize();
    else if (strcmp(argv[1], "lifecycle") == 0) status = case_lifecycle();
    else if (strcmp(argv[1], "reject") == 0)    status = case_reject();
    else if (strcmp(argv[1], "reset") == 0)     status = case_reset();
    else if (strcmp(argv[1], "frame") == 0)     status = case_frame();
    else if (strcmp(argv[1], "board") == 0)     status = case_board();
    else if (strcmp(argv[1], "registration") == 0) status = case_registration();
    else if (strcmp(argv[1], "grid") == 0)      status = case_grid();
    else {
        fprintf(stderr, "unknown case: %s\n", argv[1]);
        status = 2;
    }
    free(fft_mem);
    return status;
}
'''


@pytest.fixture(scope='module')
def audio_common_lib():
    """audiolib's NE10 static lib (the default backend),
    built and located the way the other C tests document it."""
    if shutil.which('make') is None:
        pytest.skip('no make available')
    subprocess.run(
        ['make', '-s', '-C', _AC_DIR, 'BACKEND=ne10', 'lib'],
        check=True, capture_output=True,
    )
    out = subprocess.run(
        ['make', '-s', '-C', _AC_DIR, 'BACKEND=ne10', 'print-lib-path'],
        check=True, capture_output=True, text=True,
    )
    lib = out.stdout.strip().splitlines()[-1]
    assert os.path.isfile(lib), lib
    return lib


def _build_driver(tmp_path_factory, audio_common_lib, name, *flags):
    cc = shutil.which('cc') or shutil.which('gcc') or shutil.which('clang')
    if cc is None:
        pytest.skip('no C compiler available')
    work = tmp_path_factory.mktemp(name)
    source = work / 'driver.c'
    source.write_text(_DRIVER, encoding='utf-8')
    executable = work / 'driver'
    subprocess.run(
        [cc, '-O2', '-std=c11',
         '-Wall', '-Wextra', '-Wpedantic', '-Werror', '-ffp-contract=off', *flags,
         '-I', _ULCNET_DIR, '-I', _THIS_DIR, '-I', _AC_INCLUDE, '-I', _AC_DIR, str(source),
         *[os.path.join(_ULCNET_DIR, unit) for unit in _SOURCES],
         audio_common_lib, '-lm', '-o', str(executable)],
        check=True, capture_output=True,
    )
    return executable


@pytest.fixture(scope='module')
def driver(tmp_path_factory, audio_common_lib):
    """One executable for every case: the class plus the three TUs it
    composes, compiled at the house flags with -Werror."""
    return _build_driver(tmp_path_factory, audio_common_lib, 'ulcnet_prepost_c')


@pytest.fixture(scope='module')
def driver_scalar(tmp_path_factory, audio_common_lib):
    """The same driver with the SIMD kernels forced to their scalar twins."""
    return _build_driver(tmp_path_factory, audio_common_lib,
                         'ulcnet_prepost_c_scalar', '-DSIMD_KERNELS_FORCE_SCALAR')


def _run(driver, case, grid=_GRID_16K):
    done = subprocess.run([str(driver), case, grid], capture_output=True,
                          text=True)
    assert done.returncode == 0, (
        'case %s (%s) failed (rc=%d)\n%s' % (case, grid, done.returncode,
                                             done.stderr))
    return done.stdout


@pytest.mark.parametrize('grid', [_GRID_16K, _GRID_48K])
def test_class_matches_the_hand_composed_path(driver, grid):
    """The class vs analysis + the front end, a stand-in accelerator, the back end and synthesis wired up
    by hand, byte-identical over 400 hops, on the shipped grid and a second
    one. The same case pins the framing claim: audiolib's rolling analysis is
    the hand-written reference bit for bit, and the centered analysis's last
    frame per hop is bit-identical to the rolling frame."""
    assert 'pool: class' in _run(driver, 'equiv', grid)


def test_pool_follows_the_grid_not_d(driver):
    """The pool size depends on the grid, not on D: another sample rate keeps
    it, another n_fft moves it, and an instance in exactly that pool is zeroed."""
    stdout = _run(driver, 'poolsize')
    assert 'pool =' in stdout


def test_pool_instances_agree_and_rerun_after_reset(driver):
    """Two pool instances of one config produce identical output, an instance
    reruns identically after a reset, and the accessors are NULL-safe."""
    _run(driver, 'lifecycle')


def test_reject_first_validation(driver):
    """_get_mem_size / _init refuse NULLs, an inconsistent grid, a D outside
    [MIN_D, MAX_D] and an undersized or misaligned pool; the per-frame calls refuse NULL, a bad slot and an event at one frame."""
    _run(driver, 'reject')


def test_reset_clears_state(driver):
    """N hops, reset, the same N hops again -> byte-identical. Asserted
    against a NO-reset second run first, so the test cannot pass by the
    output being state-independent."""
    _run(driver, 'reset')


def test_per_frame_functions_refuse_misuse_and_report_each_failure(driver):
    """pre_frame / post_frame refuse NULL, a slot outside the call and an
    event at one frame without changing anything; views is idempotent and
    re-NaN-fills the mask; validate_run refuses an unwritten mask (ERR_NONFINITE) with the
    registered state zeroed and the generation moved once; post_frame reports
    a non-finite enhanced bin (-2) and leaves state and generation alone; the
    hop after a restart equals a fresh instance's."""
    _run(driver, 'frame')


@pytest.mark.parametrize('build', ['driver', 'driver_scalar'])
@pytest.mark.parametrize('grid', [_GRID_16K, _GRID_48K])
def test_board_form_nothing_registered_runs_and_counts_restarts(
        request, build, grid):
    """The board configuration: no state registered, the accelerator owns it.
    The state views are empty, the generation starts at 1, a run refused on
    a non-finite mask moves it by exactly one and the hop is the identity, the
    next hop commits again and equals a float host's output, and
    the bytes around the pool are never written. Run on the NEON and the scalar
    build, on both grids."""
    _run(request.getfixturevalue(build), 'board', grid)


def test_state_registration_is_all_or_none(driver):
    """Every partial registration of the four state pairs -- one pair alone,
    all but one, a pointer without a count, a count without a pointer -- is
    refused by _get_mem_size (no pool) and _init, and
    by the model-I/O validator, leaving the pool and the registered buffers
    byte for byte unchanged; the full registration is accepted afterwards
    and runs. Control flow only: no SIMD twin to compare."""
    _run(driver, 'registration')


def test_grid_make_and_validate_report_each_documented_status(driver):
    """ulcnet_grid_make: NULL, sample rate <= 0, an n_fft audiolib's framing
    does not build, a delay depth outside [MIN_D, MAX_D], the first failing
    check winning, the grid untouched on every refusal, both ends of the depth
    range accepted. ulcnet_grid_validate: the same statuses plus a hop or
    n_bins that is not what _make derives."""
    _run(driver, 'grid')
