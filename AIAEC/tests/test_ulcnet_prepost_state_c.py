"""C contract tests for the Align-ULCNet pre/post class over the application's in-place full-window state."""

import os
import shutil
import subprocess

import pytest


_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ULCNET_DIR = os.path.join(os.path.dirname(_THIS_DIR), '..', 'lib', 'aiaec', 'ulcnet')
_AC_DIR = os.path.abspath(os.path.join(
    _THIS_DIR, '..', '..', '..', 'audiolib', 'common'))
_AC_INCLUDE = os.path.join(_AC_DIR, 'include')

_DRIVER = r'''
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include "ulcnet_prepost.h"
#include "ulcnet_process.h"

#define CHECK(x) do { if (!(x)) { \
    fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__, #x); \
    return 1; \
} } while (0)

/* State table of the shipped graph (pinned to the exporter by
 * test_export_streaming_ulcnet.py): the library holds none of it, the host does. */
#define STATE_CHANNELS 32
#define STATE_SCORE_FRAMES 5
#define STATE_GRU_ROWS 4
#define STATE_GRU_HIDDEN 128
#define STATE_TA_BINS(n_bins) (((n_bins) + 9) / 10)

#define DEPTH 8u
#define CHANNELS ((size_t)STATE_CHANNELS)
#define SCORE ((size_t)STATE_SCORE_FRAMES)
#define BINS_MAX 513u
#define TA_MAX 52u

/* The grid under test (run-time): argument grid=<sample rate>,<n_fft>. */
static UlcnetGrid grid;
#define BINS ((size_t)grid.n_bins)
#define FEATURE ((size_t)STATE_TA_BINS(grid.n_bins))

_Alignas(16) static unsigned char pool[1024 * 1024];

static UlcnetGrid grid_with_depth(int depth) {
    const UlcnetGridSpec spec = { .sample_rate = grid.sample_rate,
                                  .n_fft = grid.n_fft, .delay_depth = depth,
                                  .frames_per_call = 1 };
    UlcnetGrid made;
    if (ulcnet_grid_make(&spec, &made) != ULCNET_GRID_OK) made.n_fft = 0;
    return made;
}

/* The application's recurrent state: four buffers filled with NaN, so a pool
 * init that did not zero what it was handed shows up as a non-zero window. */
typedef struct HostState {
    float key[CHANNELS * DEPTH * TA_MAX];
    float value[CHANNELS * DEPTH * TA_MAX];
    float logit[CHANNELS * STATE_SCORE_FRAMES * DEPTH];
    float gru[STATE_GRU_ROWS * STATE_GRU_HIDDEN];
} HostState;

static HostState host;

static void host_make(void) {
    size_t i;
    for (i = 0; i < sizeof host.key / sizeof host.key[0]; ++i) {
        host.key[i] = NAN;
        host.value[i] = NAN;
    }
    for (i = 0; i < sizeof host.logit / sizeof host.logit[0]; ++i) host.logit[i] = NAN;
    for (i = 0; i < sizeof host.gru / sizeof host.gru[0]; ++i) host.gru[i] = NAN;
}

/* Register the four buffers in a config. */
static void host_register(UlcnetPrepostConfig *cfg) {
    const size_t kv = CHANNELS * DEPTH * FEATURE;
    cfg->key_history = host.key; cfg->key_history_elements = kv;
    cfg->value_history = host.value; cfg->value_history_elements = kv;
    cfg->logit_history = host.logit; cfg->logit_history_elements = CHANNELS * SCORE * DEPTH;
    cfg->h_gru = host.gru; cfg->h_gru_elements = STATE_GRU_ROWS * STATE_GRU_HIDDEN;
}

/* Independent formulation of model.py's _signed_power (deliberately NOT
 * copysignf like the implementation, so agreement is a real check). The
 * exponent itself comes from the header contract define, which the Python
 * suite pins against export_onnx.COMPRESSION_EXPONENT. */
static float signed_power_ref(float value, float exponent) {
    float magnitude = powf(fabsf(value), exponent);
    return value < 0.0f ? -magnitude : magnitude;
}

static int all_zero(const float *values, size_t count) {
    size_t index;
    for (index = 0; index < count; ++index)
        if (values[index] != 0.0f) return 0;
    return 1;
}

/* The planar mask the fake accelerator writes: plane 0 real, plane 1
 * imaginary. Dyadic steps keep the values exact; both planes change with
 * `base`, so two frames never share a mask. */
static float mask_re(float base, size_t bin) {
    return 0.5f + 0.0625f * base + 0.0078125f * (float)bin;
}

static float mask_im(float base, size_t bin) {
    return -0.25f + 0.03125f * base + 0.00390625f * (float)bin;
}

/* What the graph computes for one hop, as pure functions of the hop number
 * `base` (1, 2, ...): the new K/V feature, the new logit row, the hidden. */
static float key_now(float base, size_t channel, size_t bin) {
    return base + 100.0f * (float)channel + (float)bin;
}
static float value_now(float base, size_t channel, size_t bin) {
    return base + 10000.0f + 100.0f * (float)channel + (float)bin;
}
static float logit_now(float base, size_t channel, size_t slot) {
    return base + 20000.0f + 100.0f * (float)channel + (float)slot;
}
static float hidden_value(float base, size_t index) {
    return base + 30000.0f + (float)index;
}

/* Stand-in for the accelerator, bound the way the board binds it: every
 * state output IS the memory of its input. It first reads all state inputs
 * into private copies, then computes the next window of each state exactly
 * as the graph does, and only then writes them back:
 *   K/V      X = cat(new, W[:, :, 0:D-1])    newest frame first
 *   logit    X = cat(W[:, :, 1:5], new)      oldest frame first
 *   h_gru    replaced
 * The expectation below does not use this shift code; see expected_*(). */
static void fake_run(const UlcnetPrepostInputs *in,
                     const UlcnetPrepostOutputs *out, float base) {
    static float key_in[CHANNELS * DEPTH * TA_MAX];
    static float value_in[CHANNELS * DEPTH * TA_MAX];
    static float logit_in[CHANNELS * SCORE * DEPTH];
    size_t channel, slot, bin, index;

    memcpy(key_in, in->key_history, in->key_history_elements * sizeof(float));
    memcpy(value_in, in->value_history,
           in->value_history_elements * sizeof(float));
    memcpy(logit_in, in->logit_history,
           in->logit_history_elements * sizeof(float));

    for (index = 0; index < BINS; ++index) {
        out->output[index] = mask_re(base, index);
        out->output[BINS + index] = mask_im(base, index);
    }
    for (channel = 0; channel < CHANNELS; ++channel) {
        float *key = out->key_history_out + channel * DEPTH * FEATURE;
        float *value = out->value_history_out + channel * DEPTH * FEATURE;
        float *logit = out->logit_history_out + channel * SCORE * DEPTH;
        const float *key_old = key_in + channel * DEPTH * FEATURE;
        const float *value_old = value_in + channel * DEPTH * FEATURE;
        const float *logit_old = logit_in + channel * SCORE * DEPTH;
        for (bin = 0; bin < FEATURE; ++bin) {
            key[bin] = key_now(base, channel, bin);
            value[bin] = value_now(base, channel, bin);
        }
        memcpy(key + FEATURE, key_old, (DEPTH - 1u) * FEATURE * sizeof(float));
        memcpy(value + FEATURE, value_old,
               (DEPTH - 1u) * FEATURE * sizeof(float));
        memcpy(logit, logit_old + DEPTH, (SCORE - 1u) * DEPTH * sizeof(float));
        for (slot = 0; slot < DEPTH; ++slot)
            logit[(SCORE - 1u) * DEPTH + slot] = logit_now(base, channel, slot);
    }
    for (index = 0; index < out->h_gru_elements; ++index)
        out->h_gru_out[index] = hidden_value(base, index);
}

/* Window contents by direct indexing on the hop number: slot d of a K/V
 * window after hop `hop` holds the feature of hop `hop - d` (zero before
 * hop 1); frame f of the logit window holds the row of hop `hop - 4 + f`. */
static float expected_key(size_t hop, size_t channel, size_t slot, size_t bin) {
    return hop > slot ? key_now((float)(hop - slot), channel, bin) : 0.0f;
}
static float expected_value(size_t hop, size_t channel, size_t slot,
                            size_t bin) {
    return hop > slot ? value_now((float)(hop - slot), channel, bin) : 0.0f;
}
static float expected_logit(size_t hop, size_t channel, size_t frame,
                            size_t slot) {
    size_t back = SCORE - 1u - frame;
    return hop > back ? logit_now((float)(hop - back), channel, slot) : 0.0f;
}

static int windows_match_after(const UlcnetPrepostInputs *in, size_t hop) {
    size_t channel, slot, bin, frame;
    for (channel = 0; channel < CHANNELS; ++channel) {
        for (slot = 0; slot < DEPTH; ++slot) {
            for (bin = 0; bin < FEATURE; ++bin) {
                size_t at = (channel * DEPTH + slot) * FEATURE + bin;
                if (in->key_history[at] != expected_key(hop, channel, slot, bin))
                    return 0;
                if (in->value_history[at] !=
                    expected_value(hop, channel, slot, bin))
                    return 0;
            }
        }
        for (frame = 0; frame < SCORE; ++frame) {
            for (slot = 0; slot < DEPTH; ++slot) {
                size_t at = (channel * SCORE + frame) * DEPTH + slot;
                if (in->logit_history[at] !=
                    expected_logit(hop, channel, frame, slot))
                    return 0;
            }
        }
    }
    return hop == 0u ? all_zero(in->h_gru, in->h_gru_elements)
                     : in->h_gru[0] == hidden_value((float)hop, 0u);
}

/* One frame through the per-frame functions, as a caller composes them. */
static int prepare_one(UlcnetPrepost *state, const float *error_re, const float *error_im,
                       const float *far_re, const float *far_im, UlcnetPrepostInputs *inputs,
                       UlcnetPrepostOutputs *outputs) {
    if (ulcnet_prepost_pre_frame(state, 0, error_re, error_im, far_re, far_im, 0) != 0) return -1;
    return ulcnet_prepost_views(state, inputs, outputs);
}

/* After the run: validate_run, then post_frame; a non-finite enhanced bin restarts once, as the stream does. */
static int enhance_one(UlcnetPrepost *state, float *enhanced_re, float *enhanced_im) {
    if (ulcnet_prepost_validate_run(state) != ULCNET_PREPOST_OK) return -1;
    if (ulcnet_prepost_post_frame(state, 0, enhanced_re, enhanced_im) != ULCNET_PREPOST_OK) {
        ulcnet_prepost_zero_state(state);
        return -1;
    }
    return 0;
}

/* 1 when all `size` bytes at `p` are zero: a refused descriptor_default leaves no stale field. */
static int bytes_zero(const void *p, size_t size) {
    const unsigned char *b = (const unsigned char *)p;
    size_t k;
    for (k = 0; k < size; ++k) if (b[k] != 0u) return 0;
    return 1;
}

int main(int argc, char **argv) {
    UlcnetModelIoDescriptor d4, d8, d64, invalid;
    UlcnetPrepostConfig c4, c8, c64, bad_cfg;
    size_t r4, r8, r64;
    UlcnetPrepost *state;
    UlcnetPrepostInputs inputs;
    UlcnetPrepostOutputs outputs;
    UlcnetGrid g4, g8, g64, bad_grid;
    float error_re[BINS_MAX], error_im[BINS_MAX];
    float far_re[BINS_MAX], far_im[BINS_MAX];
    float enhanced_re[BINS_MAX];
    float enhanced_im[BINS_MAX];
    const float *key_address, *value_address, *logit_address, *gru_address;
    size_t index;
    size_t hop;
    unsigned int generation;
    int sample_rate = 0, n_fft = 0;

    if (argc != 2 || sscanf(argv[1], "grid=%d,%d", &sample_rate, &n_fft) != 2) return 2;
    {
        const UlcnetGridSpec spec = { .sample_rate = sample_rate, .n_fft = n_fft,
                                      .delay_depth = 8, .frames_per_call = 1 };
        CHECK(ulcnet_grid_make(&spec, &grid) == ULCNET_GRID_OK);
    }
    CHECK(BINS <= BINS_MAX && FEATURE <= TA_MAX);
    g4 = grid_with_depth(4);
    g8 = grid_with_depth(8);
    g64 = grid_with_depth(64);
    CHECK(g4.n_fft != 0 && g8.n_fft != 0 && g64.n_fft != 0);

    for (index = 0; index < BINS; ++index) {
        error_re[index] = (float)index;
        error_im[index] = -(float)index;
        far_re[index] = 1000.0f + (float)index;
        far_im[index] = -1000.0f - (float)index;
        enhanced_re[index] = -7.0f;
        enhanced_im[index] = -8.0f;
    }

    CHECK(ulcnet_model_io_descriptor_default(&g4, &d4) == 0);
    CHECK(ulcnet_model_io_descriptor_default(&g8, &d8) == 0);
    CHECK(ulcnet_model_io_descriptor_default(&g64, &d64) == 0);
    /* D outside the exporter's bounds builds no grid, and an invalid grid builds no descriptor. */
    CHECK(grid_with_depth(1).n_fft == 0);
    CHECK(grid_with_depth(65).n_fft == 0);
    /* A refusal leaves the descriptor zeroed, whatever it held. */
    bad_grid = g8;
    bad_grid.delay_depth = 1;
    memset(&invalid, 0xA5, sizeof invalid);
    CHECK(ulcnet_model_io_descriptor_default(&bad_grid, &invalid) != 0 && bytes_zero(&invalid, sizeof invalid));
    bad_grid = g8;
    bad_grid.n_bins += 1;
    memset(&invalid, 0xA5, sizeof invalid);
    CHECK(ulcnet_model_io_descriptor_default(&bad_grid, &invalid) != 0 && bytes_zero(&invalid, sizeof invalid));
    memset(&invalid, 0xA5, sizeof invalid);
    CHECK(ulcnet_model_io_descriptor_default(NULL, &invalid) != 0 && bytes_zero(&invalid, sizeof invalid));
    CHECK(ulcnet_prepost_config_defaults(&c4, &g4) == 0 && ulcnet_prepost_config_defaults(&c8, &g8) == 0 &&
          ulcnet_prepost_config_defaults(&c64, &g64) == 0);
    host_register(&c4); host_register(&c8); host_register(&c64);
    r4 = ulcnet_prepost_get_mem_size(&c4);
    r8 = ulcnet_prepost_get_mem_size(&c8);
    r64 = ulcnet_prepost_get_mem_size(&c64);
    /* The pool holds the feature tensors and the mask staging only: it follows the
     * grid, not D. */
    CHECK(r4 != 0u && r4 == r8 && r8 == r64);
    CHECK(ULCNET_PREPOST_ALIGNMENT == 16u);
    CHECK(d8.layout_version == 18u);
    CHECK(d8.sample_rate == grid.sample_rate);
    CHECK(d8.fft_size == grid.n_fft);
    CHECK(d8.hop_size == grid.hop);
    CHECK(d8.spectrum_bins == grid.n_bins);
    CHECK(d8.delay_depth == 8);
    /* The five model-interior fields are the model's: zero here, never read. */
    CHECK(d8.ta_channels == 0 && d8.ta_bins == 0 && d8.score_window_frames == 0 &&
          d8.gru_layers == 0 && d8.gru_hidden == 0);

    CHECK(ulcnet_model_io_descriptor_validate(&grid, &d8) == 0);
    invalid = d8;
    ++invalid.layout_version;
    CHECK(ulcnet_model_io_descriptor_validate(&grid, &invalid) != 0);
    invalid = d8;
    ++invalid.spectrum_bins;
    CHECK(ulcnet_model_io_descriptor_validate(&grid, &invalid) != 0);
    invalid = d8;
    invalid.sample_rate += 1;
    CHECK(ulcnet_model_io_descriptor_validate(&grid, &invalid) != 0);
    /* Interior fields are not validated: a graph's own values pass. */
    invalid = d8;
    invalid.ta_bins = 26;
    invalid.score_window_frames = 5;
    invalid.ta_channels = 32;
    invalid.gru_layers = 2;
    invalid.gru_hidden = 128;
    CHECK(ulcnet_model_io_descriptor_validate(&grid, &invalid) == 0);

    /* A descriptor whose hop is not its FFT size's is refused by the validator, the sizing and the init. */
    invalid = d8;
    invalid.hop_size += 1;
    CHECK(ulcnet_model_io_descriptor_validate(&grid, &invalid) != 0);
    bad_cfg = c8;
    bad_cfg.grid.hop += 1;
    CHECK(ulcnet_prepost_get_mem_size(&bad_cfg) == 0u);
    host_make();
    CHECK(ulcnet_prepost_init(&bad_cfg, pool, sizeof(pool)) == NULL);

    host_make();
    CHECK(ulcnet_prepost_init(&c8, pool + 1, sizeof(pool) - 1) == NULL);
    CHECK(ulcnet_prepost_init(&c8, pool, r8 - 1) == NULL);
    state = ulcnet_prepost_init(&c8, pool, r8);
    CHECK(state != NULL);
    CHECK(ulcnet_prepost_grid(state)->delay_depth == 8);

    /* Misuse of the per-frame calls is refused and changes nothing. */
    CHECK(ulcnet_prepost_pre_frame(NULL, 0, error_re, error_im, far_re, far_im, 0) == -1);
    CHECK(ulcnet_prepost_pre_frame(state, 1, error_re, error_im, far_re, far_im, 0) == -1);
    CHECK(ulcnet_prepost_pre_frame(state, -1, error_re, error_im, far_re, far_im, 0) == -1);
    CHECK(ulcnet_prepost_pre_frame(state, 0, error_re, error_im, far_re, NULL, 0) == -1);
    CHECK(ulcnet_prepost_pre_frame(state, 0, error_re, error_im, far_re, far_im, 1) == -1);
    CHECK(ulcnet_prepost_views(NULL, &inputs, &outputs) == -1);
    CHECK(ulcnet_prepost_views(state, NULL, &outputs) == -1);
    CHECK(ulcnet_prepost_validate_run(NULL) == -1);
    CHECK(ulcnet_prepost_post_frame(NULL, 0, enhanced_re, enhanced_im) == -1);
    CHECK(ulcnet_prepost_post_frame(state, 1, enhanced_re, enhanced_im) == -1);
    CHECK(ulcnet_prepost_post_frame(state, 0, NULL, enhanced_im) == -1);

    /* A fresh state has restarted nothing. */
    CHECK(ulcnet_prepost_state_generation(state) == 1u);
    CHECK(ulcnet_prepost_state_generation(NULL) == 0u);

    CHECK(prepare_one(state, error_re, error_im, far_re, far_im,
                                  &inputs, &outputs) == 0);
    CHECK(inputs.spectrum_bins_elements == BINS);
    CHECK(outputs.spectrum_ri_elements == 2u * BINS);
    {
        /* pre_frame() runs the fixed front end: the same fp32 expressions are
         * evaluated here so the values are pinned exactly. */
        float c_re = signed_power_ref(error_re[17],
                                      ULCNET_COMPRESSION_EXP);
        float c_im = signed_power_ref(error_im[17],
                                      ULCNET_COMPRESSION_EXP);
        float f_re = signed_power_ref(far_re[31],
                                      ULCNET_COMPRESSION_EXP);
        float f_im = signed_power_ref(far_im[31],
                                      ULCNET_COMPRESSION_EXP);
        /* cos/sin are checked against the torch-reference formulation
         * (cos/sin of atan2); the implementation uses the mathematically
         * equal normalized direction, so a small tolerance makes this a
         * cross-formulation agreement gate, not an identity. */
        float phase = atan2f(c_im, c_re);
        CHECK(inputs.error_mag[17] ==
              sqrtf(c_re * c_re + c_im * c_im + 1e-12f));
        CHECK(inputs.far_mag[31] ==
              sqrtf(f_re * f_re + f_im * f_im + 1e-12f));
        CHECK(fabsf(inputs.error_cos[17] - cosf(phase)) <= 1e-6f);
        CHECK(fabsf(inputs.error_sin[17] - sinf(phase)) <= 1e-6f);
        /* Zero-vector convention pins atan2(0,0) == 0: bin 0 carries
         * error_re = error_im = 0. */
        CHECK(inputs.error_cos[0] == 1.0f);
        CHECK(inputs.error_sin[0] == 0.0f);
    }
    /* The state views are the registered buffers, whole windows: D frames of K/V,
     * 5 of logit, and ONE hidden tensor. Registration is asserted, so a view that
     * came back NULL cannot pass for an empty window. */
    CHECK(inputs.key_history == host.key && inputs.value_history == host.value);
    CHECK(inputs.logit_history == host.logit && inputs.h_gru == host.gru);
    CHECK(inputs.key_history_elements == CHANNELS * DEPTH * FEATURE);
    CHECK(inputs.value_history_elements == CHANNELS * DEPTH * FEATURE);
    CHECK(inputs.logit_history_elements == CHANNELS * SCORE * DEPTH);
    CHECK(inputs.h_gru_elements == 4u * 128u);
    CHECK(outputs.key_history_elements == inputs.key_history_elements);
    CHECK(outputs.value_history_elements == inputs.value_history_elements);
    CHECK(outputs.logit_history_elements == inputs.logit_history_elements);
    CHECK(outputs.h_gru_elements == inputs.h_gru_elements);
    /* init zeroed the NaN-filled buffers it was handed. */
    CHECK(windows_match_after(&inputs, 0u));
    CHECK(isnan(outputs.output[0]));
    /* Every state tensor is in-place: each output IS its input, at an
     * address that never moves, and views() does not touch the contents. */
    CHECK(outputs.key_history_out == inputs.key_history);
    CHECK(outputs.value_history_out == inputs.value_history);
    CHECK(outputs.logit_history_out == inputs.logit_history);
    CHECK(outputs.h_gru_out == inputs.h_gru);
    key_address = inputs.key_history;
    value_address = inputs.value_history;
    logit_address = inputs.logit_history;
    gru_address = inputs.h_gru;

    /* Over a stream longer than every window, the in-place runtime leaves
     * exactly the windows direct indexing predicts -- K/V newest first, logit
     * oldest first -- at the same addresses. */
    for (hop = 1u; hop <= 3u * DEPTH; ++hop) {
        float base = (float)hop;
        CHECK(prepare_one(state, error_re, error_im, far_re,
                                      far_im, &inputs, &outputs) == 0);
        CHECK(windows_match_after(&inputs, hop - 1u));
        fake_run(&inputs, &outputs, base);
        enhanced_re[0] = -7.0f;
        CHECK(enhance_one(state, enhanced_re, enhanced_im) == 0);
        /* The compressed error is not handed to the graph; pre_frame() keeps
         * it for post_frame(), which multiplies it by the planar mask, then
         * applies the inverse signed power. The reference spells the complex
         * multiply out with unfused fp32 products, as
         * export_onnx.apply_mask_ri does, so every bin must match bit for
         * bit. */
        for (index = 0; index < BINS; ++index) {
            const float c_re = signed_power_ref(
                error_re[index], ULCNET_COMPRESSION_EXP);
            const float c_im = signed_power_ref(
                error_im[index], ULCNET_COMPRESSION_EXP);
            const float m_re = mask_re(base, index);
            const float m_im = mask_im(base, index);
            const float p_rr = c_re * m_re, p_ii = c_im * m_im;
            const float p_ri = c_re * m_im, p_ir = c_im * m_re;
            const float inverse = 1.0f / ULCNET_COMPRESSION_EXP;
            CHECK(enhanced_re[index] ==
                  signed_power_ref(p_rr - p_ii, inverse));
            CHECK(enhanced_im[index] ==
                  signed_power_ref(p_ri + p_ir, inverse));
        }
    }
    CHECK(prepare_one(state, error_re, error_im, far_re, far_im,
                                  &inputs, &outputs) == 0);
    CHECK(windows_match_after(&inputs, 3u * DEPTH));
    CHECK(inputs.key_history == key_address &&
          inputs.value_history == value_address &&
          inputs.logit_history == logit_address && inputs.h_gru == gru_address);
    /* Newest frame first / oldest frame first, spelled out for one channel. */
    CHECK(inputs.key_history[0] == key_now(24.0f, 0u, 0u));
    CHECK(inputs.key_history[FEATURE] == key_now(23.0f, 0u, 0u));
    CHECK(inputs.key_history[(DEPTH - 1u) * FEATURE] ==
          key_now(17.0f, 0u, 0u));
    CHECK(inputs.logit_history[0] == logit_now(20.0f, 0u, 0u));
    CHECK(inputs.logit_history[(SCORE - 1u) * DEPTH] ==
          logit_now(24.0f, 0u, 0u));
    CHECK(ulcnet_prepost_state_generation(state) == 1u);

    /* A partial mask (one element written, the rest still NaN) is
     * refused: the state was already written in place, so every recurrent
     * tensor restarts from zero, and the caller's outputs stay untouched. */
    outputs.output[0] = 7.0f;
    enhanced_re[0] = -7.0f;
    enhanced_im[0] = -8.0f;
    CHECK(enhance_one(state, enhanced_re, enhanced_im) != 0);
    CHECK(enhanced_re[0] == -7.0f && enhanced_im[0] == -8.0f);
    CHECK(ulcnet_prepost_state_generation(state) == 2u);
    CHECK(prepare_one(state, error_re, error_im, far_re, far_im,
                                  &inputs, &outputs) == 0);
    CHECK(all_zero(inputs.key_history, inputs.key_history_elements));
    CHECK(all_zero(inputs.value_history, inputs.value_history_elements));
    CHECK(all_zero(inputs.logit_history, inputs.logit_history_elements));
    CHECK(all_zero(inputs.h_gru, inputs.h_gru_elements));
    CHECK(ulcnet_prepost_state_generation(state) == 2u);

    /* A non-finite value in any ONE tensor the graph just wrote, with every
     * other output healthy, is refused and takes the rest of the state with
     * it: the state cannot be rolled back, so nothing recurrent may survive
     * the frame. Newest key/value slot, newest logit frame, the hidden and
     * the mask each get their own run, and each advances the generation. */
    {
        const size_t key_stride = DEPTH * FEATURE;
        int which;
        for (which = 0; which < 5; ++which) {
            CHECK(prepare_one(state, error_re, error_im, far_re,
                                          far_im, &inputs, &outputs) == 0);
            fake_run(&inputs, &outputs, 4.0f);
            switch (which) {
            case 0: outputs.key_history_out[2u * key_stride] = NAN; break;
            case 1: outputs.value_history_out[31u * key_stride + FEATURE - 1u] =
                        INFINITY;
                    break;
            case 2: outputs.logit_history_out[31u * SCORE * DEPTH +
                                              (SCORE - 1u) * DEPTH + 7u] = NAN;
                    break;
            case 3: outputs.h_gru_out[outputs.h_gru_elements - 1u] =
                        INFINITY;
                    break;
            default: outputs.output[outputs.spectrum_ri_elements - 1u] = NAN;
                     break;
            }
            enhanced_re[0] = -7.0f;
            enhanced_im[0] = -8.0f;
            generation = ulcnet_prepost_state_generation(state);
            CHECK(enhance_one(state, enhanced_re, enhanced_im) != 0);
            CHECK(enhanced_re[0] == -7.0f && enhanced_im[0] == -8.0f);
            CHECK(ulcnet_prepost_state_generation(state) == generation + 1u);
            CHECK(prepare_one(state, error_re, error_im, far_re,
                                          far_im, &inputs, &outputs) == 0);
            CHECK(all_zero(inputs.key_history, inputs.key_history_elements));
            CHECK(all_zero(inputs.value_history,
                           inputs.value_history_elements));
            CHECK(all_zero(inputs.logit_history,
                           inputs.logit_history_elements));
            CHECK(all_zero(inputs.h_gru, inputs.h_gru_elements));
            /* The state keeps working after a refusal. */
            fake_run(&inputs, &outputs, 5.0f);
            CHECK(enhance_one(state, enhanced_re,
                                         enhanced_im) == 0);
            CHECK(ulcnet_prepost_state_generation(state) == generation + 1u);
        }
    }
    CHECK(prepare_one(state, error_re, error_im, far_re, far_im,
                                  &inputs, &outputs) == 0);
    CHECK(inputs.key_history[0] == key_now(5.0f, 0u, 0u));
    CHECK(inputs.h_gru[0] == hidden_value(5.0f, 0u));

    /* The whole of every registered window is checked at commit, not only the
     * frame the graph just wrote: a non-finite value in an OLDER slot, in the
     * slot the window drops or in an older logit frame is refused like one in
     * the newest, and takes the rest of the state with it. */
    {
        int which;
        for (which = 0; which < 4; ++which) {
            fake_run(&inputs, &outputs, 6.0f);
            switch (which) {
            case 0: outputs.key_history_out[3u * FEATURE] = NAN; break;
            case 1: outputs.value_history_out[(DEPTH - 1u) * FEATURE] = NAN;
                    break;
            case 2: outputs.logit_history_out[0] = NAN; break;
            default: outputs.logit_history_out[SCORE * DEPTH - DEPTH - 1u] = NAN;
                     break;
            }
            generation = ulcnet_prepost_state_generation(state);
            CHECK(enhance_one(state, enhanced_re, enhanced_im) != 0);
            CHECK(ulcnet_prepost_state_generation(state) == generation + 1u);
            CHECK(prepare_one(state, error_re, error_im, far_re,
                                          far_im, &inputs, &outputs) == 0);
            CHECK(all_zero(inputs.key_history, inputs.key_history_elements));
            CHECK(all_zero(inputs.value_history, inputs.value_history_elements));
            CHECK(all_zero(inputs.logit_history, inputs.logit_history_elements));
            CHECK(all_zero(inputs.h_gru, inputs.h_gru_elements));
        }
    }
    fake_run(&inputs, &outputs, 6.0f);
    generation = ulcnet_prepost_state_generation(state);
    CHECK(enhance_one(state, enhanced_re, enhanced_im) == 0);
    CHECK(ulcnet_prepost_state_generation(state) == generation);

    /* reset() zeroes the state and advances the generation, whether or not a
     * frame is open. */
    generation = ulcnet_prepost_state_generation(state);
    ulcnet_prepost_zero_state(state);
    CHECK(ulcnet_prepost_state_generation(state) == generation + 1u);
    ulcnet_prepost_zero_state(NULL);
    CHECK(prepare_one(state, error_re, error_im, far_re, far_im,
                                  &inputs, &outputs) == 0);
    CHECK(windows_match_after(&inputs, 0u));
    CHECK(all_zero(inputs.h_gru, inputs.h_gru_elements));
    CHECK(inputs.key_history == key_address && inputs.h_gru == gru_address);
    return 0;
}
'''


@pytest.fixture(scope='module')
def audio_common_lib():
    """audiolib's NE10 static lib: the grid rule (n_fft) is audiolib's."""
    if shutil.which('make') is None:
        pytest.skip('no make available')
    subprocess.run(['make', '-s', '-C', _AC_DIR, 'BACKEND=ne10', 'lib'],
                   check=True, capture_output=True)
    out = subprocess.run(
        ['make', '-s', '-C', _AC_DIR, 'BACKEND=ne10', 'print-lib-path'],
        check=True, capture_output=True, text=True)
    lib = out.stdout.strip().splitlines()[-1]
    assert os.path.isfile(lib), lib
    return lib


@pytest.mark.parametrize('sample_rate,n_fft', [(16000, 512), (48000, 1024)])
def test_ulcnet_model_io_external_state_contract(
        tmp_path, audio_common_lib, sample_rate, n_fft):
    compiler = shutil.which('cc') or shutil.which('gcc') or shutil.which('clang')
    if compiler is None:
        pytest.skip('no C compiler available')
    driver = tmp_path / 'driver.c'
    executable = tmp_path / 'driver'
    driver.write_text(_DRIVER, encoding='utf-8')
    subprocess.run([
        compiler,
        '-O2', '-ffp-contract=off', '-std=c11',
        '-Wall', '-Wextra', '-Wpedantic', '-Werror',
        '-I', _ULCNET_DIR, '-I', _AC_INCLUDE, '-I', _AC_DIR,
        str(driver), os.path.join(_ULCNET_DIR, 'ulcnet_model_io.c'),
        os.path.join(_ULCNET_DIR, 'ulcnet_prepost.c'), os.path.join(_ULCNET_DIR, 'ulcnet_grid.c'),
        os.path.join(_ULCNET_DIR, 'ulcnet_process.c'),
        audio_common_lib, '-lm', '-o', str(executable),
    ], check=True, capture_output=True)
    done = subprocess.run([str(executable), 'grid=%d,%d' % (sample_rate, n_fft)],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
