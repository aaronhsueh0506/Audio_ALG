/* Checks ulcnet_stream_pre_process/post_process against a hand-written per-hop loop (the oracle) built on
 * lib/aiaec/ulcnet/ulcnet_prepost.h and audiolib, never on ulcnet_stream.c: alignment-edge check -> model restart + armed
 * reprime -> int16->float + two STFT pushes -> reprime identity or pre_frame + views / accelerator / validate_run +
 * post_frame or restart -> ac_istft_push_planar -> int16 saturate, on the shipped grid (16 kHz, FFT 512, delay_depth 32).
 * Both drivers run the same deterministic fake accelerator and must give byte-identical PCM and an identical
 * (pre_rc, ai_rc, post_rc, written, generation) trace, hop for hop; both take err_in/far_in directly (the AEC is not under
 * test). A finite mask whose enhanced spectrum overflows is checked absolutely on the _freq entries (run_refused_spectrum_row).
 * --inject-shift delays the compared view of driver B's PCM by one hop, to show the comparison can fail. */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "ulcnet_stream.h"
#include "fft_wrapper.h"
#include "audio_stft.h"
#include "stream_run.h"
#include "stream_test.h"
#include "tests/s16_oracle.h"

#define ULCNET_SR   16000
#define ULCNET_FFT  512
#define ULCNET_D    32

/* ---- shared deterministic fake accelerator: pure function of (global hop, force_fail) ---- */
enum { FAKE_OK = 0, FAKE_FAILED = 1, FAKE_NOT_STARTED = 2 };

static int shared_fake(long long ghop, int force_fail, UlcnetPrepostOutputs *out) {
    size_t i;
    if (force_fail == FAKE_NOT_STARTED) return STREAM_RUN_NOT_STARTED;
    if (force_fail) return STREAM_RUN_FAILED;   /* writes nothing, like an accelerator leaving the NaN-prefilled output */
    for (i = 0; i < out->spectrum_ri_elements; ++i)
        out->output[i] = 0.03f * (float)(((ghop + (long long)i) % 59) - 29);
    /* No state is registered here: the four *_out pointers are NULL. */
    return 0;
}

/* ---- driver: independent re-implementation of the stream's per-hop loop, including its alignment-edge / reprime
 * bookkeeping (had_hop/prev_solid/reprime_remaining) ---- */
typedef struct OracleDriver {
    UlcnetGrid grid;
    FftHandle *fft;
    AcStft *stft_err; void *stft_err_pool;
    AcStft *stft_far; void *stft_far_pool;
    AcIstft *istft; void *istft_pool;
    UlcnetPrepost *prepost; void *prepost_pool;
    float *err_f, *far_f, *hop_out, *err_re, *err_im, *far_re, *far_im, *enh_re, *enh_im;
    int had_hop;
    int prev_solid;
    unsigned reprime_remaining;
} OracleDriver;

static int oracle_init(OracleDriver *d, const UlcnetGrid *grid) {
    AcStftConfig scfg;
    UlcnetPrepostConfig pcfg;
    size_t n_bins = (size_t)grid->n_bins, hop = (size_t)grid->hop;
    size_t seb, sfb, ib, pb;

    memset(d, 0, sizeof(*d));
    d->grid = *grid;
    d->fft = fft_create(grid->n_fft);
    if (!d->fft) return -1;

    ac_stft_config_default(&scfg, grid->n_fft);
    scfg.ola = AC_OLA_ACCUMULATE;   /* must track ulcnet_stream.c's OLA mode */
    scfg.fft = d->fft;

    seb = ac_stft_get_mem_size(&scfg);
    if (seb == 0 || posix_memalign(&d->stft_err_pool, 16, seb) != 0) return -1;
    d->stft_err = ac_stft_init(d->stft_err_pool, seb, &scfg);
    if (!d->stft_err) return -1;

    sfb = ac_stft_get_mem_size(&scfg);
    if (sfb == 0 || posix_memalign(&d->stft_far_pool, 16, sfb) != 0) return -1;
    d->stft_far = ac_stft_init(d->stft_far_pool, sfb, &scfg);
    if (!d->stft_far) return -1;

    ib = ac_istft_get_mem_size(&scfg);
    if (ib == 0 || posix_memalign(&d->istft_pool, 16, ib) != 0) return -1;
    d->istft = ac_istft_init(d->istft_pool, ib, &scfg);
    if (!d->istft) return -1;

    if (ulcnet_prepost_config_defaults(&pcfg, grid) != 0) return -1;
    pb = ulcnet_prepost_get_mem_size(&pcfg);
    if (pb == 0 || posix_memalign(&d->prepost_pool, (size_t)ULCNET_PREPOST_ALIGNMENT, pb) != 0) return -1;
    d->prepost = ulcnet_prepost_init(&pcfg, d->prepost_pool, pb);
    if (!d->prepost) return -1;

    d->err_f = malloc(hop * sizeof(float));
    d->far_f = malloc(hop * sizeof(float));
    d->hop_out = malloc(hop * sizeof(float));
    d->err_re = malloc(n_bins * sizeof(float));
    d->err_im = malloc(n_bins * sizeof(float));
    d->far_re = malloc(n_bins * sizeof(float));
    d->far_im = malloc(n_bins * sizeof(float));
    d->enh_re = malloc(n_bins * sizeof(float));
    d->enh_im = malloc(n_bins * sizeof(float));
    if (!d->err_f || !d->far_f || !d->hop_out || !d->err_re || !d->err_im ||
        !d->far_re || !d->far_im || !d->enh_re || !d->enh_im) return -1;

    d->had_hop = 0;
    d->prev_solid = 0;
    d->reprime_remaining = 0;
    return 0;
}

/* What an alignment edge does: the model only (state, generation); the analysis and the synthesis keep running. */
static void oracle_restart_model(OracleDriver *d) {
    ulcnet_prepost_reset(d->prepost);
}

/* Explicit reset (not from an alignment edge), built from the ulcnet_stream_reset() contract: it also clears
 * had_hop/prev_solid/reprime_remaining, so the next hop is like the first hop after init. */
static void oracle_explicit_reset(OracleDriver *d) {
    oracle_restart_model(d);
    ac_stft_reset(d->stft_err);
    ac_stft_reset(d->stft_far);
    ac_istft_reset(d->istft);
    d->reprime_remaining = 0;
    d->had_hop = 0;
    d->prev_solid = 0;
}

/* The hop's frame is the error spectrum, state and generation untouched. */
static void oracle_identity(OracleDriver *d) {
    size_t bytes = (size_t)d->grid.n_bins * sizeof(float);
    memcpy(d->enh_re, d->err_re, bytes);
    memcpy(d->enh_im, d->err_im, bytes);
}

static int oracle_always_bypass_pre(OracleDriver *d, const int16_t *err_in, const int16_t *far_in) {
    int hop = d->grid.hop, k;
    for (k = 0; k < hop; ++k) {
        d->err_f[k] = (float)err_in[k] / 32768.0f;
        d->far_f[k] = (float)far_in[k] / 32768.0f;
    }
    ac_stft_push_planar(d->stft_err, d->err_f, d->err_re, d->err_im);
    ac_stft_push_planar(d->stft_far, d->far_f, d->far_re, d->far_im);
    oracle_identity(d);
    return 0;
}

/* Stage 3 (alignment edge) + Stage 4 + the reprime-or-views half of Stage 5, taking err_in/far_in as full-scale float
 * (no int16 step). Returns 1 (an accelerator job is due, in/out filled), 0 (reprime: already bypassed, in/out meaningless),
 * -1 (contract error). */
static int oracle_pre_f32(OracleDriver *d, const float *err_in, const float *far_in,
                         UlcnetStreamEvent delay, UlcnetPrepostInputs *in, UlcnetPrepostOutputs *out) {
    int edge = delay.changed || (d->had_hop && !d->prev_solid && delay.solid);
    if (edge) {
        oracle_restart_model(d);
        d->reprime_remaining = ULCNET_STREAM_REPRIME_FRAMES;
    }
    d->had_hop = 1;
    d->prev_solid = delay.solid;

    ac_stft_push_planar(d->stft_err, err_in, d->err_re, d->err_im);
    ac_stft_push_planar(d->stft_far, far_in, d->far_re, d->far_im);

    if (d->reprime_remaining > 0) {
        d->reprime_remaining--;
        oracle_identity(d);
        return 0;
    }
    if (ulcnet_prepost_pre_frame(d->prepost, 0, d->err_re, d->err_im, d->far_re, d->far_im, 0) != 0) return -1;
    if (ulcnet_prepost_views(d->prepost, in, out) != 0) return -1;
    return 1;
}

/* int16 wrapper around oracle_pre_f32: converts (/32768.0f) into the per-hop float scratch. */
static int oracle_pre(OracleDriver *d, const int16_t *err_in, const int16_t *far_in,
                     UlcnetStreamEvent delay, UlcnetPrepostInputs *in, UlcnetPrepostOutputs *out) {
    int hop = d->grid.hop, k;
    for (k = 0; k < hop; ++k) {
        d->err_f[k] = (float)err_in[k] / 32768.0f;
        d->far_f[k] = (float)far_in[k] / 32768.0f;
    }
    return oracle_pre_f32(d, d->err_f, d->far_f, delay, in, out);
}

/* The stream's f32 entry fed int16 samples converted the same way (/32768.0f). */
enum { S16_HOP_MAX = 2048 };
static int stream_pre_s16(UlcnetStream *s, int hop, const int16_t *err_in, const int16_t *far_in, UlcnetStreamEvent delay,
                          UlcnetHopIO *io) {
    static float e[S16_HOP_MAX], f[S16_HOP_MAX];
    int k, rc;
    if (hop < 1 || hop > S16_HOP_MAX) return -1;
    for (k = 0; k < hop; ++k) {
        e[k] = (float)err_in[k] / 32768.0f;
        f[k] = (float)far_in[k] / 32768.0f;
    }
    rc = ulcnet_stream_pre_process(s, e, f, &delay, io);
    return rc == 1 && io->action == STREAM_WORK_BYPASS ? 0 : rc;
}

/* Stage 5's close + synthesis. `pre_rc` 1: a real frame was opened, so validate the run or restart; 0: the identity is
 * already staged and ai_rc is ignored. */
static int oracle_post(OracleDriver *d, int pre_rc, int ai_rc, int16_t *pcm_out, int *written_out) {
    int hop = d->grid.hop, k, written = 0;
    if (pre_rc == 1) {
        int ok = 0;
        if (ai_rc == STREAM_RUN_OK) {
            if (ulcnet_prepost_validate_run(d->prepost) == 0) {
                ok = ulcnet_prepost_post_frame(d->prepost, 0, d->enh_re, d->enh_im) == 0;
                if (!ok) ulcnet_prepost_zero_state(d->prepost);
            }
        } else if (ai_rc != STREAM_RUN_NOT_STARTED) {
            ulcnet_prepost_zero_state(d->prepost);
        }
        if (!ok) oracle_identity(d);
    }
    written = ac_istft_push_planar(d->istft, d->enh_re, d->enh_im, d->hop_out);
    if (written_out) *written_out = written;
    if (written != hop) {
        memset(pcm_out, 0, (size_t)hop * sizeof(int16_t));
        return 0;
    }
    for (k = 0; k < hop; ++k) {
        pcm_out[k] = s16_oracle(d->hop_out[k]);
    }
    return 1;
}

static uint32_t oracle_generation(const OracleDriver *d) {
    return ulcnet_prepost_state_generation(d->prepost);
}

static UlcnetGrid make_grid(void) {
    UlcnetGridSpec spec;
    UlcnetGrid grid;
    memset(&spec, 0, sizeof(spec));
    spec.sample_rate = ULCNET_SR;
    spec.n_fft = ULCNET_FFT;
    spec.delay_depth = ULCNET_D;
    spec.frames_per_call = 1;
    if (ulcnet_grid_make(&spec, &grid) != ULCNET_GRID_OK) {
        fprintf(stderr, "ulcnet_grid_make failed\n");
        exit(1);
    }
    return grid;
}

typedef struct Stats {
    long long hops, mismatches, feat_mismatches;
} Stats;

/* ---- main matrix: steady state, reprime, solid-transition and fail-open rows in one continuous run ---- */
static int run_matrix(int inject_shift) {
    UlcnetGrid grid = make_grid();
    OracleDriver A, C;   /* C: always-bypass reference from hop 0, for the fail-open row (two consecutive bypassed hops on A) */
    UlcnetStreamConfig cfg;
    StreamPoolDesc req;
    UlcnetStream *B;
    void *pool_b;
    int hop = grid.hop;
    long long ghop = 0;
    Stats st;
    int16_t *err_in, *far_in, *pcm_a, *pcm_b, *pcm_c, *prev_pcm_b;
    int fail_violations = 0;

    memset(&st, 0, sizeof(st));
    if (oracle_init(&A, &grid) != 0) { fprintf(stderr, "oracle_init A failed\n"); return -1; }
    if (oracle_init(&C, &grid) != 0) { fprintf(stderr, "oracle_init C failed\n"); return -1; }

    memset(&cfg, 0, sizeof(cfg));
    cfg.grid = grid;
    if (ulcnet_stream_get_mem_size(&cfg, &req) != 0) { fprintf(stderr, "get_mem_size failed\n"); return -1; }
    if (posix_memalign(&pool_b, (size_t)req.alignment, (size_t)req.bytes) != 0) return -1;
    B = ulcnet_stream_init(&cfg, pool_b, (size_t)req.bytes, &req);
    if (!B) { fprintf(stderr, "ulcnet_stream_init failed\n"); return -1; }

    err_in = calloc((size_t)hop, sizeof(int16_t));
    far_in = calloc((size_t)hop, sizeof(int16_t));
    pcm_a = calloc((size_t)hop, sizeof(int16_t));
    pcm_b = calloc((size_t)hop, sizeof(int16_t));
    pcm_c = calloc((size_t)hop, sizeof(int16_t));
    prev_pcm_b = calloc((size_t)hop, sizeof(int16_t));

    /* Hop plan (ghop -> event):
     *   0..4    steady (changed=0, solid=1)                       -- baseline
     *   5       reprime row: changed=1                            -- Row 2
     *   6..8    steady (post-reprime)
     *   9..12   solid=0 (changed=0)                                -- quiet period
     *   13      solid flips to 1 (changed=0)                       -- Row 3 (edge via solid, not changed)
     *   14..16  steady (post-reprime)
     *   17,18   fail-open row: two consecutive failed hops, 17 STREAM_RUN_FAILED (a run started: generation +1),
     *           18 STREAM_RUN_NOT_STARTED (generation unchanged) -- Row 4
     *   19      steady again
     */
    const long long total_hops = 20;
    for (; ghop < total_hops; ++ghop) {
        UlcnetHopIO io_b;
        UlcnetPrepostInputs in_a;
        UlcnetPrepostOutputs out_a;
        UlcnetStreamEvent delay;
        int pre_rc_a, pre_rc_b, post_rc_a, post_rc_b, ai_rc;
        int written_a = -2, written_b = -2;
        uint32_t gen_before_a, gen_before_b, gen_after_a, gen_after_b;
        int k, force_fail;
        int expect_reprime_hop = (ghop == 5 || ghop == 13);
        int in_fail_window = (ghop == 17 || ghop == 18);

        memset(&delay, 0, sizeof(delay));
        if (ghop == 5) { delay.changed = 1; delay.solid = 1; }
        else if (ghop >= 9 && ghop <= 12) { delay.changed = 0; delay.solid = 0; }
        else if (ghop == 13) { delay.changed = 0; delay.solid = 1; }   /* the 0->1 transition */
        else { delay.changed = 0; delay.solid = 1; }

        force_fail = ghop == 17 ? FAKE_FAILED : (ghop == 18 ? FAKE_NOT_STARTED : FAKE_OK);

        for (k = 0; k < hop; ++k) {
            err_in[k] = (int16_t)(((long long)k * 7 + ghop * 5) % 101 - 50);
            far_in[k] = (int16_t)(((long long)k * 13 + ghop * 3) % 97 - 48);
        }

        gen_before_a = oracle_generation(&A);
        gen_before_b = ulcnet_stream_state_generation(B);
        if (gen_before_a != gen_before_b) {
            fprintf(stderr, "hop %lld: generation mismatch BEFORE this hop's own work, A=%u B=%u\n",
                   ghop, gen_before_a, gen_before_b);
            st.mismatches++;
        }

        pre_rc_a = oracle_pre(&A, err_in, far_in, delay, &in_a, &out_a);
        pre_rc_b = stream_pre_s16(B, hop, err_in, far_in, delay, &io_b);
        if (pre_rc_a != pre_rc_b) {
            fprintf(stderr, "hop %lld: pre_rc mismatch A=%d B=%d\n", ghop, pre_rc_a, pre_rc_b);
            st.mismatches++;
        }
        if (expect_reprime_hop && pre_rc_a != 0) {
            fprintf(stderr, "hop %lld: expected pre_rc==0 (reprime) on A, got %d\n", ghop, pre_rc_a);
            st.mismatches++;
        }
        if (!expect_reprime_hop && pre_rc_a == 0) {
            fprintf(stderr, "hop %lld: unexpected pre_rc==0 (reprime) on A\n", ghop);
            st.mismatches++;
        }

        /* Feature arrays are compared only when both sides return 1: on a reprime hop io_b's inputs are zeroed (the
         * ulcnet_stream.h contract) and A builds none. */
        if (pre_rc_a == 1 && pre_rc_b == 1) {
            if (in_a.spectrum_bins_elements != io_b.inputs.spectrum_bins_elements ||
                !stream_test_same_floats(in_a.error_mag, io_b.inputs.error_mag, in_a.spectrum_bins_elements) ||
                !stream_test_same_floats(in_a.far_mag, io_b.inputs.far_mag, in_a.spectrum_bins_elements) ||
                !stream_test_same_floats(in_a.error_cos, io_b.inputs.error_cos, in_a.spectrum_bins_elements) ||
                !stream_test_same_floats(in_a.error_sin, io_b.inputs.error_sin, in_a.spectrum_bins_elements)) {
                fprintf(stderr, "hop %lld: feature mismatch A vs B\n", ghop);
                st.feat_mismatches++;
            }
        }

        ai_rc = (pre_rc_a == 1) ? shared_fake(ghop, force_fail, &out_a) : 0;
        if (pre_rc_b == 1) {
            int ai_rc_b = shared_fake(ghop, force_fail, &io_b.outputs);
            if (pre_rc_a == 1 && ai_rc_b != ai_rc) {
                fprintf(stderr, "hop %lld: fake rc mismatch A=%d B=%d\n", ghop, ai_rc, ai_rc_b);
                st.mismatches++;
            }
        }

        post_rc_a = oracle_post(&A, pre_rc_a, ai_rc, pcm_a, &written_a);
        post_rc_b = ulcnet_stream_post_process(B, ai_rc, pcm_b);
        written_b = (post_rc_b == 1) ? hop : (post_rc_b == 0 ? 0 : -1);

        if (post_rc_a != post_rc_b) {
            fprintf(stderr, "hop %lld: post_rc mismatch A=%d B=%d\n", ghop, post_rc_a, post_rc_b);
            st.mismatches++;
        }
        if (written_a != written_b) {
            fprintf(stderr, "hop %lld: written mismatch A=%d B=%d\n", ghop, written_a, written_b);
            st.mismatches++;
        }
        /* AC_OLA_ACCUMULATE has no first-push suppression: a reprime hop's post_process returns 1 like every other hop, so
         * post_rc is not compared against expect_reprime_hop. */

        {
            const int16_t *b_for_compare = inject_shift ? prev_pcm_b : pcm_b;
            if (memcmp(pcm_a, b_for_compare, (size_t)hop * sizeof(int16_t)) != 0) {
                fprintf(stderr, "hop %lld: PCM mismatch (inject_shift=%d)\n", ghop, inject_shift);
                st.mismatches++;
            }
        }
        memcpy(prev_pcm_b, pcm_b, (size_t)hop * sizeof(int16_t));

        gen_after_a = oracle_generation(&A);
        gen_after_b = ulcnet_stream_state_generation(B);
        if (gen_after_a != gen_after_b) {
            fprintf(stderr, "hop %lld: generation mismatch A=%u B=%u\n", ghop, gen_after_a, gen_after_b);
            st.mismatches++;
        }
        if (expect_reprime_hop) {
            if (gen_after_a != gen_before_a + 1) {
                fprintf(stderr, "hop %lld: expected generation to advance by exactly 1 on the reset "
                                "hop, A: before=%u after=%u\n", ghop, gen_before_a, gen_after_a);
                st.mismatches++;
            }
        } else if (ghop == 6 || ghop == 14) {
            /* The hop right after a reprime hop must NOT advance the generation again. */
            if (gen_after_a != gen_before_a) {
                fprintf(stderr, "hop %lld: generation advanced again right after a reprime hop "
                                "(before=%u after=%u)\n", ghop, gen_before_a, gen_after_a);
                st.mismatches++;
            }
        }

        /* Always advance C (the always-bypass reference) with the same input. */
        if (oracle_always_bypass_pre(&C, err_in, far_in) != 0) {
            fprintf(stderr, "hop %lld: oracle_always_bypass_pre (C) failed\n", ghop);
            st.mismatches++;
        } else {
            int wr_c = 0;
            (void)oracle_post(&C, 0, 0, pcm_c, &wr_c);
        }

        /* Fail-open row (Row 4): the OLA overlap is one hop deep, so hop 17 alone mixes a model-shaped hop-16 tail with a
         * bypass contribution. At hop 18, the second consecutive bypassed hop, A's and B's PCM must equal C's (always
         * bypass from hop 0): the error spectrum passes through unchanged, not silence. */
        if (ghop == 18) {
            int a_matches_c = (memcmp(pcm_a, pcm_c, (size_t)hop * sizeof(int16_t)) == 0);
            int b_matches_c = (memcmp(pcm_b, pcm_c, (size_t)hop * sizeof(int16_t)) == 0);
            int is_silence = 1;
            for (k = 0; k < hop; ++k) if (pcm_c[k] != 0) { is_silence = 0; break; }
            if (!a_matches_c) {
                fprintf(stderr, "hop %lld: FAIL-OPEN check: A's PCM does not match the always-bypass "
                                "reference C -- bypass is not passing the error spectrum through\n", ghop);
                fail_violations++;
            }
            if (!b_matches_c) {
                fprintf(stderr, "hop %lld: FAIL-OPEN check: B's (ulcnet_stream) PCM does not match "
                                "the always-bypass reference C\n", ghop);
                fail_violations++;
            }
            if (is_silence) {
                fprintf(stderr, "hop %lld: FAIL-OPEN check: the always-bypass reference C is itself "
                                "silence -- the input signal or test setup makes this check vacuous\n", ghop);
                fail_violations++;
            }
            if (a_matches_c && b_matches_c && !is_silence) {
                printf("fail-open row: hop %lld -- A and B both match the always-bypass reference "
                      "C exactly, and it is NOT silence: bypass correctly passes the error "
                      "spectrum through\n", ghop);
            }
        }
        if (in_fail_window && gen_after_a != gen_before_a + (ghop == 17 ? 1u : 0u)) {
            fprintf(stderr, "hop %lld: generation %u -> %u on a failed hop -- a run that started (hop 17) must advance "
                            "it by one, one that did not start (hop 18) must leave it\n",
                           ghop, gen_before_a, gen_after_a);
            st.mismatches++;
        }

        st.hops++;
    }

    printf("hops=%lld mismatches=%lld feat_mismatches=%lld fail_open_violations=%d %s\n",
          st.hops, st.mismatches, st.feat_mismatches, fail_violations,
          (st.mismatches == 0 && st.feat_mismatches == 0 && fail_violations == 0) ? "PASS" : "FAIL");

    free(err_in); free(far_in); free(pcm_a); free(pcm_b); free(pcm_c); free(prev_pcm_b);
    return (st.mismatches == 0 && st.feat_mismatches == 0 && fail_violations == 0) ? 0 : 1;
}

/* ---- Row 5: an explicit ulcnet_stream_reset() must not leave had_hop/prev_solid stale, or the next hop with solid=1 would
 * re-trigger a reset+reprime. API-level check against oracle_explicit_reset(), built from the documented reset contract. ---- */
static int run_explicit_reset_row(void) {
    UlcnetGrid grid = make_grid();
    OracleDriver A;
    UlcnetStreamConfig cfg;
    StreamPoolDesc req;
    UlcnetStream *B;
    void *pool_b;
    int hop = grid.hop;
    int16_t *err_in, *far_in, *pcm_a, *pcm_b;
    int k, violations = 0;
    UlcnetStreamEvent delay;
    UlcnetPrepostInputs in_a;
    UlcnetPrepostOutputs out_a;
    UlcnetHopIO io_b;
    int pre_rc_a, pre_rc_b;

    if (oracle_init(&A, &grid) != 0) return -1;
    memset(&cfg, 0, sizeof(cfg));
    cfg.grid = grid;
    if (ulcnet_stream_get_mem_size(&cfg, &req) != 0) return -1;
    if (posix_memalign(&pool_b, (size_t)req.alignment, (size_t)req.bytes) != 0) return -1;
    B = ulcnet_stream_init(&cfg, pool_b, (size_t)req.bytes, &req);
    if (!B) return -1;

    err_in = calloc((size_t)hop, sizeof(int16_t));
    far_in = calloc((size_t)hop, sizeof(int16_t));
    pcm_a = calloc((size_t)hop, sizeof(int16_t));
    pcm_b = calloc((size_t)hop, sizeof(int16_t));
    for (k = 0; k < hop; ++k) { err_in[k] = (int16_t)(k * 3 - 20); far_in[k] = (int16_t)(k * 5 - 30); }

    /* A few steady hops with solid=0 recorded as the last state. */
    memset(&delay, 0, sizeof(delay));
    delay.changed = 0; delay.solid = 0;
    for (k = 0; k < 3; ++k) {
        pre_rc_a = oracle_pre(&A, err_in, far_in, delay, &in_a, &out_a);
        pre_rc_b = stream_pre_s16(B, hop, err_in, far_in, delay, &io_b);
        (void)oracle_post(&A, pre_rc_a, 0, pcm_a, NULL);
        (void)ulcnet_stream_post_process(B, 0, pcm_b);
    }

    /* Explicit reset, NOT via an alignment edge, on both sides. */
    oracle_explicit_reset(&A);
    ulcnet_stream_reset(B);

    /* Next hop: solid flips to 1, changed stays 0. Stale had_hop/prev_solid would read as a 0->1 edge and re-trigger a
     * reset+reprime (pre_rc == 0); the first hop after a reset has no edge (pre_rc == 1). */
    delay.changed = 0; delay.solid = 1;
    pre_rc_a = oracle_pre(&A, err_in, far_in, delay, &in_a, &out_a);
    pre_rc_b = stream_pre_s16(B, hop, err_in, far_in, delay, &io_b);

    if (pre_rc_a != 1) {
        fprintf(stderr, "explicit-reset row: A spuriously re-triggered a reprime after an explicit "
                        "reset (pre_rc=%d, expected 1)\n", pre_rc_a);
        violations++;
    }
    if (pre_rc_b != 1) {
        fprintf(stderr, "explicit-reset row: B (ulcnet_stream) spuriously re-triggered a reprime "
                        "after an explicit ulcnet_stream_reset() (pre_rc=%d, expected 1) -- the "
                        "had_hop/prev_solid fix did not hold\n", pre_rc_b);
        violations++;
    }
    if (pre_rc_a != pre_rc_b) {
        fprintf(stderr, "explicit-reset row: A/B disagree (A=%d B=%d)\n", pre_rc_a, pre_rc_b);
        violations++;
    }

    (void)oracle_post(&A, pre_rc_a, 0, pcm_a, NULL);
    (void)ulcnet_stream_post_process(B, 0, pcm_b);

    printf("explicit-reset row: %s (pre_rc after explicit reset + solid=1 next hop: A=%d B=%d, "
          "expected 1/1 -- no spurious re-trigger)\n",
          violations == 0 ? "PASS" : "FAIL", pre_rc_a, pre_rc_b);

    free(err_in); free(far_in); free(pcm_a); free(pcm_b);
    return violations == 0 ? 0 : 1;
}

/* ---- Row 6 (float entry point): ulcnet_stream_pre_process() with real float input (a fractional sine, not exactly
 * representable in int16) against oracle_pre_f32(), which never quantizes to int16. The other rows use int16-sourced samples. ---- */
static int run_float_entry_row(void) {
    UlcnetGrid grid = make_grid();
    OracleDriver D;
    UlcnetStreamConfig cfg;
    StreamPoolDesc req;
    UlcnetStream *E;
    void *pool_e;
    int hop = grid.hop;
    float *err_f, *far_f;
    int16_t *pcm_d, *pcm_e;
    int h, k, violations = 0;
    const int total_hops = 6;

    if (oracle_init(&D, &grid) != 0) return -1;
    memset(&cfg, 0, sizeof(cfg));
    cfg.grid = grid;
    if (ulcnet_stream_get_mem_size(&cfg, &req) != 0) return -1;
    if (posix_memalign(&pool_e, (size_t)req.alignment, (size_t)req.bytes) != 0) return -1;
    E = ulcnet_stream_init(&cfg, pool_e, (size_t)req.bytes, &req);
    if (!E) return -1;

    err_f = malloc((size_t)hop * sizeof(float));
    far_f = malloc((size_t)hop * sizeof(float));
    pcm_d = malloc((size_t)hop * sizeof(int16_t));
    pcm_e = malloc((size_t)hop * sizeof(int16_t));

    for (h = 0; h < total_hops; ++h) {
        UlcnetStreamEvent delay;
        UlcnetPrepostInputs in_d;
        UlcnetPrepostOutputs out_d;
        UlcnetHopIO io_e;
        int pre_rc_d, pre_rc_e, post_rc_d, post_rc_e, ai_rc;

        memset(&delay, 0, sizeof(delay));
        delay.changed = (h == 2) ? 1 : 0;
        delay.solid = 1;

        /* A fractional sine: int16 quantization leaves sub-LSB error on nearly every sample, unlike the other rows' exactly
         * representable inputs. */
        for (k = 0; k < hop; ++k) {
            err_f[k] = 0.1f * sinf(0.013f * (float)(k + h * hop)) + 0.0001234f;
            far_f[k] = 0.08f * sinf(0.021f * (float)(k + h * hop) + 1.0f) - 0.0000777f;
        }

        pre_rc_d = oracle_pre_f32(&D, err_f, far_f, delay, &in_d, &out_d);
        pre_rc_e = ulcnet_stream_pre_process(E, err_f, far_f, &delay, &io_e);
        if (pre_rc_e == 1 && io_e.action == STREAM_WORK_BYPASS) pre_rc_e = 0;
        if (pre_rc_d != pre_rc_e) {
            fprintf(stderr, "float-entry row: hop %d: pre_rc mismatch D=%d E=%d\n", h, pre_rc_d, pre_rc_e);
            violations++;
        }
        if (pre_rc_d == 1 && pre_rc_e == 1) {
            if (in_d.spectrum_bins_elements != io_e.inputs.spectrum_bins_elements ||
                !stream_test_same_floats(in_d.error_mag, io_e.inputs.error_mag, in_d.spectrum_bins_elements) ||
                !stream_test_same_floats(in_d.far_mag, io_e.inputs.far_mag, in_d.spectrum_bins_elements) ||
                !stream_test_same_floats(in_d.error_cos, io_e.inputs.error_cos, in_d.spectrum_bins_elements) ||
                !stream_test_same_floats(in_d.error_sin, io_e.inputs.error_sin, in_d.spectrum_bins_elements)) {
                fprintf(stderr, "float-entry row: hop %d: feature mismatch D vs E\n", h);
                violations++;
            }
        }

        ai_rc = (pre_rc_d == 1) ? shared_fake(h, 0, &out_d) : 0;
        if (pre_rc_e == 1) (void)shared_fake(h, 0, &io_e.outputs);

        post_rc_d = oracle_post(&D, pre_rc_d, ai_rc, pcm_d, NULL);
        post_rc_e = ulcnet_stream_post_process(E, ai_rc, pcm_e);
        if (post_rc_d != post_rc_e || memcmp(pcm_d, pcm_e, (size_t)hop * sizeof(int16_t)) != 0) {
            fprintf(stderr, "float-entry row: hop %d: PCM/rc mismatch D vs E (rc %d/%d)\n",
                   h, post_rc_d, post_rc_e);
            violations++;
        }
    }

    if (violations == 0)
        printf("float-entry row: PASS (f32 entry matches an unquantized reference bit-exact)\n");

    free(err_f); free(far_f); free(pcm_d); free(pcm_e);
    free(pool_e);
    return violations == 0 ? 0 : 1;
}

/* ---- Row 7: a finite mask whose enhanced spectrum is not finite (the inverse power overflows) is refused like a
 * non-finite mask: the hop is the error spectrum bit for bit, the generation advances once, the next hop is enhanced again.
 * Sub-rows on the _freq entries: a 3.0e30 mask bin at bin 0 of the real plane, then of the imaginary plane (the error's
 * imaginary part is zero there, so one output plane overflows); a 3.0e30 mask bin over a zero error spectrum, which stays
 * finite and is accepted; a NaN error bin, refused with STREAM_ERR_RANGE before anything moves. ---- */
enum { REF_HUGE_RE, REF_HUGE_IM, REF_NAN_ERR, REF_HUGE_SILENT, REF_COUNT };
enum { REF_BAD_HOP = 3, REF_HOPS = 6 };

static void refused_row_spectra(int sub, int h, int bins, float *er, float *ei, float *fr, float *fi) {
    int k;
    for (k = 0; k < bins; ++k) {
        const int edge_bin = (k == 0 || k == bins - 1);
        er[k] = 0.05f * sinf(0.37f * (float)(k + 1) + (float)h);
        ei[k] = edge_bin ? 0.0f : 0.04f * cosf(0.21f * (float)k + (float)h);
        fr[k] = 0.03f * cosf(0.11f * (float)k + (float)h);
        fi[k] = edge_bin ? 0.0f : 0.02f * sinf(0.19f * (float)k + (float)h);
    }
    if (h != REF_BAD_HOP) return;
    if (sub == REF_NAN_ERR) er[9] = NAN;
    if (sub == REF_HUGE_SILENT) { memset(er, 0, (size_t)bins * sizeof(float)); memset(ei, 0, (size_t)bins * sizeof(float)); }
}

static void refused_row_mask(int sub, int h, int bins, float *mask) {
    int k;
    for (k = 0; k < bins; ++k) {
        mask[k] = 0.5f + 0.004f * (float)(k % 100);
        mask[bins + k] = 0.1f;
    }
    if (h != REF_BAD_HOP) return;
    if (sub == REF_HUGE_RE) mask[0] = 3.0e30f;
    if (sub == REF_HUGE_IM) mask[bins] = 3.0e30f;
    if (sub == REF_HUGE_SILENT) mask[9] = 3.0e30f;
}

static int spectrum_is_finite(const float *re, const float *im, int bins) {
    return stream_test_all_finite(re, (size_t)bins) && stream_test_all_finite(im, (size_t)bins);
}

static int run_refused_spectrum_row(void) {
    static const char *const name[REF_COUNT] = { "3.0e30 mask bin, real plane", "3.0e30 mask bin, imaginary plane",
                                                 "NaN error bin", "3.0e30 mask bin over a zero spectrum" };
    UlcnetGrid grid = make_grid();
    const int bins = grid.n_bins;
    const size_t plane = (size_t)bins * sizeof(float);
    UlcnetStreamConfig cfg;
    StreamPoolDesc req;
    float *er = malloc(plane), *ei = malloc(plane), *fr = malloc(plane), *fi = malloc(plane);
    float *re = malloc(plane), *im = malloc(plane);
    int sub, h, violations = 0;

    memset(&cfg, 0, sizeof(cfg));
    cfg.grid = grid;
    if (!er || !ei || !fr || !fi || !re || !im || ulcnet_stream_get_mem_size(&cfg, &req) != 0) return -1;

    for (sub = 0; sub < REF_COUNT; ++sub) {
        void *pool = NULL;
        UlcnetStream *B;
        UlcnetStreamEvent delay;
        if (posix_memalign(&pool, (size_t)req.alignment, (size_t)req.bytes) != 0) return -1;
        B = ulcnet_stream_init(&cfg, pool, (size_t)req.bytes, &req);
        if (!B) return -1;
        delay.changed = 0; delay.solid = 1;
        for (h = 0; h < REF_HOPS; ++h) {
            UlcnetHopIO io;
            const uint32_t gen_before = ulcnet_stream_state_generation(B);
            const int refused = (h == REF_BAD_HOP && sub != REF_HUGE_SILENT && sub != REF_NAN_ERR);
            uint32_t gen_after;
            int identity, ok;

            refused_row_spectra(sub, h, bins, er, ei, fr, fi);
            if (sub == REF_NAN_ERR && h == REF_BAD_HOP) {   /* out of range: refused, nothing opened, nothing moved */
                if (ulcnet_stream_pre_process_freq(B, er, ei, fr, fi, &delay, &io) != STREAM_ERR_RANGE ||
                    ulcnet_stream_state_generation(B) != gen_before ||
                    ulcnet_stream_post_process_freq(B, 0, re, im) != STREAM_ERR_CONTRACT) {
                    fprintf(stderr, "refused-spectrum row (%s): the entry did not refuse a NaN bin cleanly\n", name[sub]);
                    violations++;
                }
                continue;
            }
            if (ulcnet_stream_pre_process_freq(B, er, ei, fr, fi, &delay, &io) != 1 || io.state_generation != gen_before) {
                fprintf(stderr, "refused-spectrum row (%s): hop %d did not open on generation %u\n", name[sub], h, gen_before);
                violations++;
                break;
            }
            refused_row_mask(sub, h, bins, io.outputs.output);
            if (ulcnet_stream_post_process_freq(B, 0, re, im) != 1) {
                fprintf(stderr, "refused-spectrum row (%s): hop %d post_process_freq failed\n", name[sub], h);
                violations++;
                break;
            }
            gen_after = ulcnet_stream_state_generation(B);
            identity = memcmp(re, er, plane) == 0 && memcmp(im, ei, plane) == 0;
            if (refused) ok = identity && gen_after == gen_before + 1u;
            else if (h == REF_BAD_HOP) ok = identity && gen_after == gen_before;   /* zero in, zero out, accepted */
            else ok = !identity && spectrum_is_finite(re, im, bins) && gen_after == gen_before;
            if (!ok) {
                fprintf(stderr, "refused-spectrum row (%s): hop %d expected %s, got identity=%d finite=%d generation "
                                "%u -> %u\n", name[sub], h, refused ? "a refused frame (identity, generation +1)"
                                                                    : "an accepted frame (generation unchanged)",
                        identity, spectrum_is_finite(re, im, bins), gen_before, gen_after);
                violations++;
            }
        }
        free(pool);
    }

    printf("refused-spectrum row: %s (%d sub-rows of %d hops on the _freq entries)\n",
           violations == 0 ? "PASS" : "FAIL", (int)REF_COUNT, (int)REF_HOPS);
    free(er); free(ei); free(fr); free(fi); free(re); free(im);
    return violations == 0 ? 0 : 1;
}

int main(int argc, char **argv) {
    int inject_shift = (argc > 1 && strcmp(argv[1], "--inject-shift") == 0);

    if (inject_shift) {
        int rc = run_matrix(1);
        if (rc == 0) {
            fprintf(stderr, "INJECT-SHIFT CHECK FAILED: harness stayed green under a deliberately "
                            "injected one-hop comparison shift -- the comparison has no teeth\n");
            return 1;
        }
        printf("inject-shift check: comparator correctly went RED under the injected shift\n");
        return 0;
    }

    {
        int rc1 = run_matrix(0);
        int rc2 = run_explicit_reset_row();
        int rc3 = run_float_entry_row();
        int rc4 = run_refused_spectrum_row();
        CHECK(rc1 == 0, "the stream differs from the oracle");
        CHECK(rc2 == 0, "the explicit-reset row deviates");
        CHECK(rc3 == 0, "the float-entry row deviates");
        CHECK(rc4 == 0, "the refused-spectrum row deviates");
        return stream_test_summary("verify_vs_oracle", NULL, NULL);
    }
}
