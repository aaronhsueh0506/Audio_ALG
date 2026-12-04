/* The per-call lifecycle of dfn2_stream, N = 1 and N > 1, L = 0..2, D = 0..4. Sections: guards (pre twice, post without pre,
 * setters while pending, reset with a call open), refusals (a refused run per tensor: every frame of the call becomes the
 * identity, the generation moves once, the next call equals a stream that never saw the fault), range_refusal (a bin beyond
 * the limit or non-finite in any plane), the generation table (commit, NOT_STARTED, FAILED, an odd status, a BYPASS hop,
 * reset), the warm-up hops, status_table (every run status through the PCM entries against a stand-in accelerator that
 * keeps its own state) and grid_identity (a descriptor of another grid is refused). */

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dfn2_stream.h"
#include "erb_fixture.h"
#include "stream_test.h"

typedef struct Row { int sr, fft, n_erb, L, D, N; } Row;

static const Row ROWS[] = {
    { 16000, 256, 24, 0, 0, 1 }, { 16000, 256, 24, 0, 1, 1 }, { 16000, 256, 24, 1, 0, 1 }, { 16000, 256, 24, 2, 3, 1 },
    { 16000, 256, 24, 0, 4, 1 }, { 16000, 256, 24, 0, 0, 4 }, { 16000, 256, 24, 0, 2, 3 }, { 48000, 1024, 32, 1, 1, 1 },
};

/* One stream with its pool and the call's spectrum planes: est re, im, app re, app im, out re, out im, N * n_bins each. */
typedef struct Rig {
    DFN2Grid g;
    DFN2Stream *s;
    void *pool;
    float *x;
    size_t plane;
} Rig;

/* The heads of a call: a mask from the first window frame of each head, coefficients from the second. kind: 0 write all, 1 write nothing,
 * 2/3 NaN / huge erb_mask in the last frame, 4/5 NaN / huge coefs in the last frame, 6 NaN alpha in the last frame (full). */
static void heads(const DFN2HopIO *io, const DFN2Grid *g, int kind) {
    const int n = g->frames_per_call, ne = g->n_erb;
    size_t i, k;
    if (kind == 1) return;
    for (i = 0; i < (size_t)n; ++i) {
        const float w = io->inputs.erb[i * (size_t)ne] * 0.01f;
        for (k = 0; k < (size_t)ne; ++k) io->outputs.erb_mask[i * (size_t)ne + k] = 0.5f + 0.25f * sinf(w + 0.1f * (float)k);
        {
            const size_t per = io->outputs.coefs_elements / (size_t)n;
            for (k = 0; k < per; ++k) io->outputs.coefs[i * per + k] = 0.02f * cosf(w + 0.3f * (float)k);
            if (io->outputs.alpha_elements) io->outputs.alpha[i] = 0.5f;
        }
    }
    if (kind == 2) io->outputs.erb_mask[(size_t)(n - 1) * (size_t)ne + 1] = (float)NAN;
    if (kind == 3) io->outputs.erb_mask[(size_t)(n - 1) * (size_t)ne + 1] = 2.0e6f;
    {
        const size_t per = io->outputs.coefs_elements / (size_t)n;
        if (kind == 4) io->outputs.coefs[(size_t)(n - 1) * per + 7] = (float)NAN;
        if (kind == 5) io->outputs.coefs[(size_t)(n - 1) * per + 7] = -3.0e6f;
        if (kind == 6) io->outputs.alpha[n - 1] = (float)NAN;
    }
}

/* Builds the rig of row r (a PCM context unless freq_only). 1 when the row has no such grid for this model. */
static int rig_make(Rig *c, const Row *r, int freq_only, const float *fwd, const float *inv) {
    DFN2GridSpec spec;
    DFN2StreamConfig cfg;
    StreamPoolDesc desc;
    memset(&spec, 0, sizeof spec);
    spec.sample_rate = r->sr; spec.n_fft = r->fft; spec.n_erb = r->n_erb; spec.df_bins = 96;
    dfn2_test_spec_model(&spec, r->D);
#if DFN2_TEST_MASK_ONLY
    if (r->D) return 1;
#endif
    spec.mask_lookahead = r->L; spec.frames_per_call = r->N;
    if (dfn2_grid_make(&spec, &c->g) != DFN2_GRID_OK) { fprintf(stderr, "grid\n"); exit(2); }
    memset(&cfg, 0, sizeof cfg);
    cfg.grid = c->g; cfg.freq_only = freq_only; cfg.erb_fwd = fwd; cfg.erb_inv = inv;
    if (dfn2_stream_get_mem_size(&cfg, &desc) != 0) exit(2);
    c->pool = stream_test_alloc((size_t)desc.bytes, desc.alignment, -1);
    c->s = dfn2_stream_init(&cfg, c->pool, (size_t)desc.bytes, &desc);
    if (!c->s) { fprintf(stderr, "init\n"); exit(2); }
    c->plane = (size_t)c->g.n_bins * (size_t)r->N;
    c->x = (float *)calloc(c->plane * 6u, sizeof(float));
    return 0;
}

static void rig_free(Rig *c) { free(c->x); free(c->pool); }

static float *ew(Rig *c, int k) { return c->x + c->plane * (size_t)k; }   /* 0 est re, 1 est im, 2 app re, 3 app im, 4 out re, 5 out im */

static void fill(Rig *c, int hop) {
    size_t i;
    for (i = 0; i < c->plane; ++i) {
        ew(c, 0)[i] = 0.4f * sinf(0.013f * (float)((size_t)hop * c->plane + i)) + 0.05f;
        ew(c, 1)[i] = 0.3f * cosf(0.017f * (float)((size_t)hop * c->plane + i));
        ew(c, 2)[i] = hop % 2 ? ew(c, 0)[i] : 0.5f * ew(c, 0)[i];
        ew(c, 3)[i] = hop % 2 ? ew(c, 1)[i] : 0.5f * ew(c, 1)[i];
    }
}

static int pre(Rig *c, DFN2HopIO *io) {
    return dfn2_stream_pre_process_freq(c->s, ew(c, 0), ew(c, 1), ew(c, 2), ew(c, 3), io);
}
static int post(Rig *c, int rc) {
    return dfn2_stream_post_process_freq(c->s, rc, ew(c, 4), ew(c, 5));
}

/* One call: pre, heads of `kind`, post with `status`. Returns the valid count, -9 on a contract error. */
static int hop(Rig *c, int h, int kind, int status, DFN2HopIO *io_out) {
    DFN2HopIO io;
    fill(c, h);
    if (pre(c, &io) != 1) return -9;
    if (io.action == STREAM_WORK_SUBMIT) heads(&io, &c->g, kind);
    if (post(c, status) != 1) return -9;
    if (io_out) *io_out = io;
    return dfn2_stream_valid_frames(c->s);
}

static void guards(const Row *r, const float *fwd, const float *inv) {
    Rig c;
    DFN2HopIO io;
    unsigned gen;
    if (rig_make(&c, r, 1, fwd, inv)) return;
    fill(&c, 0);
    CHECK(dfn2_stream_state_generation(c.s) == 1u, "N=%d: the generation after init is %u, want 1", r->N, dfn2_stream_state_generation(c.s));
    CHECK(post(&c, STREAM_RUN_OK) == STREAM_ERR_CONTRACT, "N=%d: post without pre accepted", r->N);
    CHECK(pre(&c, &io) == 1, "N=%d: pre", r->N);
    if (io.action == STREAM_WORK_SUBMIT) {   /* the job's tensors: N + 2 window frames in, N heads out, the model's own head set */
        CHECK(io.inputs.erb_elements == (size_t)(r->N + 2) * (size_t)r->n_erb, "N=%d: erb window elements", r->N);
        CHECK(io.outputs.erb_mask_elements == (size_t)r->N * (size_t)r->n_erb, "N=%d: erb_mask elements", r->N);
        CHECK((io.outputs.coefs_elements == 0) == (DFN2_TEST_MASK_ONLY != 0), "N=%d: coefs elements %zu for this model", r->N, io.outputs.coefs_elements);
    }
    CHECK(pre(&c, &io) == STREAM_ERR_CONTRACT, "N=%d: a second pre with the call pending", r->N);
    CHECK(dfn2_stream_set_atten_lim(c.s, 6.0f) == -1, "N=%d: set_atten_lim while pending", r->N);
    if (io.action == STREAM_WORK_SUBMIT) heads(&io, &c.g, 0);
    CHECK(post(&c, STREAM_RUN_OK) == 1, "N=%d: the refused second pre dropped the pending call", r->N);
    CHECK(dfn2_stream_set_atten_lim(c.s, 6.0f) == 0 && dfn2_stream_set_atten_lim(c.s, 0.0f) == 0, "N=%d: set_atten_lim between calls", r->N);
    CHECK(dfn2_stream_set_atten_lim(c.s, (float)NAN) == -1, "N=%d: a NaN limit accepted", r->N);
    CHECK(dfn2_stream_pre_process_freq(c.s, NULL, ew(&c, 1), ew(&c, 2), ew(&c, 3), &io) == STREAM_ERR_CONTRACT, "N=%d: a NULL plane accepted", r->N);
    /* reset with a call open drops it */
    gen = dfn2_stream_state_generation(c.s);
    CHECK(pre(&c, &io) == 1, "N=%d: pre after the refusals", r->N);
    dfn2_stream_reset(c.s);
    CHECK(dfn2_stream_state_generation(c.s) == gen + 1u, "N=%d: reset generation", r->N);
    CHECK(post(&c, STREAM_RUN_OK) == STREAM_ERR_CONTRACT, "N=%d: post after a reset that dropped the call", r->N);
    CHECK(pre(&c, &io) == 1, "N=%d: pre after reset", r->N);
    rig_free(&c);
}

/* A refused run: every frame of the call is the identity of the NOT_STARTED twin, the generation moves exactly once, and the next call
 * equals the twin's (the state is zeroed by the restart, not by the twin: the next hop is compared on output only). */
static void refusals(const Row *r, const float *fwd, const float *inv) {
    static const int kinds[] = { 1, 2, 3
#if !DFN2_TEST_MASK_ONLY
        , 4, 5, 6
#endif
    };
    size_t k;
    int warm, h;
    for (k = 0; k < sizeof kinds / sizeof kinds[0]; ++k) {
        Rig a, b;
        if (rig_make(&a, r, 1, fwd, inv)) return;
        if (rig_make(&b, r, 1, fwd, inv)) return;
        warm = r->L + 2;
        for (h = 0; h < warm; ++h) CHECK(hop(&a, h, 0, STREAM_RUN_OK, NULL) >= 0 && hop(&b, h, 0, STREAM_RUN_OK, NULL) >= 0, "warm hop %d", h);
        {
            const unsigned ga = dfn2_stream_state_generation(a.s), gb = dfn2_stream_state_generation(b.s);
            int va, vb;
            va = hop(&a, warm, (int)kinds[k], STREAM_RUN_OK, NULL);
            vb = hop(&b, warm, 0, STREAM_RUN_NOT_STARTED, NULL);
            CHECK(va == vb && va >= 0, "L=%d D=%d N=%d kind %d: valid %d vs %d", r->L, r->D, r->N, kinds[k], va, vb);
            CHECK(dfn2_stream_state_generation(a.s) == ga + 1u, "L=%d N=%d kind %d: generation %u -> %u, want +1", r->L, r->N, kinds[k],
                  ga, dfn2_stream_state_generation(a.s));
            CHECK(dfn2_stream_state_generation(b.s) == gb, "NOT_STARTED moved the generation");
            CHECK(memcmp(ew(&a, 4), ew(&b, 4), a.plane * sizeof(float)) == 0 && memcmp(ew(&a, 5), ew(&b, 5), a.plane * sizeof(float)) == 0,
                  "L=%d D=%d N=%d kind %d: the refused call is not the identity", r->L, r->D, r->N, kinds[k]);
            /* the refused heads were never read: both streams produce the same call afterwards */
            va = hop(&a, warm + 1, 0, STREAM_RUN_OK, NULL);
            vb = hop(&b, warm + 1, 0, STREAM_RUN_OK, NULL);
            CHECK(va == vb, "L=%d N=%d kind %d: valid after %d vs %d", r->L, r->N, kinds[k], va, vb);
        }
        rig_free(&a); rig_free(&b);
    }
}

/* A bin that is NaN, infinite or beyond the limit in any of the four planes, in the first or the last frame of the call, is refused
 * with STREAM_ERR_RANGE: no call opens, the generation stays, and the next call equals a stream that never saw it. */
static void range_refusal(const Row *r, const float *fwd, const float *inv) {
    static const float bad[] = { (float)NAN, (float)INFINITY, -1.0e30f };
    int plane, frame, v, h;
    for (plane = 0; plane < 4; ++plane) {
        for (frame = 0; frame < 2; ++frame) {
            for (v = 0; v < 3; ++v) {
                Rig a, b;
                DFN2HopIO io;
                if (rig_make(&a, r, 1, fwd, inv)) return;
                rig_make(&b, r, 1, fwd, inv);
                for (h = 0; h < r->L + 2; ++h) CHECK(hop(&a, h, 0, STREAM_RUN_OK, NULL) >= 0 && hop(&b, h, 0, STREAM_RUN_OK, NULL) >= 0, "warm hop %d", h);
                {
                    const unsigned ga = dfn2_stream_state_generation(a.s);
                    fill(&a, 90);
                    ew(&a, plane)[frame ? a.plane - 1u : 0u] = bad[v];
                    CHECK(pre(&a, &io) == STREAM_ERR_RANGE, "N=%d plane %d frame %d bad %d: not refused as out of range", r->N, plane, frame, v);
                    CHECK(dfn2_stream_state_generation(a.s) == ga, "N=%d: a refused bin moved the generation", r->N);
                    CHECK(post(&a, STREAM_RUN_OK) == STREAM_ERR_CONTRACT, "N=%d: a call is open after a refused bin", r->N);
                    CHECK(hop(&a, 91, 0, STREAM_RUN_OK, NULL) == hop(&b, 91, 0, STREAM_RUN_OK, NULL) &&
                          memcmp(ew(&a, 4), ew(&b, 4), a.plane * sizeof(float)) == 0 && memcmp(ew(&a, 5), ew(&b, 5), a.plane * sizeof(float)) == 0,
                          "N=%d plane %d: the call after a refused bin differs", r->N, plane);
                }
                rig_free(&a); rig_free(&b);
            }
        }
    }
}

static void generations(const Row *r, const float *fwd, const float *inv) {
    static const int statuses[] = { STREAM_RUN_OK, STREAM_RUN_NOT_STARTED, STREAM_RUN_FAILED, 777 };
    Rig c;
    size_t k;
    int h;
    unsigned gen;
    DFN2HopIO io;
    if (rig_make(&c, r, 1, fwd, inv)) return;
    /* a BYPASS hop (N == 1, the first L hops) ignores every status and moves nothing; its io is all zero */
    for (h = 0; h < r->L && r->N == 1; ++h) {
        fill(&c, h);
        gen = dfn2_stream_state_generation(c.s);
        CHECK(pre(&c, &io) == 1 && io.action == STREAM_WORK_BYPASS && io.state_generation == 0u && io.inputs.erb == NULL &&
              io.outputs.erb_mask == NULL, "L=%d: hop %d is not an all-zero BYPASS", r->L, h);
        CHECK(post(&c, STREAM_RUN_FAILED) == 1 && dfn2_stream_state_generation(c.s) == gen, "L=%d: a BYPASS hop moved the generation", r->L);
    }
    for (k = 0; k < sizeof statuses / sizeof statuses[0]; ++k) {
        const int want = statuses[k] == STREAM_RUN_OK || statuses[k] == STREAM_RUN_NOT_STARTED ? 0 : 1;
        gen = dfn2_stream_state_generation(c.s);
        CHECK(hop(&c, 40 + (int)k, 0, statuses[k], &io) >= -1, "hop");
        CHECK(dfn2_stream_state_generation(c.s) == gen + (unsigned)want, "L=%d N=%d status %d: generation %u -> %u, want +%d", r->L, r->N,
              statuses[k], gen, dfn2_stream_state_generation(c.s), want);
        CHECK(io.state_generation == gen, "L=%d: the tensors carry generation %u, want %u", r->L, io.state_generation, gen);
    }
    gen = dfn2_stream_state_generation(c.s);
    dfn2_stream_reset(c.s);
    CHECK(dfn2_stream_state_generation(c.s) == gen + 1u, "reset generation");
    rig_free(&c);
}

/* N == 1: the first L hops have no job and no spectrum, hop L carries the job, the first spectrum comes out at hop L + D. */
static void warmup(const Row *r, const float *fwd, const float *inv) {
    Rig c;
    int h;
    if (r->N != 1 || rig_make(&c, r, 1, fwd, inv)) return;
    for (h = 0; h < r->L + r->D + 3; ++h) {
        DFN2HopIO io;
        int valid;
        size_t i;
        fill(&c, h);
        CHECK(pre(&c, &io) == 1, "pre hop %d", h);
        CHECK((io.action == STREAM_WORK_SUBMIT) == (h >= r->L), "L=%d: hop %d action %d", r->L, h, (int)io.action);
        if (io.action == STREAM_WORK_SUBMIT) heads(&io, &c.g, 0);
        CHECK(post(&c, STREAM_RUN_OK) == 1, "post hop %d", h);
        valid = dfn2_stream_valid_frames(c.s);
        CHECK(valid == (h >= r->L + r->D ? 1 : 0), "L=%d D=%d: hop %d valid %d", r->L, r->D, h, valid);
        if (h < r->L + r->D) {
            int zero = 1;
            for (i = 0; i < c.plane; ++i) zero &= ew(&c, 4)[i] == 0.0f && ew(&c, 5)[i] == 0.0f;
            CHECK(zero, "L=%d D=%d: hop %d has output before the first spectrum", r->L, r->D, h);
        }
    }
    rig_free(&c);
}

/* Run-status table of the PCM entries: each status x the first job after a start and a steady job (at N == 1 the first
 * mask_lookahead hops have no job), and every call of N > 1 (one job each). A stand-in accelerator follows the documented
 * protocol (zero its state when io.state_generation changed); the rules predict:
 *   STREAM_RUN_OK            the run advanced the state;
 *   STREAM_RUN_NOT_STARTED   nothing ran: the state and the generation stay;
 *   any other value          the run may have corrupted the state: it is zeroed before the next run, generation + 1.
 * A hop without a job ignores the status and moves neither the state nor the generation. The failed call's PCM is the
 * bypass output, identical to a NOT_STARTED call's. */
typedef struct Device {
    int          state;      /* runs since the last zeroing; 1000 after a run that failed half way */
    unsigned int seen;       /* generation at the last zeroing */
} Device;

/* Heads from the device state; the run advances it. `status` != 0: the run fails after moving the state, except
 * STREAM_RUN_NOT_STARTED, which touches nothing. */
static int device_run(Device *dev, const DFN2HopIO *io, int status) {
    DFN2PrepostOutputs out = io->outputs;
    size_t i;
    if (status == STREAM_RUN_NOT_STARTED) return status;
    for (i = 0; i < out.erb_mask_elements; ++i) out.erb_mask[i] = 0.1f + 0.001f * (float)((dev->state + (int)i) % 97);
    for (i = 0; i < out.coefs_elements; ++i) out.coefs[i] = 0.002f * (float)((dev->state + (int)i) % 13);
    for (i = 0; i < out.alpha_elements; ++i) out.alpha[i] = 0.2f;
    if (status != 0) { dev->state = 1000; return status; }
    ++dev->state;
    return 0;
}

typedef struct DevRig {
    Rig rig;
    Device dev;
    int expect;              /* the state the rules predict */
} DevRig;

/* One call. job_status: the status the accelerator reports if the call carries a job (a call without one is given
 * STREAM_RUN_FAILED, which must be ignored). Returns the job's ordinal (0-based) or -1 for a call without a job. */
static int call_once(DevRig *st, int call_index, int job_ordinal, int fail_job, int fail_status, int16_t *pcm_out,
                     unsigned int *gen_before, unsigned int *gen_after) {
    const DFN2Grid *grid = &st->rig.g;
    int16_t pcm_in[1024];
    DFN2HopIO io;
    int k, status = 0, is_job;
    for (k = 0; k < grid->hop * grid->frames_per_call; ++k)
        pcm_in[k] = (int16_t)((((long long)k * 7 + call_index * 3) % 101 - 50) * 100);
    *gen_before = dfn2_stream_state_generation(st->rig.s);
    CHECK(dfn2_stream_pre_process(st->rig.s, pcm_in, &io) == 1, "pre_process at call %d", call_index);
    is_job = io.action == STREAM_WORK_SUBMIT;
    if (is_job) {
        int fail = (job_ordinal == fail_job);
        if (io.state_generation != st->dev.seen) { st->dev.state = 0; st->dev.seen = io.state_generation; }
        CHECK(st->dev.state == st->expect, "job %d: device state %d, rules predict %d", job_ordinal, st->dev.state, st->expect);
        status = device_run(&st->dev, &io, fail ? fail_status : 0);
    } else {
        status = STREAM_RUN_FAILED;
    }
    CHECK(dfn2_stream_post_process(st->rig.s, status, pcm_out) == 1, "post_process at call %d", call_index);
    *gen_after = dfn2_stream_state_generation(st->rig.s);
    return is_job ? job_ordinal : -1;
}

static void status_case(const Row *r, const float *fwd, const float *inv, int fail_status) {
    DevRig a, b;   /* a: the status under test; b: STREAM_RUN_NOT_STARTED at the same job */
    int fail_job, calls, h, pass, jobs_a = 0, jobs_b = 0, span, differs_after = 0;
    int16_t pcm_a[1024], pcm_b[1024];

    memset(&a, 0, sizeof a);
    memset(&b, 0, sizeof b);
    if (rig_make(&a.rig, r, 0, fwd, inv)) return;
    rig_make(&b.rig, r, 0, fwd, inv);
    a.dev.seen = b.dev.seen = dfn2_stream_state_generation(a.rig.s);
    span = a.rig.g.hop * r->N;   /* samples of one call */
    calls = r->N == 1 ? r->L + 10 : 10;
    /* Fail a steady job after two good runs, then (after a reset) the first job. */
    for (pass = 0; pass < 2; ++pass) {
        fail_job = pass == 0 ? 2 : 0;
        if (pass == 1) {   /* back to the start: the first L hops have no job again */
            dfn2_stream_reset(a.rig.s); dfn2_stream_reset(b.rig.s);
            a.expect = b.expect = 0; jobs_a = jobs_b = 0;
        }
        for (h = 0; h < calls; ++h) {
            unsigned int ga0, ga1, gb0, gb1;
            int ja = call_once(&a, h, jobs_a, fail_job, fail_status, pcm_a, &ga0, &ga1);
            int jb = call_once(&b, h, jobs_b, fail_job, STREAM_RUN_NOT_STARTED, pcm_b, &gb0, &gb1);
            CHECK((ja >= 0) == (jb >= 0), "L=%d N=%d: job cadence differs", r->L, r->N);
            if (ja < 0) {   /* no job: the status is ignored and nothing moves */
                CHECK(ga1 == ga0 && gb1 == gb0, "L=%d N=%d call %d: generation moved on a call without a job", r->L, r->N, h);
                continue;
            }
            if (ja == fail_job) {
                int dirty = fail_status != 0 && fail_status != STREAM_RUN_NOT_STARTED;
                CHECK(ga1 == ga0 + (dirty ? 1u : 0u), "L=%d N=%d status %d: generation %u -> %u, want %s", r->L, r->N, fail_status, ga0, ga1, dirty ? "+1" : "unchanged");
                CHECK(gb1 == gb0, "NOT_STARTED: generation %u -> %u, want unchanged", gb0, gb1);
                a.expect = dirty ? 0 : a.expect + (fail_status == 0 ? 1 : 0);   /* b: nothing ran, unchanged */
                if (fail_status != 0)
                    CHECK(memcmp(pcm_a, pcm_b, (size_t)span * sizeof(int16_t)) == 0,
                          "L=%d N=%d status %d: failed call's PCM is not the bypass output", r->L, r->N, fail_status);
            } else {
                CHECK(ga1 == ga0 && gb1 == gb0, "job %d ok: generation moved", ja);
                ++a.expect; ++b.expect;
            }
            if (ja > fail_job && memcmp(pcm_a, pcm_b, (size_t)span * sizeof(int16_t)) != 0) differs_after = 1;
            jobs_a = ja + 1; jobs_b = jb + 1;
        }
    }
    /* A dirty status zeroes the state and NOT_STARTED keeps it, so the runs after the failed one differ. */
    if (fail_status != 0 && fail_status != STREAM_RUN_NOT_STARTED)
        CHECK(differs_after, "L=%d N=%d: status %d: later output equals the NOT_STARTED stream's", r->L, r->N, fail_status);
    rig_free(&a.rig); rig_free(&b.rig);
}

static void status_table(const Row *r, const float *fwd, const float *inv) {
    static const int statuses[] = { 0, STREAM_RUN_NOT_STARTED, STREAM_RUN_FAILED, 1, 7, STREAM_RUN_NOT_STARTED + 1,
                                    STREAM_RUN_NOT_STARTED - 1, INT_MAX, INT_MIN };
    size_t i;
    for (i = 0; i < sizeof statuses / sizeof statuses[0]; ++i) status_case(r, fwd, inv, statuses[i]);
}

/* The pool descriptor records the whole grid: a descriptor made for a grid that differs in one value is refused by init (also with
 * its size and alignment forged equal), accepted for its own grid, the hashes differ pairwise, and a refusal writes nothing. */
enum { V_SAMPLE_RATE, V_N_FFT, V_N_ERB, V_DF_BINS, V_MASK_LOOKAHEAD, V_DF_LOOKAHEAD, V_FRAMES, N_VARIANTS };

static int variant_cfg(DFN2StreamConfig *cfg, const Row *r, int which, float *fwd, float *inv) {
    DFN2GridSpec spec;
    memset(&spec, 0, sizeof spec);
    spec.sample_rate = r->sr; spec.n_fft = r->fft; spec.n_erb = r->n_erb; spec.df_bins = 96;
    dfn2_test_spec_model(&spec, r->D);
    spec.mask_lookahead = r->L; spec.frames_per_call = r->N;
    if (which == V_SAMPLE_RATE) spec.sample_rate += 1000;
    if (which == V_N_FFT) spec.n_fft /= 2;
    if (which == V_N_ERB) spec.n_erb -= 4;
    if (which == V_DF_BINS) spec.df_bins -= 4;
    if (which == V_MASK_LOOKAHEAD) spec.mask_lookahead = r->L ? r->L - 1 : 1;
    if (which == V_DF_LOOKAHEAD) spec.df_lookahead = DFN2_TEST_MASK_ONLY ? 0 : spec.df_lookahead + 1;
    if (which == V_FRAMES) spec.frames_per_call = r->N + 1;
    memset(cfg, 0, sizeof *cfg);
    if (dfn2_grid_make(&spec, &cfg->grid) != DFN2_GRID_OK) return -1;
    {   /* tables of the variant's own size: a partition of unity */
        const int nb = cfg->grid.n_bins, ne = cfg->grid.n_erb;
        size_t k;
        for (k = 0; k < (size_t)nb * (size_t)ne; ++k) fwd[k] = (float)(k % 17) * 0.01f;
        erb_fixture_split_inv(inv, nb, ne, 1);
    }
    cfg->freq_only = 1; cfg->erb_fwd = fwd; cfg->erb_inv = inv;
    return 0;
}

static void grid_identity(const Row *r) {
    static float fwd[600 * 64], inv[600 * 64];
    DFN2StreamConfig base, cfg[N_VARIANTS];
    StreamPoolDesc rb, rv[N_VARIANTS], forged;
    void *pool = NULL;
    unsigned char *before = NULL;
    size_t most;
    int v, w, have[N_VARIANTS];
    if (variant_cfg(&base, r, -1, fwd, inv) != 0) { CHECK(0, "variant base"); return; }
    CHECK(dfn2_stream_get_mem_size(&base, &rb) == 0, "grid identity: base sizing");
    most = (size_t)rb.bytes;
    for (v = 0; v < N_VARIANTS; ++v) {
        static float vf[600 * 64], vi[600 * 64];
        have[v] = variant_cfg(&cfg[v], r, v, vf, vi) == 0 && memcmp(&cfg[v].grid, &base.grid, sizeof base.grid) != 0 &&
                  dfn2_stream_get_mem_size(&cfg[v], &rv[v]) == 0;
        if (!have[v]) continue;
        CHECK(rv[v].build_flags_hash != rb.build_flags_hash, "grid identity: variant %d has the base's hash", v);
        for (w = 0; w < v; ++w) CHECK(!have[w] || rv[v].build_flags_hash != rv[w].build_flags_hash, "grid identity: variants %d and %d share a hash", v, w);
        if ((size_t)rv[v].bytes > most) most = (size_t)rv[v].bytes;
    }
    if (posix_memalign(&pool, 16, most) != 0 || !(before = (unsigned char *)malloc(most))) exit(2);
    for (v = 0; v < N_VARIANTS; ++v) {
        static float vf[600 * 64], vi[600 * 64];
        DFN2StreamConfig own;
        if (!have[v] || variant_cfg(&own, r, v, vf, vi) != 0) continue;
        CHECK(dfn2_stream_init(&own, pool, most, &rv[v]) != NULL, "grid identity: variant %d refused for its own grid", v);
        memcpy(before, pool, most);
        CHECK(dfn2_stream_init(&base, pool, most, &rv[v]) == NULL, "grid identity: variant %d descriptor accepted for the base grid", v);
        CHECK(dfn2_stream_init(&own, pool, most, &rb) == NULL, "grid identity: the base descriptor accepted for variant %d", v);
        forged = rv[v]; forged.bytes = rb.bytes; forged.alignment = rb.alignment;
        CHECK(dfn2_stream_init(&base, pool, most, &forged) == NULL, "grid identity: variant %d forged to the base's size accepted", v);
        CHECK(memcmp(pool, before, most) == 0, "grid identity: a refusal wrote the pool (variant %d)", v);
    }
    free(before); free(pool);
    for (v = 0, w = 0; v < N_VARIANTS; ++v) w += have[v];
    CHECK(w >= 3, "grid identity: only %d valid variants", w);
}

int main(void) {
    char detail[64];
    size_t i;
    for (i = 0; i < sizeof ROWS / sizeof ROWS[0]; ++i) {
        const Row *r = &ROWS[i];
        const int nb = r->fft / 2 + 1;
        float *fwd = (float *)malloc((size_t)nb * (size_t)r->n_erb * sizeof(float));
        float *inv = (float *)malloc((size_t)nb * (size_t)r->n_erb * sizeof(float));
        size_t k;
        for (k = 0; k < (size_t)nb * (size_t)r->n_erb; ++k) fwd[k] = (float)(k % 17) * 0.01f;
        erb_fixture_split_inv(inv, nb, r->n_erb, 1);
        guards(r, fwd, inv);
        refusals(r, fwd, inv);
        range_refusal(r, fwd, inv);
        generations(r, fwd, inv);
        warmup(r, fwd, inv);
        status_table(r, fwd, inv);
        grid_identity(r);
        free(fwd); free(inv);
    }
    snprintf(detail, sizeof detail, "%d grid(s), %d checks", (int)(sizeof ROWS / sizeof ROWS[0]), g_checks);
    return stream_test_summary("lifecycle", DFN2_TEST_MASK_ONLY ? "mask_only" : "full", detail);
}
