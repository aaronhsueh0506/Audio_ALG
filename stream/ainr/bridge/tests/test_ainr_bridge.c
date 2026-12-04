/* ainr_bridge acceptance test. The bridge embeds no model, so the model here is a delay of L frames
 * that hands back one lane's spectrum (the first L frames are zero, as a stage of lookahead L emits).
 * Rows:
 *   config      the grids and lookahead range accepted, everything else refused; descriptor gate and
 *               untouched pool on refusal;
 *   schedule    frames per hop (0,1,1,1 / 1,2) and the cumulative count; silence in, silence out;
 *   delay       the exact added delay equals the independent sum (prefill + group delays + (L + 1)
 *               frames) and an impulse in the apply lane lands there, for L = 0..3;
 *   lanes       the estimate lane reaches the output only through a model that reads it, and the two
 *               lanes are bit-for-bit symmetric;
 *   tolerance   a band-limited signal comes back as itself, delayed, within the resamplers' error;
 *   reset       N hops, reset, N hops equals a fresh instance;
 *   contract    the phased calls refuse every out-of-order use and change nothing when they do; an
 *               opened frame's out_spec starts zero;
 *   synthesis   ainr_bridge_reset_synthesis(): the host hops equal an independent audiolib synthesis
 *               that clears on that hop, the counters and the later output are untouched.
 * Standalone (audiolib only): no DFN2, no ERB tables. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ainr_bridge.h"
#include "ainr_bridge_internal.h"
#include "stream_mem.h"
#include "stream_test.h"
#include "audio_stft.h"
#include "fft_wrapper.h"

#define MAX_FFT 512
#define MAX_BINS (MAX_FFT / 2 + 1)
#define HOPS 200
#define MAX_L 3
#define PI_D 3.14159265358979323846

typedef struct Grid { int sr; int fft; } Grid;
static const Grid GRIDS[] = { {16000, 256}, {16000, 512}, {8000, 256} };
#define N_GRIDS 3

/* ---- host-side analysis: frame = [previous hop, this hop] * sqrt-Hann ---------------------- */
typedef struct Analyzer {
    FftHandle *fft;
    int hop;
    float win[MAX_FFT], frame[MAX_FFT], prev[MAX_FFT / 2];
} Analyzer;

static int analyzer_init(Analyzer *a, int fft_n) {
    int i;
    a->fft = fft_create(fft_n);
    if (!a->fft) return -1;
    a->hop = fft_n / 2;
    ac_window_build(a->win, fft_n);
    for (i = 0; i < fft_n; ++i) a->frame[i] = 0.0f;
    memset(a->prev, 0, sizeof(a->prev));
    return 0;
}
static void analyzer_reset(Analyzer *a) { memset(a->prev, 0, sizeof(a->prev)); }
static void analyzer_push(Analyzer *a, const float *hop, Complex *spec) {
    int k;
    for (k = 0; k < a->hop; ++k) {
        a->frame[k] = a->prev[k] * a->win[k];
        a->frame[a->hop + k] = hop[k] * a->win[a->hop + k];
    }
    fft_forward(a->fft, a->frame, spec);
    memcpy(a->prev, hop, (size_t)a->hop * sizeof(float));
}

/* ---- the model: a delay of L frames on one lane ------------------------------------------- */
enum { LANE_APPLY, LANE_ESTIMATE, LANE_NONE };
typedef struct Model {
    int lane, lookahead, slot;
    Complex ring[MAX_L + 1][AINR_BRIDGE_MODEL_BINS];
} Model;

static void model_reset(Model *m, int lane, int lookahead) {
    memset(m, 0, sizeof(*m));
    m->lane = lane;
    m->lookahead = lookahead;
}

/* Answers one open frame: out = the lane's spectrum of L frames ago (zero before that). */
static void model_run(Model *m, const AinrBridgeFrame *f) {
    const Complex *in = m->lane == LANE_APPLY ? f->apply_spec : f->estimate_spec;
    Complex *slot = m->ring[m->slot];
    if (m->lane == LANE_NONE) return;
    if (m->lookahead == 0) {
        memcpy(f->out_spec, in, sizeof(Complex) * AINR_BRIDGE_MODEL_BINS);
        return;
    }
    memcpy(f->out_spec, slot, sizeof(Complex) * AINR_BRIDGE_MODEL_BINS);   /* the oldest */
    memcpy(slot, in, sizeof(Complex) * AINR_BRIDGE_MODEL_BINS);
    m->slot = (m->slot + 1) % m->lookahead;
}

static int run_hop(AinrBridge *b, Model *m, const Complex *se, const Complex *sa, float *out) {
    AinrBridgeFrame f;
    int r;
    if (ainr_bridge_begin(b, se, sa) != 0) return -1;
    while ((r = ainr_bridge_model_begin(b, &f)) == 1) {
        model_run(m, &f);
        if (ainr_bridge_model_end(b) != 0) return -1;
    }
    if (r < 0) return -1;
    return ainr_bridge_finish(b, out);
}

static float g_signal[HOPS * (MAX_FFT / 2)];
static float g_other[HOPS * (MAX_FFT / 2)];
static float g_out[HOPS * (MAX_FFT / 2)];
static float g_out_b[HOPS * (MAX_FFT / 2)];

/* Runs `hops` hops of est/app (NULL = silence) through b with model m; returns the total frames. */
static int run_stream(AinrBridge *b, Model *m, Analyzer *ae, Analyzer *ap, const float *est,
                      const float *app, int hops, float *out, int *schedule, int schedule_len) {
    static Complex se[MAX_BINS], sa[MAX_BINS];
    static float silence[MAX_FFT / 2];
    int hop = ae->hop, t, last;
    long long total = 0;
    memset(silence, 0, sizeof(silence));
    for (t = 0; t < hops; ++t) {
        analyzer_push(ae, est ? est + t * hop : silence, se);
        analyzer_push(ap, app ? app + t * hop : silence, sa);
        if (run_hop(b, m, se, sa, out + t * hop) != 0) return -1;
        ainr_bridge_get_counters(b, &total, &last);
        if (schedule && t < schedule_len) schedule[t] = last;
    }
    return (int)total;
}

/* prefill (the schedule's largest deficit, per grid) + 16 + 16 group delays, plus (L + 1) 48 kHz
 * hops of model delay, in sixths of a host sample. */
static int expected_delay_sixths(int sr, int hop, int lookahead) {
    int prefill = (sr == 16000 && hop == 128) ? 128 : (sr == 16000 && hop == 256) ? 85 : 42;
    return (prefill + 16 + 16) * 6 + (int)((long long)(lookahead + 1) * 512 * sr / 8000);
}

static AinrBridge *make(int sr, int fft, int lookahead) {
    AinrBridgeConfig cfg = ainr_bridge_default_config(sr, lookahead);
    AinrBridgeMemReq req;
    AinrBridge *b;
    void *mem = NULL;
    cfg.fft_size = fft;
    if (ainr_bridge_get_mem_size(&cfg, &req) != 0 || posix_memalign(&mem, req.alignment, (size_t)req.bytes) != 0) return NULL;
    if (ainr_bridge_init(&cfg, mem, (size_t)req.bytes, &req, &b) != 0) { free(mem); return NULL; }
    return b;
}

/* The bridge sits at the base of the pool make() allocated. */
static void release(AinrBridge *b) { free(b); }

/* ---- config and descriptor rows ----------------------------------------------------------- */
static int test_config(void) {
    AinrBridgeConfig cfg;
    AinrBridgeMemReq req, bad, other;
    AinrBridge *b;
    unsigned char *snapshot;
    void *mem = NULL;
    int g, l;

    REQUIRE(sizeof(AinrBridgeMemReq) == 32u, "config row %d", 1);
    REQUIRE(ainr_bridge_get_mem_size(NULL, &req) != 0, "config row %d", 2);
    cfg = ainr_bridge_default_config(16000, 1);
    REQUIRE(ainr_bridge_get_mem_size(&cfg, NULL) != 0, "config row %d", 3);
    REQUIRE(ainr_bridge_get_mem_size(&cfg, &req) == 0, "config row %d", 4);
    REQUIRE(req.descriptor_version == STREAM_POOL_DESC_VERSION &&
          req.layout_version == AINR_BRIDGE_LAYOUT_VERSION &&
          req.reserved0 == 0u && req.alignment == 16u && req.reserved1 == 0u &&
          req.bytes > 0u && req.bytes % 16u == 0u, "config row %d", 5);
    for (g = 0; g < N_GRIDS; ++g)
        for (l = 0; l <= AINR_BRIDGE_MAX_LOOKAHEAD; ++l) {
            cfg = ainr_bridge_default_config(GRIDS[g].sr, l);
            cfg.fft_size = GRIDS[g].fft;
            REQUIRE(ainr_bridge_get_mem_size(&cfg, &req) == 0, "config row %d", 6);
        }
    /* refused: rates, fft sizes the rate does not offer, lookahead outside the range */
    cfg = ainr_bridge_default_config(48000, 1);  REQUIRE(ainr_bridge_get_mem_size(&cfg, &req) != 0, "config row %d", 10);
    cfg = ainr_bridge_default_config(44100, 1);  REQUIRE(ainr_bridge_get_mem_size(&cfg, &req) != 0, "config row %d", 11);
    cfg = ainr_bridge_default_config(32000, 1);  REQUIRE(ainr_bridge_get_mem_size(&cfg, &req) != 0, "config row %d", 12);
    cfg = ainr_bridge_default_config(8000, 1);   cfg.fft_size = 512;  REQUIRE(ainr_bridge_get_mem_size(&cfg, &req) != 0, "config row %d", 13);
    cfg = ainr_bridge_default_config(16000, 1);  cfg.fft_size = 1024; REQUIRE(ainr_bridge_get_mem_size(&cfg, &req) != 0, "config row %d", 14);
    cfg = ainr_bridge_default_config(16000, 1);  cfg.fft_size = 128;  REQUIRE(ainr_bridge_get_mem_size(&cfg, &req) != 0, "config row %d", 15);
    cfg = ainr_bridge_default_config(8000, 1);   cfg.fft_size = 128;  REQUIRE(ainr_bridge_get_mem_size(&cfg, &req) != 0, "config row %d", 16);
    cfg = ainr_bridge_default_config(16000, -1); REQUIRE(ainr_bridge_get_mem_size(&cfg, &req) != 0, "config row %d", 17);
    cfg = ainr_bridge_default_config(16000, AINR_BRIDGE_MAX_LOOKAHEAD + 1);
    REQUIRE(ainr_bridge_get_mem_size(&cfg, &req) != 0, "config row %d", 18);
    REQUIRE(ainr_bridge_init(&cfg, NULL, 0u, &req, &b) != 0 && b == NULL, "config row %d", 19);
    REQUIRE(ainr_bridge_init(&cfg, NULL, 0u, NULL, &b) != 0, "config row %d", 48);   /* the descriptor is required */
    /* the descriptor tells the grids and the lookahead apart (a pool recorded for another is refused) */
    cfg = ainr_bridge_default_config(16000, 1);
    REQUIRE(ainr_bridge_get_mem_size(&cfg, &req) == 0, "config row %d", 20);
    cfg = ainr_bridge_default_config(16000, 2);
    REQUIRE(ainr_bridge_get_mem_size(&cfg, &other) == 0 && other.build_flags_hash != req.build_flags_hash, "config row %d", 21);
    cfg = ainr_bridge_default_config(8000, 1);
    REQUIRE(ainr_bridge_get_mem_size(&cfg, &other) == 0 && other.build_flags_hash != req.build_flags_hash, "config row %d", 22);
    cfg = ainr_bridge_default_config(16000, 1); cfg.fft_size = 512;
    REQUIRE(ainr_bridge_get_mem_size(&cfg, &other) == 0 && other.build_flags_hash != req.build_flags_hash, "config row %d", 23);

    cfg = ainr_bridge_default_config(16000, 1);
    REQUIRE(posix_memalign(&mem, req.alignment, (size_t)req.bytes + 16u) == 0, "config row %d", 30);
    snapshot = (unsigned char *)malloc((size_t)req.bytes);
    REQUIRE(snapshot != NULL, "config row %d", 31);
    REQUIRE(ainr_bridge_init(&cfg, mem, (size_t)req.bytes, &req, &b) == 0 && b != NULL, "config row %d", 32);
    memset(mem, 0xA5, (size_t)req.bytes);
    memcpy(snapshot, mem, (size_t)req.bytes);
    bad = req; bad.build_flags_hash ^= 1u;
    REQUIRE(ainr_bridge_init(&cfg, mem, (size_t)req.bytes, &bad, &b) != 0, "config row %d", 33);
    bad = req; bad.layout_version += 1u;
    REQUIRE(ainr_bridge_init(&cfg, mem, (size_t)req.bytes, &bad, &b) != 0, "config row %d", 34);
    bad = req; bad.reserved0 += 1u;
    REQUIRE(ainr_bridge_init(&cfg, mem, (size_t)req.bytes, &bad, &b) != 0, "config row %d", 35);
    bad = req; bad.bytes -= 16u;   /* a recorded size other than what this build needs */
    REQUIRE(ainr_bridge_init(&cfg, mem, (size_t)req.bytes, &bad, &b) != 0, "config row %d", 36);
    bad = req; bad.bytes += 16u;
    REQUIRE(ainr_bridge_init(&cfg, mem, (size_t)req.bytes, &bad, &b) != 0, "config row %d", 49);
    bad = req; bad.descriptor_version += 1u;
    REQUIRE(ainr_bridge_init(&cfg, mem, (size_t)req.bytes, &bad, &b) != 0, "config row %d", 45);
    bad = req; bad.reserved1 = 1u;
    REQUIRE(ainr_bridge_init(&cfg, mem, (size_t)req.bytes, &bad, &b) != 0, "config row %d", 46);
    bad = req; bad.alignment = 0u;
    REQUIRE(ainr_bridge_init(&cfg, mem, (size_t)req.bytes, &bad, &b) != 0, "config row %d", 47);
    REQUIRE(ainr_bridge_init(&cfg, mem, (size_t)req.bytes - 16u, &req, &b) != 0, "config row %d", 37);
    REQUIRE(ainr_bridge_init(&cfg, (unsigned char *)mem + 8, (size_t)req.bytes, &req, &b) != 0, "config row %d", 38);   /* misaligned */
    REQUIRE(ainr_bridge_init(&cfg, NULL, (size_t)req.bytes, &req, &b) != 0, "config row %d", 39);
    REQUIRE(memcmp(snapshot, mem, (size_t)req.bytes) == 0, "config row %d", 40);   /* a refusal leaves the pool as it was */
    REQUIRE(ainr_bridge_init(&cfg, mem, (size_t)req.bytes + 16u, &req, &b) == 0 && b != NULL, "config row %d", 41);   /* a larger block is fine */
    free(snapshot);
    free(mem);
    printf("ainr_bridge: 16 kHz / fft 256 pool %llu bytes, descriptor hash %08x\n",
           (unsigned long long)req.bytes, req.build_flags_hash);
    /* NULL is safe everywhere */
    ainr_bridge_reset(NULL);
    REQUIRE(ainr_bridge_reset_synthesis(NULL) == -1 && ainr_bridge_hop_size(NULL) == -1 &&
          ainr_bridge_n_freqs(NULL) == -1 && ainr_bridge_added_delay_samples(NULL) == -1 &&
          ainr_bridge_get_host_hops(NULL, NULL, NULL) == -1, "config row %d", 42);
    {
        long long f = 5; int h = 5, n = 0, d = 0;
        ainr_bridge_get_counters(NULL, &f, &h);
        REQUIRE(f == 0 && h == 0, "config row %d", 43);
        REQUIRE(ainr_bridge_added_delay_exact(NULL, &n, &d) == -1, "config row %d", 44);
    }
    return 0;
}

/* ---- schedule, delay, lanes, tolerance, reset parity, per grid and lookahead -------------- */
static int test_grid(const Grid *g, int lookahead, int verbose) {
    AinrBridge *b = make(g->sr, g->fft, lookahead);
    Model m;
    Analyzer ae, ap;
    const int hop = g->fft / 2, n = HOPS * hop, impulse_at = 40 * hop + 7;
    int schedule[16], t, k, delay, num = 0, den = 0, frames, peak = -1;
    double exact, centroid = 0.0, mass = 0.0, near_e = 0.0, total_e = 0.0;
    float peak_abs = 0.0f, max_err = 0.0f;

    REQUIRE(b != NULL, "%d/%d L=%d row %d", g->sr, g->fft, lookahead, 1);
    REQUIRE(ainr_bridge_hop_size(b) == hop && ainr_bridge_n_freqs(b) == g->fft / 2 + 1, "%d/%d L=%d row %d", g->sr, g->fft, lookahead, 2);
    delay = ainr_bridge_added_delay_samples(b);
    REQUIRE(ainr_bridge_added_delay_exact(b, &num, &den) == 0 && den == AINR_BRIDGE_DELAY_DENOMINATOR &&
          num == expected_delay_sixths(g->sr, hop, lookahead) && delay == num / den, "%d/%d L=%d row %d", g->sr, g->fft, lookahead, 3);
    exact = (double)num / (double)den;
    REQUIRE(analyzer_init(&ae, g->fft) == 0 && analyzer_init(&ap, g->fft) == 0, "%d/%d L=%d row %d", g->sr, g->fft, lookahead, 4);

    /* schedule and cumulative count; silence in, silence out */
    model_reset(&m, LANE_APPLY, lookahead);
    frames = run_stream(b, &m, &ae, &ap, NULL, NULL, HOPS, g_out, schedule, 16);
    REQUIRE(frames == (int)(((long long)HOPS * hop * 48000 / g->sr) / 512), "%d/%d L=%d row %d", g->sr, g->fft, lookahead, 5);
    for (t = 0; t < 16; ++t) {
        int want = (g->sr == 16000 && g->fft == 256) ? (t % 4 == 0 ? 0 : 1) : (t % 2 == 0 ? 1 : 2);
        REQUIRE(schedule[t] == want, "%d/%d L=%d row %d", g->sr, g->fft, lookahead, 6);
    }
    for (k = 0; k < n; ++k) REQUIRE(g_out[k] == 0.0f, "%d/%d L=%d row %d", g->sr, g->fft, lookahead, 7);

    /* impulse in the apply lane: lands hop + the exact added delay later (the hop is the host-style
     * WOLA the bridge performs on the lane); the round trip is a symmetric band-limited kernel, so its
     * centroid is that position to a fraction of a sample */
    ainr_bridge_reset(b); analyzer_reset(&ae); analyzer_reset(&ap); model_reset(&m, LANE_APPLY, lookahead);
    memset(g_signal, 0, sizeof(g_signal));
    g_signal[impulse_at] = 1.0f;
    REQUIRE(run_stream(b, &m, &ae, &ap, NULL, g_signal, HOPS, g_out, NULL, 0) >= 0, "%d/%d L=%d row %d", g->sr, g->fft, lookahead, 8);
    for (k = 0; k < n; ++k) {
        float a = fabsf(g_out[k]);
        total_e += (double)a * a;
        if (a > peak_abs) { peak_abs = a; peak = k; }
    }
    REQUIRE(peak >= 24 && peak + 24 < n, "%d/%d L=%d row %d", g->sr, g->fft, lookahead, 9);
    for (k = peak - 24; k <= peak + 24; ++k) { centroid += (double)k * g_out[k]; mass += g_out[k]; }
    centroid /= mass;
    REQUIRE(fabs(centroid - (double)(impulse_at + hop) - exact) <= 0.01 &&
            fabs((double)peak - (double)(impulse_at + hop) - exact) < 0.5,
            "%d/%d L=%d: impulse at %d -> peak %d centroid %.4f, expected %.4f", g->sr, g->fft, lookahead, impulse_at,
            peak, centroid, (double)(impulse_at + hop) + exact);
    for (k = peak - 8; k <= peak + 8; ++k) near_e += (double)g_out[k] * g_out[k];
    REQUIRE(near_e >= 0.9 * total_e, "%d/%d L=%d row %d", g->sr, g->fft, lookahead, 11);

    /* tolerance identity: three tones in the apply lane come back as themselves, delayed; the estimate
     * lane carries a different signal that an apply-lane model must ignore */
    ainr_bridge_reset(b); analyzer_reset(&ae); analyzer_reset(&ap); model_reset(&m, LANE_APPLY, lookahead);
    for (k = 0; k < n; ++k) {
        float ts = (float)k / (float)g->sr;
        g_signal[k] = 0.3f * sinf(2.0f * (float)PI_D * 300.0f * ts) + 0.2f * sinf(2.0f * (float)PI_D * 1000.0f * ts) +
                      0.1f * sinf(2.0f * (float)PI_D * 2500.0f * ts);
        g_other[k] = 0.5f * sinf(2.0f * (float)PI_D * 700.0f * ts);
    }
    REQUIRE(run_stream(b, &m, &ae, &ap, g_other, g_signal, HOPS, g_out, NULL, 0) >= 0, "%d/%d L=%d row %d", g->sr, g->fft, lookahead, 12);
    for (k = 4 * hop + delay + 2 * g->fft; k < n; ++k) {
        double ts = ((double)k - (double)hop - exact) / (double)g->sr;
        double ref = 0.3 * sin(2.0 * PI_D * 300.0 * ts) + 0.2 * sin(2.0 * PI_D * 1000.0 * ts) +
                     0.1 * sin(2.0 * PI_D * 2500.0 * ts);
        float err = fabsf(g_out[k] - (float)ref);
        if (err > max_err) max_err = err;
    }
    if (verbose)
        printf("ainr_bridge: %d Hz / fft %d / L %d: added delay %d + %d/%d samples, round-trip max error %.2e\n",
               g->sr, g->fft, lookahead, delay, num - delay * den, den, (double)max_err);
    REQUIRE(max_err < 5e-3f, "%d/%d L=%d row %d", g->sr, g->fft, lookahead, 13);
    /* the shipped added delays at lookahead 2, in samples of the host rate: 16 kHz / 256 and 512, 8 kHz / 256 */
    if (lookahead == 2) REQUIRE(delay == (g->sr == 8000 ? 330 : g->fft == 256 ? 672 : 629), "%d/%d L=%d row %d", g->sr, g->fft, lookahead, 26);

    /* lanes: an apply-lane model never passes the estimate lane; an estimate-lane model passes it (and
     * not the apply lane); a model that answers nothing leaves silence */
    ainr_bridge_reset(b); analyzer_reset(&ae); analyzer_reset(&ap); model_reset(&m, LANE_APPLY, lookahead);
    REQUIRE(run_stream(b, &m, &ae, &ap, g_other, NULL, HOPS, g_out_b, NULL, 0) >= 0, "%d/%d L=%d row %d", g->sr, g->fft, lookahead, 14);
    for (k = 0; k < n; ++k) REQUIRE(g_out_b[k] == 0.0f, "%d/%d L=%d row %d", g->sr, g->fft, lookahead, 15);
    ainr_bridge_reset(b); analyzer_reset(&ae); analyzer_reset(&ap); model_reset(&m, LANE_ESTIMATE, lookahead);
    REQUIRE(run_stream(b, &m, &ae, &ap, NULL, g_signal, HOPS, g_out_b, NULL, 0) >= 0, "%d/%d L=%d row %d", g->sr, g->fft, lookahead, 16);
    for (k = 0; k < n; ++k) REQUIRE(g_out_b[k] == 0.0f, "%d/%d L=%d row %d", g->sr, g->fft, lookahead, 17);
    /* the lanes are symmetric: the tones in the estimate lane through an estimate-lane model come back
     * bit for bit as the tolerance run above (tones in the apply lane, apply-lane model) */
    ainr_bridge_reset(b); analyzer_reset(&ae); analyzer_reset(&ap); model_reset(&m, LANE_ESTIMATE, lookahead);
    REQUIRE(run_stream(b, &m, &ae, &ap, g_signal, g_other, HOPS, g_out_b, NULL, 0) >= 0, "%d/%d L=%d row %d", g->sr, g->fft, lookahead, 18);
    REQUIRE(memcmp(g_out, g_out_b, (size_t)n * sizeof(float)) == 0, "%d/%d L=%d row %d", g->sr, g->fft, lookahead, 19);
    ainr_bridge_reset(b); analyzer_reset(&ae); analyzer_reset(&ap); model_reset(&m, LANE_NONE, lookahead);
    REQUIRE(run_stream(b, &m, &ae, &ap, g_other, g_signal, HOPS, g_out_b, NULL, 0) >= 0, "%d/%d L=%d row %d", g->sr, g->fft, lookahead, 20);
    for (k = 0; k < n; ++k) REQUIRE(g_out_b[k] == 0.0f, "%d/%d L=%d row %d", g->sr, g->fft, lookahead, 21);

    /* reset parity: 40 hops, reset, 40 hops equals a fresh instance */
    ainr_bridge_reset(b); analyzer_reset(&ae); analyzer_reset(&ap); model_reset(&m, LANE_APPLY, lookahead);
    REQUIRE(run_stream(b, &m, &ae, &ap, g_other, g_signal, 40, g_out, NULL, 0) >= 0, "%d/%d L=%d row %d", g->sr, g->fft, lookahead, 22);
    ainr_bridge_reset(b); analyzer_reset(&ae); analyzer_reset(&ap); model_reset(&m, LANE_APPLY, lookahead);
    REQUIRE(run_stream(b, &m, &ae, &ap, g_other, g_signal, 40, g_out + 40 * hop, NULL, 0) >= 0, "%d/%d L=%d row %d", g->sr, g->fft, lookahead, 23);
    REQUIRE(memcmp(g_out, g_out + 40 * hop, (size_t)40 * hop * sizeof(float)) == 0, "%d/%d L=%d row %d", g->sr, g->fft, lookahead, 24);
    {
        long long f; int lh;
        ainr_bridge_get_counters(b, &f, &lh);
        REQUIRE(f == (long long)((40LL * hop * 48000 / g->sr) / 512), "%d/%d L=%d row %d", g->sr, g->fft, lookahead, 25);   /* the counters restart too */
    }

    fft_destroy(ae.fft);
    fft_destroy(ap.fft);
    release(b);
    return 0;
}

/* ---- the phased contract -------------------------------------------------------------------- */
/* Every hop of every grid: finish refuses, and changes nothing, while a due frame is unfetched
 * (before the hop's first frame) and while a frame is open (between a model_begin and its model_end);
 * the same hop then completes normally. `frames_by_hop` is the schedule's count for the hop (pinned in
 * test_grid), so the refusal is checked on exactly the hops where a frame is due. With the calibrated
 * prefill the output FIFO cannot serve a hop while a frame is due or open (probed: out_fill < hop at
 * every one of these points on all three grids), so finish's phase and fill guards and its FIFO guard
 * refuse the same calls; the guards are the contract, the FIFO guard is what a test can tell apart. */
static int frames_by_hop(const Grid *g, int t) {
    return (g->sr == 16000 && g->fft == 256) ? (t % 4 == 0 ? 0 : 1) : (t % 2 == 0 ? 1 : 2);
}

static int test_contract_grid(const Grid *g) {
    AinrBridge *b = make(g->sr, g->fft, 1);
    Analyzer ae, ap;
    Model m;
    static Complex se[MAX_BINS], sa[MAX_BINS];
    static float est[40 * (MAX_FFT / 2)], app[40 * (MAX_FFT / 2)], out[MAX_FFT / 2], first[MAX_FFT / 2];
    const int hop = g->fft / 2;
    int t, k, r;

    REQUIRE(b != NULL && analyzer_init(&ae, g->fft) == 0 && analyzer_init(&ap, g->fft) == 0, "%d/%d contract row %d", g->sr, g->fft, 1);
    model_reset(&m, LANE_APPLY, 1);
    for (k = 0; k < 40 * hop; ++k) {
        float ts = (float)k / (float)g->sr;
        app[k] = 0.3f * sinf(2.0f * (float)PI_D * 440.0f * ts);
        est[k] = 0.2f * sinf(2.0f * (float)PI_D * 900.0f * ts);
    }
    for (t = 0; t < 40; ++t) {
        AinrBridgeFrame f, f2;
        int n = frames_by_hop(g, t), done = 0;
        analyzer_push(&ae, est + t * hop, se);
        analyzer_push(&ap, app + t * hop, sa);
        REQUIRE(ainr_bridge_begin(b, se, sa) == 0, "%d/%d contract row %d", g->sr, g->fft, 2);
        REQUIRE(ainr_bridge_begin(b, se, sa) == -1, "%d/%d contract row %d", g->sr, g->fft, 3);                       /* a second begin */
        REQUIRE(ainr_bridge_model_end(b) == -1, "%d/%d contract row %d", g->sr, g->fft, 4);                           /* no frame open */
        REQUIRE(ainr_bridge_finish(b, NULL) == -1, "%d/%d contract row %d", g->sr, g->fft, 5);
        REQUIRE(ainr_bridge_reset_synthesis(b) == -1, "%d/%d contract row %d", g->sr, g->fft, 6);                     /* a hop in progress */
        REQUIRE(ainr_bridge_model_begin(b, NULL) == -1, "%d/%d contract row %d", g->sr, g->fft, 7);
        while (1) {
            int more = done < n;
            if (more) REQUIRE(ainr_bridge_finish(b, first) == -1, "%d/%d contract row %d", g->sr, g->fft, 17);        /* a due frame not yet fetched */
            r = ainr_bridge_model_begin(b, &f);
            REQUIRE(r == (more ? 1 : 0), "%d/%d contract row %d", g->sr, g->fft, 8);
            if (!more) break;
            REQUIRE(f.estimate_spec && f.apply_spec && f.out_spec, "%d/%d contract row %d", g->sr, g->fft, 9);
            REQUIRE(ainr_bridge_model_begin(b, &f2) == -1, "%d/%d contract row %d", g->sr, g->fft, 10);               /* a frame is open */
            REQUIRE(ainr_bridge_finish(b, first) == -1, "%d/%d contract row %d", g->sr, g->fft, 11);                  /* an open frame */
            REQUIRE(ainr_bridge_reset_synthesis(b) == -1, "%d/%d contract row %d", g->sr, g->fft, 12);
            for (k = 0; k < AINR_BRIDGE_MODEL_BINS; ++k)
                REQUIRE(f.out_spec[k].r == 0.0f && f.out_spec[k].i == 0.0f, "%d/%d contract row %d", g->sr, g->fft, 13);   /* out_spec opens zero */
            model_run(&m, &f);
            REQUIRE(ainr_bridge_model_end(b) == 0 && ainr_bridge_model_end(b) == -1, "%d/%d contract row %d", g->sr, g->fft, 14);
            ++done;
        }
        REQUIRE(ainr_bridge_finish(b, out) == 0 && ainr_bridge_finish(b, out) == -1, "%d/%d contract row %d", g->sr, g->fft, 15);
        REQUIRE(ainr_bridge_reset_synthesis(b) == 0, "%d/%d contract row %d", g->sr, g->fft, 16);                     /* between hops */
    }
    fft_destroy(ae.fft);
    fft_destroy(ap.fft);
    release(b);
    return 0;
}

static int test_contract(void) {
    AinrBridge *b = make(16000, 256, 1);
    Analyzer ae, ap;
    Model m;
    static Complex se[MAX_BINS], sa[MAX_BINS];
    static float hopbuf[128], out[128];
    AinrBridgeFrame f;
    int g, k, r;
    const float *e0, *a0, *e1, *a1;

    /* nothing begun */
    REQUIRE(b != NULL && analyzer_init(&ae, 256) == 0 && analyzer_init(&ap, 256) == 0, "contract row %d", 1);
    memset(hopbuf, 0, sizeof(hopbuf));
    analyzer_push(&ae, hopbuf, se);
    analyzer_push(&ap, hopbuf, sa);
    REQUIRE(ainr_bridge_model_begin(b, &f) == -1 && ainr_bridge_model_end(b) == -1 &&
          ainr_bridge_finish(b, out) == -1, "contract row %d", 2);
    REQUIRE(ainr_bridge_begin(NULL, se, sa) == -1 && ainr_bridge_begin(b, NULL, sa) == -1 &&
          ainr_bridge_begin(b, se, NULL) == -1, "contract row %d", 3);
    REQUIRE(ainr_bridge_model_begin(NULL, &f) == -1, "contract row %d", 4);
    for (g = 0; g < N_GRIDS; ++g) {
        if (test_contract_grid(&GRIDS[g])) return 1;
    }

    /* the next frame opens with a zero out_spec again, though the last one was written */
    REQUIRE(ainr_bridge_begin(b, se, sa) == 0, "contract row %d", 24);
    r = ainr_bridge_model_begin(b, &f);
    REQUIRE(r >= 0, "contract row %d", 25);
    if (r == 1) {
        for (k = 0; k < AINR_BRIDGE_MODEL_BINS; ++k) { f.out_spec[k].r = 3.0f; f.out_spec[k].i = -2.0f; }
        REQUIRE(ainr_bridge_model_end(b) == 0, "contract row %d", 26);
    }
    REQUIRE(ainr_bridge_finish(b, out) == 0, "contract row %d", 27);
    REQUIRE(ainr_bridge_begin(b, se, sa) == 0, "contract row %d", 28);
    r = ainr_bridge_model_begin(b, &f);
    REQUIRE(r >= 0, "contract row %d", 29);
    if (r == 1) {
        for (k = 0; k < AINR_BRIDGE_MODEL_BINS; ++k)
            REQUIRE(f.out_spec[k].r == 0.0f && f.out_spec[k].i == 0.0f, "contract row %d", 30);
        REQUIRE(ainr_bridge_model_end(b) == 0, "contract row %d", 31);
    }
    REQUIRE(ainr_bridge_finish(b, out) == 0, "contract row %d", 32);

    /* the diagnostics tap: stable pointers, holding the hops of the last begin() (zero for silence,
     * the synthesised hop for a nonzero spectrum) */
    ainr_bridge_reset(b);
    model_reset(&m, LANE_APPLY, 1);
    REQUIRE(run_hop(b, &m, se, sa, out) == 0, "contract row %d", 33);
    REQUIRE(ainr_bridge_get_host_hops(b, &e0, &a0) == 0 && e0 && a0, "contract row %d", 34);
    REQUIRE(ainr_bridge_get_host_hops(b, NULL, NULL) == 0, "contract row %d", 35);
    for (k = 0; k < 128; ++k) REQUIRE(e0[k] == 0.0f && a0[k] == 0.0f, "contract row %d", 36);
    hopbuf[3] = 1.0f;
    analyzer_push(&ae, hopbuf, se);
    analyzer_push(&ap, hopbuf, sa);
    REQUIRE(run_hop(b, &m, se, sa, out) == 0, "contract row %d", 37);
    REQUIRE(ainr_bridge_get_host_hops(b, &e1, &a1) == 0 && e1 == e0 && a1 == a0, "contract row %d", 38);
    r = 0;
    for (k = 0; k < 128; ++k) if (e1[k] != 0.0f && a1[k] != 0.0f) r = 1;
    REQUIRE(r == 1, "contract row %d", 39);

    fft_destroy(ae.fft);
    fft_destroy(ap.fft);
    release(b);
    return 0;
}

/* ---- bins beyond the limit ------------------------------------------------------------------ */
/* Every bin the model could be handed is finite and at most 2^68; a host block beyond that is refused with the
 * bridge idle; in-phase bins just under it, which the resamplers and windows push over the limit on the model
 * grid, cost the frames that carry them (zero out_spec) and nothing after. */
static int test_range_grid(const Grid *g) {
    AinrBridge *b = make(g->sr, g->fft, 1);
    Analyzer ae, ap;
    Model m;
    static Complex se[MAX_BINS], sa[MAX_BINS], big[MAX_BINS];
    static float sig[(MAX_FFT / 2) * 60], out[MAX_FFT / 2];
    const float limit = 2.9e20f;                 /* below 2^68 = 2.95e20 */
    const int hop = g->fft / 2, n_freqs = g->fft / 2 + 1;
    int t, k, r, handed_over_limit = 0, skipped_hop = 0, failed_after = 0, nonfinite_after = 0;

    REQUIRE(b != NULL && analyzer_init(&ae, g->fft) == 0 && analyzer_init(&ap, g->fft) == 0, "%d/%d range row %d", g->sr, g->fft, 1);
    model_reset(&m, LANE_APPLY, 1);
    for (k = 0; k < 60 * hop; ++k) sig[k] = 0.3f * sinf(2.0f * (float)PI_D * 440.0f * (float)k / (float)g->sr);
    analyzer_push(&ae, sig, se);
    analyzer_push(&ap, sig, sa);
    /* refused blocks leave the bridge idle: the good block is taken at once */
    for (r = 0; r < 4; ++r) {
        memcpy(big, sa, sizeof(Complex) * (size_t)n_freqs);
        if (r == 0) big[3].r = (float)NAN;
        else if (r == 1) big[5].i = -(float)INFINITY;
        else if (r == 2) big[7].r = 1.0e21f;
        else big[n_freqs - 1].i = -3.0e20f;
        REQUIRE(ainr_bridge_begin(b, se, big) == -1 && ainr_bridge_begin(b, big, sa) == -1, "%d/%d range row %d", g->sr, g->fft, 2);
    }
    REQUIRE(run_hop(b, &m, se, sa, out) == 0, "%d/%d range row %d", g->sr, g->fft, 3);
    ainr_bridge_reset(b);
    model_reset(&m, LANE_APPLY, 1);
    for (t = 0; t < 60; ++t) {
        AinrBridgeFrame f;
        analyzer_push(&ae, sig + t * hop, big);
        if (t == 20)
            for (k = 0; k < n_freqs; ++k) { big[k].r = (k & 1) ? -limit : limit; big[k].i = (k & 1) ? limit : -limit; }
        analyzer_push(&ap, sig + t * hop, sa);
        if (ainr_bridge_begin(b, big, sa) != 0) { failed_after += t >= 20; continue; }
        while ((r = ainr_bridge_model_begin(b, &f)) == 1) {
            for (k = 0; k < AINR_BRIDGE_MODEL_BINS; ++k) {
                float v[4] = { f.estimate_spec[k].r, f.estimate_spec[k].i, f.apply_spec[k].r, f.apply_spec[k].i };
                int j;
                for (j = 0; j < 4; ++j)
                    if (!(fabsf(v[j]) <= 2.95147905e20f)) handed_over_limit = 1;
            }
            model_run(&m, &f);
            REQUIRE(ainr_bridge_model_end(b) == 0, "%d/%d range row %d", g->sr, g->fft, 4);
        }
        if (r < 0 || ainr_bridge_finish(b, out) != 0) { failed_after += t >= 20; continue; }
        if (t == 20) skipped_hop = 1;
        for (k = 0; k < hop; ++k) if (t > 26 && !isfinite(out[k])) nonfinite_after = 1;
    }
    REQUIRE(handed_over_limit == 0, "%d/%d range row %d", g->sr, g->fft, 5);               /* the model is never handed a frame beyond the limit */
    REQUIRE(skipped_hop == 1 && failed_after == 0, "%d/%d range row %d", g->sr, g->fft, 6);   /* the hop completes and so does every hop after it */
    REQUIRE(nonfinite_after == 0, "%d/%d range row %d", g->sr, g->fft, 7);
    fft_destroy(ae.fft);
    fft_destroy(ap.fft);
    release(b);
    return 0;
}

/* ---- reset_synthesis ------------------------------------------------------------------------ */
#define RS_HOPS 100
#define RS_AT 41   /* odd: the 48 kHz FIFO holds leftover samples at the start of this hop on every grid that has them */
enum { RS_CLEARED, RS_NEVER, RS_LATE, RS_FULL_RESET };
typedef struct RsRun {
    float out[RS_HOPS * (MAX_FFT / 2)], tap_e[RS_HOPS * (MAX_FFT / 2)], tap_p[RS_HOPS * (MAX_FFT / 2)];
    long long frames;
} RsRun;
static Complex rs_spec_e[RS_HOPS][MAX_BINS], rs_spec_p[RS_HOPS][MAX_BINS];
static RsRun rs_run[4];
static float rs_orc_cleared_e[RS_HOPS * (MAX_FFT / 2)], rs_orc_cleared_p[RS_HOPS * (MAX_FFT / 2)];
static float rs_orc_never_e[RS_HOPS * (MAX_FFT / 2)], rs_orc_never_p[RS_HOPS * (MAX_FFT / 2)];

static int rs_drive(const Grid *g, int mode, RsRun *run) {
    AinrBridge *b = make(g->sr, g->fft, 1);
    Model m;
    int hop = g->fft / 2, t, last;
    REQUIRE(b != NULL, "%d/%d reset_synthesis drive row %d", g->sr, g->fft, 1);
    model_reset(&m, LANE_APPLY, 1);
    for (t = 0; t < RS_HOPS; ++t) {
        const float *te, *tp;
        AinrBridgeFrame f;
        int r;
        if (t == RS_AT && mode == RS_CLEARED) REQUIRE(ainr_bridge_reset_synthesis(b) == 0, "%d/%d reset_synthesis drive row %d", g->sr, g->fft, 2);
        if (t == RS_AT && mode == RS_FULL_RESET) { ainr_bridge_reset(b); model_reset(&m, LANE_APPLY, 1); }
        REQUIRE(ainr_bridge_begin(b, rs_spec_e[t], rs_spec_p[t]) == 0, "%d/%d reset_synthesis drive row %d", g->sr, g->fft, 3);
        REQUIRE(ainr_bridge_get_host_hops(b, &te, &tp) == 0 && te && tp, "%d/%d reset_synthesis drive row %d", g->sr, g->fft, 4);
        memcpy(run->tap_e + t * hop, te, (size_t)hop * sizeof(float));
        memcpy(run->tap_p + t * hop, tp, (size_t)hop * sizeof(float));
        if (t == RS_AT && mode == RS_CLEARED) {
            REQUIRE(ainr_bridge_reset_synthesis(b) == -1, "%d/%d reset_synthesis drive row %d", g->sr, g->fft, 5);   /* a hop in progress: nothing cleared */
            REQUIRE(memcmp(te, run->tap_e + t * hop, (size_t)hop * sizeof(float)) == 0, "%d/%d reset_synthesis drive row %d", g->sr, g->fft, 6);
        }
        while ((r = ainr_bridge_model_begin(b, &f)) == 1) {
            model_run(&m, &f);
            REQUIRE(ainr_bridge_model_end(b) == 0, "%d/%d reset_synthesis drive row %d", g->sr, g->fft, 7);
        }
        REQUIRE(r == 0, "%d/%d reset_synthesis drive row %d", g->sr, g->fft, 8);
        REQUIRE(ainr_bridge_finish(b, run->out + t * hop) == 0, "%d/%d reset_synthesis drive row %d", g->sr, g->fft, 9);
        if (t == RS_AT && mode == RS_LATE) REQUIRE(ainr_bridge_reset_synthesis(b) == 0, "%d/%d reset_synthesis drive row %d", g->sr, g->fft, 10);
    }
    ainr_bridge_get_counters(b, &run->frames, &last);
    release(b);
    return 0;
}

/* The oracle: audiolib's default-window synthesis of the same spectra, cleared before `clear_at`. */
static int rs_oracle(int fft, const Complex (*spec)[MAX_BINS], int clear_at, float *out) {
    AcStftConfig sc;
    AcIstft *s;
    void *mem = NULL;
    int t, hop = fft / 2;
    size_t bytes;
    ac_stft_config_default(&sc, fft);
    bytes = ac_istft_get_mem_size(&sc);
    if (!bytes || posix_memalign(&mem, 16, bytes) != 0) return 1;
    s = ac_istft_init(mem, bytes, &sc);
    if (!s) { free(mem); return 2; }
    for (t = 0; t < RS_HOPS; ++t) {
        if (t == clear_at) ac_istft_reset(s);
        (void)ac_istft_push(s, spec[t], out + t * hop);
    }
    free(mem);
    return 0;
}

static int test_reset_synthesis(const Grid *g, int verbose) {
    const int hop = g->fft / 2;
    int t, k, added, horizon, first_diff = -1, last_diff = -1, tap_diff_hops = 0;
    Analyzer ae, ap;
    static float est[RS_HOPS * (MAX_FFT / 2)], app[RS_HOPS * (MAX_FFT / 2)];
    float tap_delta = 0.0f;
    double out_energy = 0.0, tap_energy = 0.0, ratio;
    AinrBridge *probe = make(g->sr, g->fft, 1);

    REQUIRE(probe && analyzer_init(&ae, g->fft) == 0 && analyzer_init(&ap, g->fft) == 0, "%d/%d reset_synthesis row %d", g->sr, g->fft, 1);
    added = ainr_bridge_added_delay_samples(probe);
    release(probe);
    for (k = 0; k < RS_HOPS * hop; ++k) {
        float ts = (float)k / (float)g->sr;
        app[k] = 0.3f * sinf(2.0f * (float)PI_D * 300.0f * ts) + 0.2f * sinf(2.0f * (float)PI_D * 1000.0f * ts) +
                 0.1f * sinf(2.0f * (float)PI_D * 2500.0f * ts);
        est[k] = 0.5f * sinf(2.0f * (float)PI_D * 700.0f * ts);
    }
    for (t = 0; t < RS_HOPS; ++t) {
        analyzer_push(&ae, est + t * hop, rs_spec_e[t]);
        analyzer_push(&ap, app + t * hop, rs_spec_p[t]);
    }
    fft_destroy(ae.fft);
    fft_destroy(ap.fft);
    REQUIRE(rs_oracle(g->fft, rs_spec_e, RS_AT, rs_orc_cleared_e) == 0 &&
          rs_oracle(g->fft, rs_spec_p, RS_AT, rs_orc_cleared_p) == 0 &&
          rs_oracle(g->fft, rs_spec_e, -1, rs_orc_never_e) == 0 &&
          rs_oracle(g->fft, rs_spec_p, -1, rs_orc_never_p) == 0, "%d/%d reset_synthesis row %d", g->sr, g->fft, 2);
    for (k = 0; k < 4; ++k) {
        int rc = rs_drive(g, k, &rs_run[k]);
        REQUIRE(rc == 0, "%d/%d: drive %d failed: %d", g->sr, g->fft, k, rc);
    }
    /* tap: cleared == oracle that clears on the hop; never == oracle that never clears */
    REQUIRE(memcmp(rs_run[RS_CLEARED].tap_p, rs_orc_cleared_p, (size_t)RS_HOPS * hop * sizeof(float)) == 0 &&
          memcmp(rs_run[RS_CLEARED].tap_e, rs_orc_cleared_e, (size_t)RS_HOPS * hop * sizeof(float)) == 0, "%d/%d reset_synthesis row %d", g->sr, g->fft, 4);
    REQUIRE(memcmp(rs_run[RS_NEVER].tap_p, rs_orc_never_p, (size_t)RS_HOPS * hop * sizeof(float)) == 0 &&
          memcmp(rs_run[RS_NEVER].tap_e, rs_orc_never_e, (size_t)RS_HOPS * hop * sizeof(float)) == 0, "%d/%d reset_synthesis row %d", g->sr, g->fft, 5);
    /* the two runs differ on the reset hop and on no other hop */
    for (t = 0; t < RS_HOPS; ++t) {
        int same = memcmp(rs_run[RS_CLEARED].tap_p + t * hop, rs_run[RS_NEVER].tap_p + t * hop,
                          (size_t)hop * sizeof(float)) == 0 &&
                   memcmp(rs_run[RS_CLEARED].tap_e + t * hop, rs_run[RS_NEVER].tap_e + t * hop,
                          (size_t)hop * sizeof(float)) == 0;
        if (!same) {
            ++tap_diff_hops;
            REQUIRE(t == RS_AT, "%d/%d reset_synthesis row %d", g->sr, g->fft, 6);
            for (k = 0; k < hop; ++k) {
                float d = fabsf(rs_run[RS_CLEARED].tap_p[t * hop + k] - rs_run[RS_NEVER].tap_p[t * hop + k]);
                if (d > tap_delta) tap_delta = d;
            }
        }
    }
    REQUIRE(tap_diff_hops == 1 && tap_delta > 0.01f, "%d/%d reset_synthesis row %d", g->sr, g->fft, 7);   /* the stimulus must carry a real tail */
    /* timing: one hop late the reset hop is not cleared, and the following hop is wrong too */
    REQUIRE(memcmp(rs_run[RS_LATE].tap_p + RS_AT * hop, rs_orc_cleared_p + RS_AT * hop, (size_t)hop * sizeof(float)) != 0, "%d/%d reset_synthesis row %d", g->sr, g->fft, 8);
    REQUIRE(memcmp(rs_run[RS_LATE].tap_p + (RS_AT + 1) * hop, rs_orc_cleared_p + (RS_AT + 1) * hop,
                 (size_t)hop * sizeof(float)) != 0, "%d/%d reset_synthesis row %d", g->sr, g->fft, 9);
    /* kept: the counters, and the output of the cleared run against the uncleared one */
    REQUIRE(rs_run[RS_CLEARED].frames == rs_run[RS_NEVER].frames, "%d/%d reset_synthesis row %d", g->sr, g->fft, 10);
    REQUIRE(rs_run[RS_FULL_RESET].frames != rs_run[RS_NEVER].frames, "%d/%d reset_synthesis row %d", g->sr, g->fft, 11);   /* the counter would see a full reset */
    for (k = 0; k < RS_HOPS * hop; ++k)
        if (rs_run[RS_CLEARED].out[k] != rs_run[RS_NEVER].out[k]) {
            if (first_diff < 0) first_diff = k;
            last_diff = k;
        }
    /* The bridge is a unit-gain linear path for this band-limited stimulus, so the output difference
     * carries the energy of the cleared tail and no more: a clear that also drops the 48 kHz synthesis
     * tail or the resamplers' history adds a second perturbation. */
    for (k = 0; k < RS_HOPS * hop; ++k) {
        double d = (double)rs_run[RS_CLEARED].out[k] - (double)rs_run[RS_NEVER].out[k];
        double dt = (double)rs_run[RS_CLEARED].tap_p[k] - (double)rs_run[RS_NEVER].tap_p[k];
        out_energy += d * d;
        tap_energy += dt * dt;
    }
    ratio = out_energy / tap_energy;
    REQUIRE(ratio > 0.99 && ratio < 1.01, "%d/%d: output difference carries %.4f of the cleared tail's energy", g->sr, g->fft,
            ratio);
    horizon = RS_AT * hop + added + 4 * g->fft;
    REQUIRE(first_diff >= RS_AT * hop && last_diff >= 0 && last_diff < horizon,
            "%d/%d: output differs over [%d, %d], expected inside [%d, %d)", g->sr, g->fft, first_diff, last_diff,
            RS_AT * hop, horizon);
    REQUIRE(horizon + 4 * hop < RS_HOPS * hop, "%d/%d reset_synthesis row %d", g->sr, g->fft, 14);   /* a drained tail must be observed */
    if (verbose)
        printf("ainr_bridge: %d Hz / fft %d: reset_synthesis on hop %d: host hops bit-exact to the audiolib oracle, "
               "output differs over samples [%d, %d] (delay %d) with %.4f of the cleared tail's energy, counters unchanged\n",
               g->sr, g->fft, RS_AT, first_diff, last_diff, added, ratio);
    return 0;
}

int main(void) {
    int g, l;
    g_fail += test_config();
    for (g = 0; g < N_GRIDS; ++g)
        for (l = 0; l <= MAX_L; ++l) g_fail += test_grid(&GRIDS[g], l, 1);
    g_fail += test_contract();
    for (g = 0; g < N_GRIDS; ++g) g_fail += test_range_grid(&GRIDS[g]);
    for (g = 0; g < N_GRIDS; ++g) g_fail += test_reset_synthesis(&GRIDS[g], 1);
    return stream_test_summary("test_ainr_bridge", NULL, NULL);
}
