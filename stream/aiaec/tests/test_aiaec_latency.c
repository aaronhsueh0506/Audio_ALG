/* The latency of the PCM family, for one model (-DAIAEC_TEST_MODEL_ID): the output trails the input by one model hop,
 * whatever N and the model. DeepVQE-S against an identity accelerator (every block's output is the input delayed by one hop);
 * Align-ULCNet fail-open (the previous block's residual); and a 16000-count pulse at the last real input sample, which
 * comes back one model hop later through the test's own all-zero drain block, in the PCM family and in _freq around an
 * external analyser and ISTFT. */

#include "aiaec_test_fixture.h"

/* ---------------------------------------------------------------------------------------------
 * tail
 * ------------------------------------------------------------------------------------------- */
#define PULSE 16000

#define BLOCKS_REAL 4

static int check_pulse(const float *out, size_t n, size_t idx, const char *label, double *value_out) {
    size_t i, peak = 0;
    double v;
    if (idx >= n) { fprintf(stderr, "%s: pulse index %zu beyond the %zu produced samples\n", label, idx, n); return 1; }
    for (i = 0; i < n; ++i) if (fabsf(out[i]) > fabsf(out[peak])) peak = i;
    v = (double)out[idx] * 32768.0;
    if (value_out) *value_out = v;
    if (fabs(v - (double)PULSE) > 3.0 || peak != idx) {
        fprintf(stderr, "%s: tail lost -- out[%zu] = %.1f (want %d +-3), loudest sample at %zu\n", label, idx, v, PULSE, peak);
        return 1;
    }
    return 0;
}

/* The accelerator stand-in of the tail test: identity head for DeepVQE-S, a bypass for Align-ULCNet
 * (fail open: the error spectrum passes through). Returns the run status to close the block with. */
static int tail_accel(StreamWork *w, int n) {
    if (MODEL_E2E) { identity_head(w, n); return 0; }
    return 1;
}

static void tail_input(AiaecInput *in, AiaecFreqInput *fin, const int16_t *pcm, float *resid, int hop_in,
                       AiaecAlignEvent *ev, const float *a_re, const float *a_im, const float *b_re, const float *b_im, int n) {
    int k;
    memset(in, 0, sizeof(*in)); memset(fin, 0, sizeof(*fin));
    in->samples = hop_in; fin->frames = n;
    ev->changed = 0; ev->solid = 0;
#if MODEL_E2E
    (void)resid; (void)ev; (void)k;
    in->kind = AIAEC_INPUT_MIC_FAR;
    in->u.mic_far.mic_in = pcm; in->u.mic_far.far_in = pcm;   /* far == mic is fine: the identity head ignores it */
    fin->kind = AIAEC_INPUT_MIC_FAR;
    fin->u.mic_far.mic_re = a_re; fin->u.mic_far.mic_im = a_im;
    fin->u.mic_far.far_re = b_re; fin->u.mic_far.far_im = b_im;
#else
    for (k = 0; k < hop_in; ++k) resid[k] = (float)pcm[k] / 32768.0f;
    in->kind = AIAEC_INPUT_RESIDUAL_FAR;
    in->u.residual_far.residual_in = resid; in->u.residual_far.far_in = resid;
    for (k = 0; k < n && k < 8; ++k) ev[k] = ev[0];
    in->u.residual_far.events = ev; in->u.residual_far.event_count = n;
    fin->kind = AIAEC_INPUT_RESIDUAL_FAR;
    fin->u.residual_far.err_re = a_re; fin->u.residual_far.err_im = a_im;
    fin->u.residual_far.far_re = b_re; fin->u.residual_far.far_im = b_im;
    fin->u.residual_far.events = ev; fin->u.residual_far.event_count = n;
#endif
}

/* The round trip on the final PCM, from the grid alone: one hop, both models. */
static int expected_delay(int hop) { return hop; }

static int test_tail(int fft, int n) {
    const int hop = fft / 2, nb = fft / 2 + 1, hop_in = hop * n;
    const int want_delay = expected_delay(hop), tail = (want_delay + hop_in - 1) / hop_in;
    AiaecConfig cfg = make_cfg(fft, n);
    Pair t;
    Frame ist_f, an_a, an_b;
    int total_blocks, b, f, k, bad = 0;
    size_t s_real = (size_t)BLOCKS_REAL * (size_t)hop_in, total, idx;
    int16_t *pcm, *out16;
    float *outq, *pf, *resid, *fre, *fim, *a_re, *a_im, *b_re, *b_im, *hopf;
    AiaecAlignEvent ev[8];
    double v;
    char label[64];

    snprintf(label, sizeof(label), "tail(fft=%d N=%d)", fft, n);
    total_blocks = BLOCKS_REAL + tail;
    total = (size_t)total_blocks * (size_t)hop_in;
    idx = s_real - 1 + (size_t)want_delay;

    pcm = calloc(total, sizeof(int16_t)); out16 = calloc(total, sizeof(int16_t));
    outq = calloc(total, sizeof(float)); pf = calloc(total, sizeof(float));
    resid = calloc((size_t)hop_in, sizeof(float));
    fre = calloc((size_t)n * nb, sizeof(float)); fim = calloc((size_t)n * nb, sizeof(float));
    a_re = calloc((size_t)n * nb, sizeof(float)); a_im = calloc((size_t)n * nb, sizeof(float));
    b_re = calloc((size_t)n * nb, sizeof(float)); b_im = calloc((size_t)n * nb, sizeof(float));
    hopf = calloc((size_t)hop, sizeof(float));
    pcm[s_real - 1] = PULSE;

    if (pair_make(&t, &cfg) != 0) return 1;
    frame_make(&ist_f, fft, 0, 1); frame_make(&an_a, fft, 1, 0); frame_make(&an_b, fft, 1, 0);

    for (b = 0; b < total_blocks; ++b) {
        AiaecInput in;
        AiaecFreqInput fin;
        StreamWork w;
        int st;
        const int16_t *blk = pcm + (size_t)b * (size_t)hop_in;

        for (f = 0; f < n; ++f) {   /* the upstream analyser sees the same blocks, zero blocks included */
            for (k = 0; k < hop; ++k) hopf[k] = (float)blk[(size_t)f * hop + (size_t)k] / 32768.0f;
            ac_stft_push_planar(an_a.stft, hopf, a_re + (size_t)f * nb, a_im + (size_t)f * nb);
            ac_stft_push_planar(an_b.stft, hopf, b_re + (size_t)f * nb, b_im + (size_t)f * nb);
        }
        tail_input(&in, &fin, blk, resid, hop_in, ev, a_re, a_im, b_re, b_im, n);

        if (aiaec_preprocess(t.blk, &in, &w) != AIAEC_OK) { CHECK(0, "%s: block pre %d", label, b); return 1; }
        st = w.action == STREAM_WORK_SUBMIT ? tail_accel(&w, n) : 0;
        if (aiaec_postprocess(t.blk, st, out16 + (size_t)b * hop_in) != AIAEC_OK) { CHECK(0, "%s: block post %d", label, b); return 1; }

        if (aiaec_preprocess_freq(t.freq, &fin, &w) != AIAEC_OK) { CHECK(0, "%s: freq pre %d", label, b); return 1; }
        st = w.action == STREAM_WORK_SUBMIT ? tail_accel(&w, n) : 0;
        if (aiaec_postprocess_freq(t.freq, st, fre, fim) != AIAEC_OK) { CHECK(0, "%s: freq post %d", label, b); return 1; }
        for (f = 0; f < n; ++f)
            ac_istft_push_planar(ist_f.istft, fre + (size_t)f * nb, fim + (size_t)f * nb, outq + (size_t)b * hop_in + (size_t)f * hop);
    }

    for (k = 0; (size_t)k < total; ++k) pf[k] = (float)out16[k] / 32768.0f;
    bad |= check_pulse(pf, total, idx, label, &v);
    if (!bad) printf("%s: PCM family OK, out[%zu] = %.1f (drain blocks %d)\n", label, idx, v, tail);
    bad |= check_pulse(outq, total, idx, label, &v);
    if (!bad) printf("%s: _freq (upstream analyser + external ISTFT) OK, out[%zu] = %.1f\n", label, idx, v);
    frame_free(&ist_f); frame_free(&an_a); frame_free(&an_b); pair_free(&t);

    free(pcm); free(out16); free(outq); free(pf); free(resid); free(fre); free(fim); free(a_re); free(a_im);
    free(b_re); free(b_im); free(hopf);
    return bad;
}

#if MODEL_E2E
/* The latency (one model hop, whatever N) against an IDENTITY accelerator: CCM taps
 * forced to the (delay 0, centre frequency tap) coefficient 1+0j, so the only reason input and
 * output can differ is the pure sample shift being measured. Every block's output must equal the
 * input delayed by one model hop. */
static int test_trim(int sr, int n, int fft) {
    AiaecConfig cfg = make_cfg_sr(sr, fft, n);
    void *pool = NULL;
    AiaecCtx *ctx = make_ctx(&cfg, &pool, "delay");
    const int hop = fft / 2, blocks = 5, bs = hop * n;
    int16_t *mic_in, *far_zero, *pcm_out;
    int k, bidx;

    if (!ctx) return 1;
    mic_in = calloc((size_t)bs * blocks, sizeof(int16_t));
    far_zero = calloc((size_t)bs, sizeof(int16_t));
    pcm_out = calloc((size_t)bs, sizeof(int16_t));
    for (k = 0; k < bs * blocks; ++k) mic_in[k] = (int16_t)(((k * 977) % 20001) - 10000);
    for (bidx = 0; bidx < blocks; ++bidx) {
        AiaecInput input;
        StreamWork work;
        dv_input(&input, mic_in + (size_t)bidx * bs, far_zero, bs);
        CHECK(aiaec_preprocess(ctx, &input, &work) == AIAEC_OK, "delay N=%d block %d: preprocess", n, bidx);
        fill_identity_taps((float *)work.outputs[0].data, work.outputs[0].elements, n);
        CHECK(aiaec_postprocess(ctx, 0, pcm_out) == AIAEC_OK, "delay N=%d block %d: postprocess", n, bidx);
        if (bidx == 0) continue;
        CHECK(pcm16_close(pcm_out, mic_in + (size_t)bidx * bs - hop, (size_t)bs) &&
              !pcm16_close(pcm_out, mic_in + (size_t)bidx * bs, (size_t)bs),
              "delay N=%d fft=%d block %d: output is not exactly the input delayed by one hop", n, fft, bidx);
    }
    printf("test_trim(%d Hz N=%d fft=%d): identity accelerator confirms %d samples\n", sr, n, fft, hop);
    free(mic_in); free(far_zero); free(pcm_out); free(pool);
    return 0;
}

#endif

#if MODEL_HYBRID
/* Fail-OPEN identity: a non-OK status every hop, so pcm_out must equal the previous hop's
 * residual_in (int16, saturated). */
static int test_trim_align(void) {
    AiaecConfig cfg = make_cfg(256, 1);
    void *pool = NULL;
    AiaecCtx *ctx = make_ctx(&cfg, &pool, "delay_align");
    const int hop = 128, blocks = 5;
    float *residual, *far_zero;
    int16_t *pcm_out, *expect_pcm;
    int k, bidx;

    if (!ctx) return 1;
    residual = calloc((size_t)hop * blocks, sizeof(float));
    far_zero = calloc((size_t)hop, sizeof(float));
    pcm_out = calloc((size_t)hop, sizeof(int16_t));
    expect_pcm = calloc((size_t)hop * blocks, sizeof(int16_t));
    for (k = 0; k < hop * blocks; ++k) {
        residual[k] = 0.001f * (float)(((k * 977) % 20001) - 10000);
        expect_pcm[k] = s16_oracle(residual[k]);
    }
    for (bidx = 0; bidx < blocks; ++bidx) {
        AiaecInput input;
        StreamWork work;
        AiaecAlignEvent ev;
        ev.changed = 0; ev.solid = 0;
        al_input(&input, residual + (size_t)bidx * hop, far_zero, &ev, hop, 1);
        CHECK(aiaec_preprocess(ctx, &input, &work) == AIAEC_OK, "delay(align) block %d: preprocess", bidx);
        CHECK(aiaec_postprocess(ctx, -1, pcm_out) == AIAEC_OK, "delay(align) block %d: postprocess", bidx);
        if (bidx == 0) continue;
        CHECK(pcm16_close(pcm_out, expect_pcm + (size_t)(bidx - 1) * hop, (size_t)hop),
              "delay(align) block %d: pcm_out is not the previous block's residual_in", bidx);
    }
    printf("test_trim_align: fail-open identity confirms %d samples\n", hop);
    free(residual); free(far_zero); free(pcm_out); free(expect_pcm); free(pool);
    return 0;
}

#endif

int main(void) {
#if MODEL_E2E
    g_fail += test_trim(16000, 1, 256);
    g_fail += test_trim(16000, 1, 512);
    g_fail += test_trim(16000, 4, 512);
    g_fail += test_trim(48000, 1, 1024);
    g_fail += test_trim(48000, 2, 1024);
#else
    g_fail += test_trim_align();
#endif
    g_fail += test_tail(256, 1);
    g_fail += test_tail(512, 1);
#if MODEL_E2E
    g_fail += test_tail(512, 4);
#endif
    return stream_test_summary("test_aiaec_latency", MODEL_E2E ? "deepvqe_s" : "align_ulcnet", NULL);
}
