/* N > 1 against N == 1 for DeepVQE-S (-DAIAEC_TEST_MODEL_ID, the id its configs carry): a batched block carries the same
 * delay (one hop of STFT / ISTFT framing) as an independent N == 1 stream fed the same per-hop PCM, so the two PCM streams are equal sample
 * for sample. Align-ULCNet's batching is test_aiaec_packet.c's. */

#include "aiaec_test_fixture.h"

/* N > 1 batching against an independent N=1 stream fed the same per-hop PCM: the batched side carries
 * the same delay (one hop of STFT/ISTFT framing), so the two PCM streams are equal sample for
 * sample. Block boundaries of the two do not line up, so one global concatenated buffer per side
 * is compared. */
static int test_batching_vs_n1(int sr, int fft, int n) {
    AiaecConfig cfg = make_cfg_sr(sr, fft, n);
    void *pool = NULL;
    AiaecCtx *ctx = make_ctx(&cfg, &pool, "batching");
    DeepVqeGrid rgrid;
    DeepVqeStream *ref;
    const int hop = fft / 2, blocks = 6;
    const size_t total = (size_t)blocks * (size_t)n * (size_t)hop;
    int16_t *mic_in, *far_in, *full_blk, *full_ref;
    float *taps_ref;
    long long ghop = 0;
    int b, k, bad = 0;

    if (!ctx) return 1;
    if (dv_grid(sr, fft, 1, &rgrid) != 0 || !(ref = dv_stream(&rgrid))) { CHECK(0, "batching: reference stream"); return 1; }
    mic_in = calloc((size_t)hop * (size_t)n, sizeof(int16_t));
    far_in = calloc((size_t)hop * (size_t)n, sizeof(int16_t));
    full_blk = calloc(total, sizeof(int16_t));
    full_ref = calloc(total, sizeof(int16_t));
    taps_ref = malloc(deepvqe_prepost_taps_elements(&rgrid) * sizeof(float));

    for (b = 0; b < blocks; ++b) {
        AiaecInput input;
        StreamWork work;
        for (k = 0; k < hop * n; ++k) {
            mic_in[k] = (int16_t)((((long long)k * 5 + ghop * 3) % 97 - 48) * 8);
            far_in[k] = (int16_t)((((long long)k * 11 + ghop * 7) % 89 - 44) * 8);
        }
        dv_input(&input, mic_in, far_in, hop * n);
        CHECK(aiaec_preprocess(ctx, &input, &work) == AIAEC_OK, "batching block %d: preprocess", b);
        content_taps(&work, n, work.outputs[0].data);
        CHECK(aiaec_postprocess(ctx, 0, full_blk + (size_t)b * n * hop) == AIAEC_OK, "batching block %d: postprocess", b);

        for (k = 0; k < n; ++k) {
            DeepVqeHopIO io;
            StreamWork one;
            CHECK(deepvqe_stream_pre_process(ref, mic_in + (size_t)k * hop, far_in + (size_t)k * hop, &io) == 1, "ref pre");
            memset(&one, 0, sizeof(one));
            one.inputs[0].data = io.inputs.mic; one.inputs[0].w = (unsigned)rgrid.n_bins;
            one.inputs[1].data = io.inputs.far; one.inputs[1].w = (unsigned)rgrid.n_bins;
            content_taps(&one, 1, taps_ref);
            memcpy(io.outputs.taps, taps_ref, io.outputs.taps_elements * sizeof(float));
            deepvqe_stream_post_process(ref, 0, full_ref + ((size_t)b * n + (size_t)k) * hop);
        }
        ghop += n;
    }
    if (memcmp(full_blk, full_ref, total * sizeof(int16_t)) != 0) {
        size_t s;
        for (s = 0; s < total; ++s)
            if (full_blk[s] != full_ref[s]) { CHECK(0, "%d Hz N=%d: batched PCM diverges from the N=1 stream at sample %zu", sr, n, s); break; }
        bad = 1;
    }
    printf("test_batching_vs_n1(%d Hz fft=%d N=%d): %zu samples compared, %s\n", sr, fft, n, total, bad ? "DIVERGED" : "bit-exact");
    free(mic_in); free(far_in); free(full_blk); free(full_ref); free(taps_ref); free(pool);
    return bad;
}

int main(void) {
    g_fail += test_batching_vs_n1(16000, 512, 4);
    g_fail += test_batching_vs_n1(48000, 1024, 2);
    return stream_test_summary("test_aiaec_batching", "deepvqe_s", NULL);
}
