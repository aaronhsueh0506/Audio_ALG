/* The one archive serves every model, built with the two customer headers only. Each model id of both products runs
 * get_mem_size -> get_graph_info -> init -> blocks until the first job -> postprocess, in the PCM and the _freq family;
 * NONE and an unknown id are refused; the shared status codes have one value and one text. */

#define _POSIX_C_SOURCE 200112L   /* posix_memalign under -std=c99 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ainr.h"
#include "aiaec.h"

#ifdef STREAM_COMMON_CHECK_H
#error "the product headers must not include stream_check.h"
#endif

static int g_fail;
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL (line %d): ", __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); ++g_fail; } } while (0)

static void *alloc_aligned(size_t bytes, unsigned int alignment) {
    void *p = NULL;
    if (posix_memalign(&p, (size_t)alignment, bytes) != 0) { fprintf(stderr, "posix_memalign fail\n"); exit(2); }
    return p;
}

/* A partition of unity: bin i splits 0.75 / 0.25 over bands i % n_erb and (i + 1) % n_erb. fwd bin-major, inv band-major. */
static void make_tables(int n_bins, int n_erb, float **fwd, float **inv) {
    size_t elems = (size_t)n_bins * (size_t)n_erb, i;
    *fwd = (float *)malloc(elems * sizeof(float));
    *inv = (float *)calloc(elems, sizeof(float));
    if (!*fwd || !*inv) exit(2);
    for (i = 0; i < elems; ++i) (*fwd)[i] = (float)(i % 17) * 0.01f;
    for (i = 0; i < (size_t)n_bins; ++i) {
        (*inv)[(i % (size_t)n_erb) * (size_t)n_bins + i] = 0.75f;
        (*inv)[((i + 1) % (size_t)n_erb) * (size_t)n_bins + i] = 0.25f;
    }
}

static void fill_heads(StreamWork *w) {
    int i;
    size_t k;
    for (i = 0; i < w->output_count; ++i)
        for (k = 0; k < w->outputs[i].elements; ++k) w->outputs[i].data[k] = i == 0 ? 0.5f : 0.0f;
}

/* One AINR model at (sr, fft), N = 1, in one family: the graph's ERB tables, init, blocks until the first job, postprocess. */
static void ainr_model(int model_id, int sr, int fft, int freq, const char *name) {
    AinrConfig cfg = {0};
    StreamMemReq req;
    AinrGraphInfo gi;
    AinrCtx *ctx = NULL;
    AinrFreqCtx *fctx = NULL;
    StreamWork work;
    void *pool;
    float *fwd, *inv, *spec, *spec_out;
    int16_t *pcm;
    int rc, b, submitted = 0;

    cfg.sr = sr; cfg.fft = fft; cfg.hop_in = fft / 2; cfg.model_id = model_id;
    rc = freq ? ainr_get_mem_size_freq(&cfg, &req) : ainr_get_mem_size(&cfg, &req);
    CHECK(rc == AINR_OK, "%s %d/%d: get_mem_size rc %d (%s)", name, sr, fft, rc, ainr_status_text(rc));
    if (rc != AINR_OK) return;
    rc = ainr_get_graph_info(&cfg, &gi);
    CHECK(rc == AINR_OK && gi.model_id == model_id && gi.n_erb > 0 && gi.frames == 1, "%s: graph info rc %d", name, rc);
    if (rc != AINR_OK) return;
    make_tables(gi.n_bins, gi.n_erb, &fwd, &inv);
    cfg.erb_fwd = fwd; cfg.erb_inv = inv; cfg.n_erb = gi.n_erb;
    pool = alloc_aligned((size_t)req.bytes, req.alignment);
    pcm = (int16_t *)calloc((size_t)cfg.hop_in, sizeof(int16_t));
    spec = (float *)calloc((size_t)gi.n_bins, sizeof(float));
    spec_out = (float *)calloc(2u * (size_t)gi.n_bins, sizeof(float));
    rc = freq ? ainr_init_freq(&cfg, pool, (size_t)req.bytes, &fctx) : ainr_init(&cfg, pool, (size_t)req.bytes, &ctx);
    CHECK(rc == AINR_OK && (freq ? (void *)fctx : (void *)ctx), "%s: init rc %d (%s)", name, rc, ainr_status_text(rc));
    for (b = 0; rc == AINR_OK && b < 4 && !submitted; ++b) {
        rc = freq ? ainr_preprocess_freq(fctx, spec, spec, spec, spec, &work) : ainr_preprocess(ctx, pcm, &work);
        CHECK(rc == AINR_OK, "%s block %d: preprocess rc %d", name, b, rc);
        if (rc != AINR_OK) break;
        if (work.action == STREAM_WORK_SUBMIT) {
            CHECK(work.input_count == gi.ports.signal_in_count && work.output_count == gi.ports.head_out_count,
                  "%s: work %d/%d vs graph %d/%d", name, work.input_count, work.output_count, gi.ports.signal_in_count,
                  gi.ports.head_out_count);
            fill_heads(&work);
            submitted = 1;
        }
        rc = freq ? ainr_postprocess_freq(fctx, submitted ? 0 : STREAM_RUN_NOT_STARTED, spec_out, spec_out + gi.n_bins)
                  : ainr_postprocess(ctx, submitted ? 0 : STREAM_RUN_NOT_STARTED, pcm);
        CHECK(rc == AINR_OK, "%s block %d: postprocess rc %d", name, b, rc);
    }
    CHECK(submitted, "%s: no block with a job within 4 blocks", name);
    printf("ainr %-8s model %d %5d Hz / %4d %s: pool %llu, %d in / %d out\n", name, model_id, sr, fft, freq ? "freq" : "pcm ",
           (unsigned long long)req.bytes, gi.ports.signal_in_count, gi.ports.head_out_count);
    free(pool); free(pcm); free(spec); free(spec_out); free(fwd); free(inv);
}

/* One AIAEC model at (sr, fft), N = 1, in one family: init, one zero block of its kind, postprocess. */
static void aiaec_model(int model_id, int sr, int fft, int freq, const char *name) {
    AiaecConfig cfg;
    StreamMemReq req;
    AiaecGraphInfo gi;
    AiaecCtx *ctx = NULL;
    AiaecFreqCtx *fctx = NULL;
    StreamWork work;
    AiaecInput in;
    AiaecFreqInput fin;
    void *pool;
    int16_t *s16, *out;
    float *f32, *f_out;
    AiaecAlignEvent ev[1];
    int rc, hop = fft / 2;

    cfg.sr = sr; cfg.fft = fft; cfg.hop_in = hop; cfg.model_id = model_id;
    rc = freq ? aiaec_get_mem_size_freq(&cfg, &req) : aiaec_get_mem_size(&cfg, &req);
    CHECK(rc == AIAEC_OK, "%s %d/%d: get_mem_size rc %d (%s)", name, sr, fft, rc, aiaec_status_text(rc));
    if (rc != AIAEC_OK) return;
    rc = aiaec_get_graph_info(&cfg, &gi);
    CHECK(rc == AIAEC_OK && gi.model_id == model_id && gi.frames == 1, "%s: graph info rc %d", name, rc);
    if (rc != AIAEC_OK) return;
    pool = alloc_aligned((size_t)req.bytes, req.alignment);
    s16 = (int16_t *)calloc((size_t)hop, sizeof(int16_t));
    out = (int16_t *)calloc((size_t)hop, sizeof(int16_t));
    f32 = (float *)calloc((size_t)hop + 1u, sizeof(float));   /* hop samples, or the n_bins = hop + 1 of one frame */
    f_out = (float *)calloc(2u * ((size_t)hop + 1u), sizeof(float));
    memset(ev, 0, sizeof ev);
    rc = freq ? aiaec_init_freq(&cfg, pool, (size_t)req.bytes, &fctx) : aiaec_init(&cfg, pool, (size_t)req.bytes, &ctx);
    CHECK(rc == AIAEC_OK && (freq ? (void *)fctx : (void *)ctx), "%s: init rc %d (%s)", name, rc, aiaec_status_text(rc));
    if (rc == AIAEC_OK) {
        memset(&in, 0, sizeof in);
        memset(&fin, 0, sizeof fin);
        in.kind = fin.kind = gi.input_kind; in.samples = hop; fin.frames = 1;
        if (gi.input_kind == AIAEC_INPUT_MIC_FAR) {
            in.u.mic_far.mic_in = s16; in.u.mic_far.far_in = s16;
            fin.u.mic_far.mic_re = fin.u.mic_far.mic_im = fin.u.mic_far.far_re = fin.u.mic_far.far_im = f32;
        } else {
            in.u.residual_far.residual_in = f32; in.u.residual_far.far_in = f32;
            in.u.residual_far.events = ev; in.u.residual_far.event_count = 1;
            fin.u.residual_far.err_re = fin.u.residual_far.err_im = fin.u.residual_far.far_re = fin.u.residual_far.far_im = f32;
            fin.u.residual_far.events = ev; fin.u.residual_far.event_count = 1;
        }
        rc = freq ? aiaec_preprocess_freq(fctx, &fin, &work) : aiaec_preprocess(ctx, &in, &work);
        CHECK(rc == AIAEC_OK && work.action == STREAM_WORK_SUBMIT && work.input_count == gi.ports.signal_in_count &&
              work.output_count == gi.ports.head_out_count, "%s: preprocess rc %d, work %d/%d", name, rc, work.input_count,
              work.output_count);
        if (rc == AIAEC_OK) {
            fill_heads(&work);
            rc = freq ? aiaec_postprocess_freq(fctx, 0, f_out, f_out + hop + 1) : aiaec_postprocess(ctx, 0, out);
            CHECK(rc == AIAEC_OK, "%s: postprocess rc %d", name, rc);
        }
    }
    printf("aiaec %-8s model %2d %5d Hz / %4d %s: pool %llu, kind %d, %d in / %d out\n", name, model_id, sr, fft,
           freq ? "freq" : "pcm ", (unsigned long long)req.bytes, (int)gi.input_kind, gi.ports.signal_in_count,
           gi.ports.head_out_count);
    free(pool); free(s16); free(out); free(f32); free(f_out);
}

static void refused_ids(void) {
    static const int bad[] = { 0, 999, -1 };
    size_t i;
    for (i = 0; i < sizeof bad / sizeof bad[0]; ++i) {
        AinrConfig nc = {0};
        AiaecConfig ac;
        AinrGraphInfo ngi;
        AiaecGraphInfo agi;
        StreamMemReq req;
        nc.sr = 16000; nc.fft = 256; nc.hop_in = 128; nc.model_id = bad[i];
        ac.sr = 16000; ac.fft = 256; ac.hop_in = 128; ac.model_id = bad[i];
        CHECK(ainr_get_mem_size(&nc, &req) == AINR_ERR_MODEL_ID, "ainr model %d: get_mem_size must refuse", bad[i]);
        CHECK(ainr_get_graph_info(&nc, &ngi) == AINR_ERR_MODEL_ID, "ainr model %d: get_graph_info must refuse", bad[i]);
        CHECK(aiaec_get_mem_size(&ac, &req) == AIAEC_ERR_MODEL_ID, "aiaec model %d: get_mem_size must refuse", bad[i]);
        CHECK(aiaec_get_graph_info(&ac, &agi) == AIAEC_ERR_MODEL_ID, "aiaec model %d: get_graph_info must refuse", bad[i]);
    }
}

/* The largest port counts seen over the reported graphs. */
typedef struct Capacity { int signals, heads, inputs, outputs, graphs; } Capacity;

static void capacity_take(Capacity *c, const StreamWiring *w) {
    ++c->graphs;
    if (w->signal_in_count > c->signals) c->signals = w->signal_in_count;
    if (w->head_out_count > c->heads) c->heads = w->head_out_count;
    if (w->input_count > c->inputs) c->inputs = w->input_count;
    if (w->output_count > c->outputs) c->outputs = w->output_count;
}

/* The port capacities of the shared headers are exactly the largest graph of either library: every model id over the
 * registered grids and N 1..64 through get_graph_info (21 graphs). */
static void capacities(void) {
    static const int ainr_ids[] = { AINR_MODEL_ID_FULL, AINR_MODEL_ID_LITE, AINR_MODEL_ID_FULL_L0 };
    static const int aiaec_ids[] = { AIAEC_MODEL_ID_E2E, AIAEC_MODEL_ID_HYBRID };
    static const int grids[][2] = { {16000, 256}, {16000, 512}, {32000, 512}, {48000, 1024} };
    Capacity cap = { 0, 0, 0, 0, 0 };
    int g, n;
    size_t i;
    for (g = 0; g < 4; ++g) for (n = 1; n <= 64; ++n) {
        for (i = 0; i < sizeof ainr_ids / sizeof ainr_ids[0]; ++i) {
            AinrConfig c = {0};
            AinrGraphInfo gi;
            c.sr = grids[g][0]; c.fft = grids[g][1]; c.hop_in = n * (grids[g][1] / 2); c.model_id = ainr_ids[i];
            if (ainr_get_graph_info(&c, &gi) == AINR_OK) capacity_take(&cap, &gi.ports);
        }
        for (i = 0; i < sizeof aiaec_ids / sizeof aiaec_ids[0]; ++i) {
            AiaecConfig c;
            AiaecGraphInfo gi;
            c.sr = grids[g][0]; c.fft = grids[g][1]; c.hop_in = n * (grids[g][1] / 2); c.model_id = aiaec_ids[i];
            if (aiaec_get_graph_info(&c, &gi) == AIAEC_OK) capacity_take(&cap, &gi.ports);
        }
    }
    CHECK(cap.graphs == 21, "%d graphs reported, want 21", cap.graphs);
    CHECK(cap.signals == STREAM_WORK_MAX_INPUTS && cap.heads == STREAM_WORK_MAX_OUTPUTS && cap.inputs == STREAM_MAX_IN_PORTS &&
          cap.outputs == STREAM_MAX_OUT_PORTS,
          "largest graph %d signals / %d heads / %d in / %d out, capacities %d / %d / %d / %d", cap.signals, cap.heads,
          cap.inputs, cap.outputs, STREAM_WORK_MAX_INPUTS, STREAM_WORK_MAX_OUTPUTS, STREAM_MAX_IN_PORTS, STREAM_MAX_OUT_PORTS);
}

/* The codes both products share: one value and one text; a product's own codes are unknown to the other. */
static void shared_status(void) {
    static const int pairs[][2] = {
        { AINR_OK, AIAEC_OK }, { AINR_ERR_NULL, AIAEC_ERR_NULL }, { AINR_ERR_MODEL_ID, AIAEC_ERR_MODEL_ID },
        { AINR_ERR_GRID, AIAEC_ERR_GRID }, { AINR_ERR_IN_HOP, AIAEC_ERR_IN_HOP },
        { AINR_ERR_FRAMES_PER_CALL, AIAEC_ERR_FRAMES_PER_CALL }, { AINR_ERR_POOL, AIAEC_ERR_POOL },
        { AINR_ERR_SEQUENCE, AIAEC_ERR_SEQUENCE }, { AINR_ERR_NONFINITE_INPUT, AIAEC_ERR_NONFINITE_INPUT },
        { AINR_ERR_NO_GRAPH, AIAEC_ERR_NO_GRAPH }, { 1, 1 } };
    const char *unknown = ainr_status_text(1);
    size_t i;
    for (i = 0; i < sizeof pairs / sizeof pairs[0]; ++i)
        CHECK(pairs[i][0] == pairs[i][1] && strcmp(ainr_status_text(pairs[i][0]), aiaec_status_text(pairs[i][1])) == 0,
              "status %d / %d: \"%s\" vs \"%s\"", pairs[i][0], pairs[i][1], ainr_status_text(pairs[i][0]),
              aiaec_status_text(pairs[i][1]));
    CHECK(strcmp(aiaec_status_text(AINR_ERR_ERB_TABLES), unknown) == 0, "aiaec knows AINR_ERR_ERB_TABLES");
    CHECK(strcmp(ainr_status_text(AIAEC_ERR_INPUT_KIND), unknown) == 0 && strcmp(ainr_status_text(AIAEC_ERR_INPUT_SIZE), unknown) == 0,
          "ainr knows an AIAEC input code");
}

int main(void) {
    int freq;
    shared_status();
    refused_ids();
    capacities();
    for (freq = 0; freq <= 1; ++freq) {
        aiaec_model(AIAEC_MODEL_ID_E2E, 16000, 256, freq, "e2e");
        aiaec_model(AIAEC_MODEL_ID_E2E, 48000, 1024, freq, "e2e");
        aiaec_model(AIAEC_MODEL_ID_HYBRID, 16000, 256, freq, "hybrid");
        aiaec_model(AIAEC_MODEL_ID_HYBRID, 48000, 1024, freq, "hybrid");
        ainr_model(AINR_MODEL_ID_FULL, 16000, 256, freq, "full");
        ainr_model(AINR_MODEL_ID_FULL, 48000, 1024, freq, "full");
        ainr_model(AINR_MODEL_ID_FULL_L0, 32000, 512, freq, "full_l0");
        ainr_model(AINR_MODEL_ID_LITE, 48000, 1024, freq, "lite");
    }

    if (g_fail) { printf("test_ai_audio: FAIL (%d)\n", g_fail); return 1; }
    printf("test_ai_audio: PASS (every model id of ainr.h and aiaec.h, both families, from one archive)\n");
    return 0;
}
