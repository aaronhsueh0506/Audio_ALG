/* The one archive serves every model. Built against the assembled archive with the two customer headers only
 * (stream/Makefile test-models): for each AIAEC model (E2E, HYBRID) and each AINR model (FULL, FULL_L0, LITE) one
 * registered grid runs get_mem_size -> get_graph_info -> init -> blocks until the first job, its heads filled by a
 * stand-in accelerator -> postprocess; NONE and an unknown id are refused by both libraries before the grid is read.
 * argv[1] 1: the lite model is in the archive and runs too; 0 (default): it is a separate archive variant still and must
 * be refused with AINR_ERR_MODEL_ID. */

#define _POSIX_C_SOURCE 200112L   /* posix_memalign under -std=c99 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ainr.h"
#include "aiaec.h"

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

/* One AINR model at (sr, fft), N = 1: the graph's ERB tables, init, blocks until the first job, postprocess. */
static void ainr_model(int model_id, int sr, int fft, const char *name) {
    AinrConfig cfg = {0};
    StreamMemReq req;
    AinrGraphInfo gi;
    AinrCtx *ctx = NULL;
    StreamWork work;
    void *pool;
    float *fwd, *inv;
    int16_t *pcm;
    int rc, b, submitted = 0;

    cfg.sr = sr; cfg.fft = fft; cfg.hop_in = fft / 2; cfg.model_id = model_id;
    rc = ainr_get_mem_size(&cfg, &req);
    CHECK(rc == AINR_OK, "%s %d/%d: get_mem_size rc %d (%s)", name, sr, fft, rc, ainr_status_text(rc));
    if (rc != AINR_OK) return;
    rc = ainr_get_graph_info(&cfg, &gi);
    CHECK(rc == AINR_OK && gi.model_id == model_id && gi.file && gi.erb_file && gi.frames == 1, "%s: graph info rc %d", name, rc);
    if (rc != AINR_OK) return;
    make_tables(gi.n_bins, gi.n_erb, &fwd, &inv);
    cfg.erb_fwd = fwd; cfg.erb_inv = inv; cfg.n_erb = gi.n_erb;
    pool = alloc_aligned((size_t)req.bytes, req.alignment);
    pcm = (int16_t *)calloc((size_t)cfg.hop_in, sizeof(int16_t));
    rc = ainr_init(&cfg, pool, (size_t)req.bytes, &ctx);
    CHECK(rc == AINR_OK && ctx, "%s: init rc %d (%s)", name, rc, ainr_status_text(rc));
    for (b = 0; ctx && b < 4 && !submitted; ++b) {
        rc = ainr_preprocess(ctx, pcm, &work);
        CHECK(rc == AINR_OK, "%s block %d: preprocess rc %d", name, b, rc);
        if (rc != AINR_OK) break;
        if (work.action == STREAM_WORK_SUBMIT) {
            CHECK(work.input_count == gi.ports.signal_in_count && work.output_count == gi.ports.head_out_count,
                  "%s: work %d/%d vs graph %d/%d", name, work.input_count, work.output_count, gi.ports.signal_in_count,
                  gi.ports.head_out_count);
            fill_heads(&work);
            submitted = 1;
        }
        CHECK(ainr_postprocess(ctx, submitted ? 0 : STREAM_RUN_NOT_STARTED, pcm) == AINR_OK, "%s block %d: postprocess", name, b);
    }
    CHECK(submitted, "%s: no block with a job within 4 blocks", name);
    printf("ainr %-8s model %d %5d Hz / %4d: pool %llu, graph %s, %d in / %d out\n", name, model_id, sr, fft,
           (unsigned long long)req.bytes, gi.file, gi.ports.signal_in_count, gi.ports.head_out_count);
    free(pool); free(pcm); free(fwd); free(inv);
}

/* One AIAEC model at 16k/256 N = 1 and 48k/1024 N = 1: init, one zero block of its kind, postprocess. */
static void aiaec_model(int model_id, int sr, int fft, const char *name) {
    AiaecConfig cfg;
    StreamMemReq req;
    AiaecGraphInfo gi;
    AiaecCtx *ctx = NULL;
    StreamWork work;
    AiaecInput in;
    void *pool;
    int16_t *s16, *out;
    float *f32;
    AiaecAlignEvent ev[1];
    int rc, hop = fft / 2;

    cfg.sr = sr; cfg.fft = fft; cfg.hop_in = hop; cfg.model_id = model_id;
    rc = aiaec_get_mem_size(&cfg, &req);
    CHECK(rc == AIAEC_OK, "%s %d/%d: get_mem_size rc %d (%s)", name, sr, fft, rc, aiaec_status_text(rc));
    if (rc != AIAEC_OK) return;
    rc = aiaec_get_graph_info(&cfg, &gi);
    CHECK(rc == AIAEC_OK && gi.model_id == model_id && gi.file && gi.frames == 1, "%s: graph info rc %d", name, rc);
    if (rc != AIAEC_OK) return;
    pool = alloc_aligned((size_t)req.bytes, req.alignment);
    s16 = (int16_t *)calloc((size_t)hop, sizeof(int16_t));
    out = (int16_t *)calloc((size_t)hop, sizeof(int16_t));
    f32 = (float *)calloc((size_t)hop, sizeof(float));
    memset(ev, 0, sizeof ev);
    rc = aiaec_init(&cfg, pool, (size_t)req.bytes, &ctx);
    CHECK(rc == AIAEC_OK && ctx, "%s: init rc %d (%s)", name, rc, aiaec_status_text(rc));
    if (ctx) {
        memset(&in, 0, sizeof in);
        in.kind = gi.input_kind; in.samples = hop;
        if (gi.input_kind == AIAEC_INPUT_MIC_FAR) {
            in.u.mic_far.mic_in = s16; in.u.mic_far.far_in = s16;
        } else {
            in.u.residual_far.residual_in = f32; in.u.residual_far.far_in = f32;
            in.u.residual_far.events = ev; in.u.residual_far.event_count = 1;
        }
        rc = aiaec_preprocess(ctx, &in, &work);
        CHECK(rc == AIAEC_OK && work.action == STREAM_WORK_SUBMIT && work.input_count == gi.ports.signal_in_count &&
              work.output_count == gi.ports.head_out_count, "%s: preprocess rc %d, work %d/%d", name, rc, work.input_count,
              work.output_count);
        if (rc == AIAEC_OK) {
            fill_heads(&work);
            CHECK(aiaec_postprocess(ctx, 0, out) == AIAEC_OK, "%s: postprocess", name);
        }
    }
    printf("aiaec %-8s model %2d %5d Hz / %4d: pool %llu, graph %s, kind %d, %d in / %d out\n", name, model_id, sr, fft,
           (unsigned long long)req.bytes, gi.file, (int)gi.input_kind, gi.ports.signal_in_count, gi.ports.head_out_count);
    free(pool); free(s16); free(out); free(f32);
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

int main(int argc, char **argv) {
    const int lite_in_archive = argc > 1 ? atoi(argv[1]) : 0;

    refused_ids();
    aiaec_model(AIAEC_MODEL_ID_E2E, 16000, 256, "e2e");
    aiaec_model(AIAEC_MODEL_ID_E2E, 48000, 1024, "e2e");
    aiaec_model(AIAEC_MODEL_ID_HYBRID, 16000, 256, "hybrid");
    aiaec_model(AIAEC_MODEL_ID_HYBRID, 48000, 1024, "hybrid");
    ainr_model(AINR_MODEL_ID_FULL, 16000, 256, "full");
    ainr_model(AINR_MODEL_ID_FULL, 48000, 1024, "full");
    ainr_model(AINR_MODEL_ID_FULL_L0, 32000, 512, "full_l0");
    if (lite_in_archive) {
        ainr_model(AINR_MODEL_ID_LITE, 48000, 1024, "lite");
    } else {
        AinrConfig cfg = {0};
        StreamMemReq req;
        cfg.sr = 48000; cfg.fft = 1024; cfg.hop_in = 512; cfg.model_id = AINR_MODEL_ID_LITE;
        CHECK(ainr_get_mem_size(&cfg, &req) == AINR_ERR_MODEL_ID, "lite is not in this archive: must be refused");
        printf("ainr lite     model %d: not in this archive (refused)\n", (int)AINR_MODEL_ID_LITE);
    }

    if (g_fail) { printf("test_ai_audio: FAIL (%d)\n", g_fail); return 1; }
    printf("test_ai_audio: PASS (every model id of ainr.h and aiaec.h from one archive)\n");
    return 0;
}
