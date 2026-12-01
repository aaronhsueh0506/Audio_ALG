/* The board samples' AIAEC graph rows (graph_io_deepvqes.h, graph_io_alignulcnet.h) against the StreamWork of
 * real pre calls (PCM, _freq) for the product this binary is built for (-DAIAEC_PRODUCT_MODEL_ID: 1 DeepVQE-S,
 * 10 Align-ULCNet): every SUBMIT block passes GRAPH_IO_CHECK_WORK against the row of its configuration. Every row is a
 * configuration the library accepts; a configuration it accepts without a row (N in the model's range) is
 * GRAPH_IO_ERR_NO_ROW. Every row names the model's one graph file <model>/nvt_model.bin. Align-ULCNet also runs an event hop: N = 1 is BYPASS with
 * an empty work, N = 4 at hop 2 puts frame_reset 0010 in the last signal. A SUBMIT work has pairwise disjoint
 * buffers and empty slots beyond its signals. The rows
 * against a fresh export are pinned by AIAEC/tests/test_aiaec_bind_info_pin.py. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aiaec.h"
#include "aiaec_product.h"
#include "aiaec_test_fixture.h"
#include "deepvqe_ccm_up_file.h"
#include "graph_io.h"
#include "deepvqe_prepost.h"
#include "ulcnet_model_io.h"
#include "graph_io_alignulcnet.h"
#include "graph_io_deepvqes.h"
#if AIAEC_PRODUCT_MODEL_ID == 10
#define FIND(sr, fft, n, mc) graph_io_alignulcnet_find(sr, fft, n, mc)
#define ROW_COUNT GRAPH_IO_ALIGNULCNET_ROW_COUNT
#define IS_ALIGN 1
#define MODEL_FILE "alignulcnet/nvt_model.bin"
#define ROW_AT(i, mc) graph_io_alignulcnet_row(i, mc)
#else
#define FIND(sr, fft, n, mc) graph_io_deepvqes_find(sr, fft, n, mc)
#define ROW_COUNT GRAPH_IO_DEEPVQES_ROW_COUNT
#define IS_ALIGN 0
#define MODEL_FILE "deepvqes/nvt_model.bin"
#define ROW_AT(i, mc) graph_io_deepvqes_row(i, mc)
#endif

static int g_fail, g_patterns;
#define CHECK(cond, ...) do { if (!(cond)) { ++g_fail; fprintf(stderr, "FAIL (line %d): ", __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

static int disjoint(const void *a, size_t na, const void *b, size_t nb)
{
    const unsigned char *pa = (const unsigned char *)a, *pb = (const unsigned char *)b;
    return pa + na * sizeof(float) <= pb || pb + nb * sizeof(float) <= pa;
}

static void compare_work(const char *tag, const GraphIoConfig *mc, const StreamWork *work)
{
    int i, rc;
    const StreamWiring *w = &mc->wiring;
#if !IS_ALIGN
    CHECK(graph_io_state_count(mc) == DEEPVQE_STATE_COUNT, "%s state count %d, the library has %d", tag,
          graph_io_state_count(mc), (int)DEEPVQE_STATE_COUNT);
#endif
    CHECK(work->action == STREAM_WORK_SUBMIT, "%s action %d", tag, (int)work->action);
    CHECK(work->input_count == w->signal_in_count, "%s input_count %d vs %d", tag, work->input_count, w->signal_in_count);
    CHECK(work->output_count == w->head_out_count, "%s output_count %d vs %d", tag, work->output_count, w->head_out_count);
    for (i = 0; i < work->input_count && i < w->signal_in_count; ++i)
        CHECK(work->inputs[i].b == w->inputs[i].b && work->inputs[i].c == w->inputs[i].c &&
              work->inputs[i].h == w->inputs[i].h && work->inputs[i].w == w->inputs[i].w &&
              work->inputs[i].elements == w->inputs[i].elements, "%s signal %d shape", tag, i);
    for (i = 0; i < work->output_count && i < w->head_out_count; ++i)
        CHECK(work->outputs[i].b == w->outputs[i].b && work->outputs[i].c == w->outputs[i].c &&
              work->outputs[i].h == w->outputs[i].h && work->outputs[i].w == w->outputs[i].w &&
              work->outputs[i].elements == w->outputs[i].elements, "%s head %d shape", tag, i);
    for (i = work->input_count; i < STREAM_WORK_MAX_INPUTS; ++i)
        CHECK(work->inputs[i].data == NULL && work->inputs[i].elements == 0u && work->inputs[i].w == 0u,
              "%s inputs[%d] beyond the %d signals is not empty", tag, i, work->input_count);
    for (i = 0; i < work->input_count; ++i) {
        int j;
        for (j = i + 1; j < work->input_count; ++j)
            CHECK(disjoint(work->inputs[i].data, work->inputs[i].elements, work->inputs[j].data, work->inputs[j].elements),
                  "%s inputs[%d] and inputs[%d] overlap", tag, i, j);
        for (j = 0; j < work->output_count; ++j)
            CHECK(disjoint(work->inputs[i].data, work->inputs[i].elements, work->outputs[j].data, work->outputs[j].elements),
                  "%s inputs[%d] overlaps outputs[%d]", tag, i, j);
    }
    for (i = 0; i < work->output_count; ++i) {
        int j;
        for (j = i + 1; j < work->output_count; ++j)
            CHECK(disjoint(work->outputs[i].data, work->outputs[i].elements, work->outputs[j].data, work->outputs[j].elements),
                  "%s outputs[%d] and outputs[%d] overlap", tag, i, j);
    }
    GRAPH_IO_CHECK_WORK(rc, mc, work);
    CHECK(rc == GRAPH_IO_OK, "%s GRAPH_IO_CHECK_WORK rc %d", tag, rc);
    CHECK(graph_io_fits(mc, STREAM_WORK_MAX_INPUTS, STREAM_WORK_MAX_OUTPUTS) == GRAPH_IO_OK, "%s fits", tag);
}

/* One pre call of `family` on a fresh init; event_hop < 0: no event. Returns the pre status. */
static int run_pre(const AiaecConfig *cfg, int family, int event_hop, StreamWork *work)
{
    StreamMemReq req;
    AiaecCtx *pcm = NULL; AiaecFreqCtx *freq = NULL;
    AiaecInput in; AiaecFreqInput fin;
    AiaecAlignEvent *events;
    int16_t *s16; float *f32;
    void *pool = NULL;
    int rc, n = cfg->hop_in / (cfg->fft / 2), bins = cfg->fft / 2 + 1;

    rc = family == 0 ? aiaec_get_mem_size(cfg, &req) : aiaec_get_mem_size_freq(cfg, &req);
    if (rc != AIAEC_OK) return rc;
    if (posix_memalign(&pool, req.alignment, (size_t)req.bytes) != 0) exit(2);
    rc = family == 0 ? aiaec_init(cfg, pool, (size_t)req.bytes, &pcm)
                     : aiaec_init_freq(cfg, pool, (size_t)req.bytes, &freq);
    if (rc != AIAEC_OK) { free(pool); return rc; }
    events = (AiaecAlignEvent *)calloc((size_t)n, sizeof *events);
    s16 = (int16_t *)calloc((size_t)cfg->hop_in, sizeof *s16);
    f32 = (float *)calloc((size_t)(cfg->hop_in > n * bins ? cfg->hop_in : n * bins), sizeof *f32);
    if (event_hop >= 0 && event_hop < n) events[event_hop].changed = 1;
    memset(work, 0x5a, sizeof *work); memset(&in, 0, sizeof in); memset(&fin, 0, sizeof fin);
#if IS_ALIGN
    in.kind = AIAEC_INPUT_ALIGN_ULCNET; in.samples = cfg->hop_in;
    in.u.align_ulcnet.residual_in = f32; in.u.align_ulcnet.far_in = f32;
    in.u.align_ulcnet.events = events; in.u.align_ulcnet.event_count = n;
    fin.kind = AIAEC_INPUT_ALIGN_ULCNET; fin.frames = n;
    fin.u.align_ulcnet.err_re = fin.u.align_ulcnet.err_im = fin.u.align_ulcnet.far_re =
        fin.u.align_ulcnet.far_im = f32;
    fin.u.align_ulcnet.events = events; fin.u.align_ulcnet.event_count = n;
#else
    in.kind = AIAEC_INPUT_DEEPVQE_S; in.samples = cfg->hop_in;
    in.u.deepvqe_s.mic_in = s16; in.u.deepvqe_s.far_in = s16;
    fin.kind = AIAEC_INPUT_DEEPVQE_S; fin.frames = n;
    fin.u.deepvqe_s.mic_re = fin.u.deepvqe_s.mic_im = fin.u.deepvqe_s.far_re = fin.u.deepvqe_s.far_im = f32;
#endif
    rc = family == 0 ? aiaec_preprocess(pcm, &in, work) : aiaec_preprocess_freq(freq, &fin, work);
    if (rc == AIAEC_OK && IS_ALIGN && work->input_count == 5 && event_hop >= 0) {
        char pattern[65];   /* frame_reset is the last signal: 1.0 at the event hop only */
        int k;
        for (k = 0; k < n; ++k) pattern[k] = work->inputs[4].data[k] == 1.0f ? '1' : work->inputs[4].data[k] == 0.0f ? '0' : '?';
        pattern[n] = '\0';
        CHECK(n != 4 || event_hop != 2 || strcmp(pattern, "0010") == 0, "frame_reset %s, want 0010", pattern);
        CHECK(pattern[event_hop] == '1' && strchr(pattern, '1') == strrchr(pattern, '1'), "frame_reset %s: one event at %d",
              pattern, event_hop);
        ++g_patterns;
    }
    free(pool); free(events); free(s16); free(f32);
    return rc;
}

int main(void)
{
    static const int ffts[] = { 128, 256, 512, 1024 };
    static const int srs[] = { 16000, 48000 };
    int si, fi, n, ri, no_row = 0, accepted = 0, rows_hit = 0, compared = 0, family;

    /* The wiring tables and the libraries name the same graph layouts. */
    CHECK(GRAPH_IO_DEEPVQES_LAYOUT == DEEPVQE_PREPOST_LAYOUT_VERSION,
          "DeepVQE-S layout version: table %d, deepvqe_prepost.h %d", (int)GRAPH_IO_DEEPVQES_LAYOUT,
          (int)DEEPVQE_PREPOST_LAYOUT_VERSION);
    CHECK(GRAPH_IO_ALIGNULCNET_LAYOUT_ONE_FRAME == ULCNET_MODEL_IO_LAYOUT_VERSION,
          "Align-ULCNet one-frame layout: table %d, ulcnet_model_io.h %d", (int)GRAPH_IO_ALIGNULCNET_LAYOUT_ONE_FRAME,
          (int)ULCNET_MODEL_IO_LAYOUT_VERSION);
    CHECK(GRAPH_IO_ALIGNULCNET_LAYOUT_PACKET == ULCNET_MODEL_IO_PACKET_LAYOUT_VERSION,
          "Align-ULCNet packet layout: table %d, ulcnet_model_io.h %d", (int)GRAPH_IO_ALIGNULCNET_LAYOUT_PACKET,
          (int)ULCNET_MODEL_IO_PACKET_LAYOUT_VERSION);
    /* DeepVQE-S: fifteen state tensors, the ccm_up weights file sits beside the graph file and holds the weights the library reads. */
    CHECK(DEEPVQE_STATE_COUNT == 15, "DeepVQE-S state count %d, pinned 15", (int)DEEPVQE_STATE_COUNT);
    CHECK(DEEPVQE_CCM_UP_FILE_FLOATS == DEEPVQE_CCM_UP_WEIGHTS, "ccm_up file floats %d, library weights %d", (int)DEEPVQE_CCM_UP_FILE_FLOATS,
          (int)DEEPVQE_CCM_UP_WEIGHTS);
    CHECK(strcmp(GRAPH_IO_DEEPVQES_CCM_UP_FILE, "deepvqes/ccm_up.bin") == 0, "ccm_up file %s", GRAPH_IO_DEEPVQES_CCM_UP_FILE);
    /* Every row names the model's graph file, and a row is a configuration the library accepts. */
    for (ri = 0; ri < ROW_COUNT; ++ri) {
        GraphIoConfig rc_cfg;
        AiaecConfig rcfg;
        StreamMemReq rreq;
        int grc = ROW_AT(ri, &rc_cfg);

        memset(&rcfg, 0, sizeof rcfg);
        rcfg.ccm_up_weights = aiaec_test_dense_weights();
        CHECK(grc == GRAPH_IO_OK, "row %d: expand rc %d", ri, grc);
        if (grc != GRAPH_IO_OK) continue;
        CHECK(rc_cfg.file != NULL && strcmp(rc_cfg.file, MODEL_FILE) == 0, "row %d (sr %d fft %d N %d): file %s, want %s", ri,
              rc_cfg.sample_rate, rc_cfg.fft, rc_cfg.n, rc_cfg.file ? rc_cfg.file : "(null)", MODEL_FILE);
        rcfg.sr = rc_cfg.sample_rate; rcfg.fft = rc_cfg.fft; rcfg.hop_in = rc_cfg.n * (rc_cfg.fft / 2);
        CHECK(aiaec_get_mem_size(&rcfg, &rreq) == AIAEC_OK, "row %d: the library refuses its configuration", ri);
    }

    for (si = 0; si < 2; ++si) for (fi = 0; fi < 4; ++fi) for (n = 1; n <= 8; ++n) {
        AiaecConfig cfg;
        GraphIoConfig mc;
        StreamMemReq req;
        int lib_ok, row_ok;

        memset(&cfg, 0, sizeof cfg);
        cfg.ccm_up_weights = aiaec_test_dense_weights();
        cfg.sr = srs[si]; cfg.fft = ffts[fi]; cfg.hop_in = n * (ffts[fi] / 2);
        lib_ok = aiaec_get_mem_size(&cfg, &req) == AIAEC_OK;
        row_ok = FIND(cfg.sr, cfg.fft, graph_io_frames(cfg.fft, cfg.hop_in), &mc) == GRAPH_IO_OK;
        accepted += lib_ok; rows_hit += row_ok;
        CHECK(!row_ok || lib_ok, "sr %d fft %d N %d: model config has a row, the library refuses it", cfg.sr, cfg.fft, n);
        if (lib_ok && !row_ok) {
            /* accepted by the library, no graph: the sample refuses it before any accelerator call */
            CHECK(FIND(cfg.sr, cfg.fft, n, &mc) == GRAPH_IO_ERR_NO_ROW, "sr %d fft %d N %d: want GRAPH_IO_ERR_NO_ROW", cfg.sr,
                  cfg.fft, n);
            ++no_row;
        }
        if (!lib_ok || !row_ok) continue;
        for (family = 0; family < 2; ++family) {
            StreamWork work;
            char tag[96];
            int rc, e, ev, n_events = IS_ALIGN ? 2 : 1;   /* no event, then (Align-ULCNet) an event at hop 2 or the last */
            for (e = 0; e < n_events; ++e) {
                ev = e == 0 ? -1 : (n > 2 ? 2 : n - 1);
                snprintf(tag, sizeof tag, "sr %d fft %d N %d family %d event_hop %d", cfg.sr, cfg.fft, n, family, ev);
                rc = run_pre(&cfg, family, ev, &work);
                CHECK(rc == AIAEC_OK, "%s pre rc %d", tag, rc);
                if (rc != AIAEC_OK) continue;
                if (IS_ALIGN && n == 1 && ev == 0) {
                    /* an N = 1 event hop is BYPASS: no tensors, so no boundary check (and none would pass) */
                    CHECK(work.action == STREAM_WORK_BYPASS && work.input_count == 0 && work.output_count == 0,
                          "%s expected BYPASS with an empty work", tag);
                    CHECK(graph_io_check_counts(&mc, work.input_count, work.output_count) == GRAPH_IO_ERR_COUNT,
                          "%s the boundary check must reject an empty BYPASS work", tag);
                    ++compared;
                    continue;
                }
                compare_work(tag, &mc, &work);
                ++compared;
            }
        }
    }
    CHECK(rows_hit == ROW_COUNT, "%d rows, %d hit by the sweep", ROW_COUNT, rows_hit);
    CHECK(no_row > 0, "the sweep found no library-accepted configuration without a row");
    if (g_fail) return 1;
    printf("test_aiaec_graph_io[%s]: PASS (library-accepted configs %d, rows hit %d of %d, accepted without a row %d, pre calls compared %d, frame_reset patterns %d)\n",
           IS_ALIGN ? "align_ulcnet" : "deepvqe_s", accepted, rows_hit, ROW_COUNT, no_row, compared, g_patterns);
    return 0;
}
