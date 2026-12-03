/* The AIAEC graph rows (graph_io_deepvqes.h, graph_io_alignulcnet.h) and aiaec_get_graph_info() for the model this
 * binary is built for (-DAIAEC_TEST_MODEL_ID: 1 DeepVQE-S, 10 Align-ULCNet). Over a sweep of (sr, fft, N): a
 * configuration with a row gets exactly that row from aiaec_get_graph_info() (file, N, model ID, input kind, every
 * port with its peer); one the library accepts without a row gets AIAEC_ERR_NO_GRAPH; one it refuses gets
 * aiaec_get_mem_size()'s code; info is zeroed on every refusal. Every SUBMIT block of real pre calls (PCM, _freq)
 * passes stream_check_work() against its row. Every row names the model's one graph file <model>/nvt_model.bin.
 * Align-ULCNet also runs an event hop: N = 1 is BYPASS with an empty work, N = 4 at hop 2 puts frame_reset 0010 in the
 * last signal. A SUBMIT work has pairwise disjoint buffers and empty slots beyond its signals. The rows against a
 * fresh export are pinned by AIAEC/tests/test_aiaec_bind_info_pin.py. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aiaec.h"
#include "graph_io.h"
#include "stream_check.h"
#include "../../common/tests/stream_test_work.h"
#include "deepvqe_prepost.h"
#include "ulcnet_model_io.h"
#include "graph_io_alignulcnet.h"
#include "graph_io_deepvqes.h"
#if AIAEC_TEST_MODEL_ID == AIAEC_MODEL_ID_HYBRID
#define FIND(sr, fft, n, gc) graph_io_alignulcnet_find(sr, fft, n, gc)
#define ROW_COUNT GRAPH_IO_ALIGNULCNET_ROW_COUNT
#define IS_ALIGN 1
#define MODEL_FILE "alignulcnet/nvt_model.bin"
#define ROW_AT(i, gc) graph_io_alignulcnet_row(i, gc)
#define INPUT_KIND AIAEC_INPUT_RESIDUAL_FAR
#else
#define FIND(sr, fft, n, gc) graph_io_deepvqes_find(sr, fft, n, gc)
#define ROW_COUNT GRAPH_IO_DEEPVQES_ROW_COUNT
#define IS_ALIGN 0
#define MODEL_FILE "deepvqes/nvt_model.bin"
#define ROW_AT(i, gc) graph_io_deepvqes_row(i, gc)
#define INPUT_KIND AIAEC_INPUT_MIC_FAR
#endif

static int g_fail, g_patterns;
#define CHECK(cond, ...) do { if (!(cond)) { ++g_fail; fprintf(stderr, "FAIL (line %d): ", __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

static int disjoint(const void *a, size_t na, const void *b, size_t nb)
{
    const unsigned char *pa = (const unsigned char *)a, *pb = (const unsigned char *)b;
    return pa + na * sizeof(float) <= pb || pb + nb * sizeof(float) <= pa;
}

static int info_zeroed(const AiaecGraphInfo *gi)
{
    AiaecGraphInfo z;
    memset(&z, 0, sizeof z);
    return gi->file == NULL && gi->model_id == 0 && gi->frames == 0 && gi->input_kind == 0 &&
           stream_test_same_wiring(&gi->ports, &z.ports);
}

static void compare_work(const char *tag, const GraphIoConfig *gc, const StreamWork *work)
{
    int i, rc;
    const StreamWiring *w = &gc->wiring;
#if !IS_ALIGN
    CHECK(w->input_count - w->signal_in_count == DEEPVQE_STATE_COUNT, "%s state count %d, the library has %d", tag,
          w->input_count - w->signal_in_count, (int)DEEPVQE_STATE_COUNT);
#endif
    CHECK(work->action == STREAM_WORK_SUBMIT, "%s action %d", tag, (int)work->action);
    CHECK(work->input_count == w->signal_in_count, "%s input_count %d vs %d", tag, work->input_count, w->signal_in_count);
    CHECK(work->output_count == w->head_out_count, "%s output_count %d vs %d", tag, work->output_count, w->head_out_count);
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
    rc = stream_check_work(w, work);
    CHECK(rc == STREAM_PORT_OK, "%s stream_check_work rc %d", tag, rc);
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
    in.kind = AIAEC_INPUT_RESIDUAL_FAR; in.samples = cfg->hop_in;
    in.u.residual_far.residual_in = f32; in.u.residual_far.far_in = f32;
    in.u.residual_far.events = events; in.u.residual_far.event_count = n;
    fin.kind = AIAEC_INPUT_RESIDUAL_FAR; fin.frames = n;
    fin.u.residual_far.err_re = fin.u.residual_far.err_im = fin.u.residual_far.far_re =
        fin.u.residual_far.far_im = f32;
    fin.u.residual_far.events = events; fin.u.residual_far.event_count = n;
#else
    in.kind = AIAEC_INPUT_MIC_FAR; in.samples = cfg->hop_in;
    in.u.mic_far.mic_in = s16; in.u.mic_far.far_in = s16;
    fin.kind = AIAEC_INPUT_MIC_FAR; fin.frames = n;
    fin.u.mic_far.mic_re = fin.u.mic_far.mic_im = fin.u.mic_far.far_re = fin.u.mic_far.far_im = f32;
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
    /* Every row names the model's graph file, and a row is a configuration the library accepts. */
    for (ri = 0; ri < ROW_COUNT; ++ri) {
        GraphIoConfig rc_cfg;
        AiaecConfig rcfg;
        StreamMemReq rreq;
        int grc = ROW_AT(ri, &rc_cfg);

        CHECK(grc == GRAPH_IO_OK, "row %d: expand rc %d", ri, grc);
        if (grc != GRAPH_IO_OK) continue;
        CHECK(rc_cfg.file != NULL && strcmp(rc_cfg.file, MODEL_FILE) == 0, "row %d (sr %d fft %d N %d): file %s, want %s", ri,
              rc_cfg.sample_rate, rc_cfg.fft, rc_cfg.n, rc_cfg.file ? rc_cfg.file : "(null)", MODEL_FILE);
        rcfg.sr = rc_cfg.sample_rate; rcfg.fft = rc_cfg.fft; rcfg.hop_in = rc_cfg.n * (rc_cfg.fft / 2);
        rcfg.model_id = AIAEC_TEST_MODEL_ID;
        CHECK(aiaec_get_mem_size(&rcfg, &rreq) == AIAEC_OK, "row %d: the library refuses its configuration", ri);
    }

    for (si = 0; si < 2; ++si) for (fi = 0; fi < 4; ++fi) for (n = 1; n <= 8; ++n) {
        AiaecConfig cfg;
        AiaecGraphInfo gi;
        GraphIoConfig gc;
        StreamMemReq req;
        int lib_rc, info_rc, lib_ok, row_ok;

        cfg.sr = srs[si]; cfg.fft = ffts[fi]; cfg.hop_in = n * (ffts[fi] / 2); cfg.model_id = AIAEC_TEST_MODEL_ID;
        lib_rc = aiaec_get_mem_size(&cfg, &req);
        lib_ok = lib_rc == AIAEC_OK;
        row_ok = FIND(cfg.sr, cfg.fft, n, &gc) == GRAPH_IO_OK;
        memset(&gi, 0x5a, sizeof gi);
        info_rc = aiaec_get_graph_info(&cfg, &gi);
        accepted += lib_ok; rows_hit += row_ok;
        CHECK(!row_ok || lib_ok, "sr %d fft %d N %d: graph table has a row, the library refuses it", cfg.sr, cfg.fft, n);
        if (row_ok) {
            CHECK(info_rc == AIAEC_OK && stream_test_same_str(gi.file, gc.file) && gi.frames == n &&
                  gi.model_id == AIAEC_TEST_MODEL_ID && gi.input_kind == INPUT_KIND && stream_test_same_wiring(&gi.ports, &gc.wiring),
                  "sr %d fft %d N %d: graph info rc %d is not the row", cfg.sr, cfg.fft, n, info_rc);
        } else if (lib_ok) {
            /* accepted by the library, no graph: refused before any accelerator call */
            CHECK(info_rc == AIAEC_ERR_NO_GRAPH && info_zeroed(&gi), "sr %d fft %d N %d: graph info rc %d, want NO_GRAPH",
                  cfg.sr, cfg.fft, n, info_rc);
            ++no_row;
        } else {
            CHECK(info_rc == lib_rc && info_zeroed(&gi), "sr %d fft %d N %d: graph info rc %d, get_mem_size %d", cfg.sr,
                  cfg.fft, n, info_rc, lib_rc);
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
                    CHECK(stream_check_work(&gc.wiring, &work) == STREAM_PORT_ERR_WORK,
                          "%s the boundary check must reject an empty BYPASS work", tag);
                    ++compared;
                    continue;
                }
                compare_work(tag, &gc, &work);
                ++compared;
            }
        }
    }
    {
        AiaecConfig cfg;
        AiaecGraphInfo gi;
        cfg.sr = 16000; cfg.fft = 256; cfg.hop_in = 128; cfg.model_id = AIAEC_TEST_MODEL_ID;
        CHECK(aiaec_get_graph_info(NULL, &gi) == AIAEC_ERR_NULL && info_zeroed(&gi), "graph info of a NULL cfg");
        CHECK(aiaec_get_graph_info(&cfg, NULL) == AIAEC_ERR_NULL, "graph info into NULL");
        CHECK(strcmp(aiaec_status_text(AIAEC_ERR_NO_GRAPH), "unknown aiaec status") != 0, "NO_GRAPH has a text");
    }
    CHECK(rows_hit == ROW_COUNT, "%d rows, %d hit by the sweep", ROW_COUNT, rows_hit);
    CHECK(no_row > 0, "the sweep found no library-accepted configuration without a row");
    if (g_fail) return 1;
    printf("test_aiaec_graph_io[%s]: PASS (library-accepted configs %d, rows hit %d of %d, accepted without a row %d, pre calls compared %d, frame_reset patterns %d)\n",
           IS_ALIGN ? "align_ulcnet" : "deepvqe_s", accepted, rows_hit, ROW_COUNT, no_row, compared, g_patterns);
    return 0;
}
