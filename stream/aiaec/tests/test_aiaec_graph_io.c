/* The AIAEC graph rows (graph_io_deepvqes.h, graph_io_alignulcnet.h) and aiaec_get_graph_info() for the model this
 * binary is built for (-DAIAEC_TEST_MODEL_ID: 1 DeepVQE-S, 10 Align-ULCNet). Every row expands, follows the grid's
 * derived sizes (bins, the delay depth D of aiaec.c, frame_reset last at N > 1) and is a configuration the library
 * accepts. Over a sweep of (sr, fft, N): a configuration with a row gets exactly that row from aiaec_get_graph_info()
 * (N, model ID, input kind, every port with its peer); every other one gets aiaec_get_mem_size()'s code
 * (AIAEC_ERR_NO_GRAPH for a grid and N in range without a row); info is zeroed on every refusal. Every SUBMIT block of
 * real pre calls (PCM, _freq) passes stream_check_work() against its row. Align-ULCNet also runs an event hop: N = 1 is
 * BYPASS with an empty work, N = 4 at hop 2 puts frame_reset 0010 in the last signal. A SUBMIT work has pairwise
 * disjoint buffers and empty slots beyond its signals. The rows against a fresh export are pinned by
 * AIAEC/tests/test_aiaec_bind_info_pin.py. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aiaec.h"
#include "graph_io.h"
#include "stream_check.h"
#include "../../common/tests/stream_test_work.h"
#include "deepvqe_prepost.h"
#include "graph_io_alignulcnet.h"
#include "graph_io_deepvqes.h"
#if AIAEC_TEST_MODEL_ID == AIAEC_MODEL_ID_HYBRID
#define ROWS GRAPH_IO_ALIGNULCNET_ROWS
#define IS_ALIGN 1
#define INPUT_KIND AIAEC_INPUT_RESIDUAL_FAR
#else
#define ROWS GRAPH_IO_DEEPVQES_ROWS
#define IS_ALIGN 0
#define INPUT_KIND AIAEC_INPUT_MIC_FAR
#endif
#define ROW_COUNT GRAPH_IO_ROW_COUNT(ROWS)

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
    return gi->model_id == 0 && gi->frames == 0 && gi->input_kind == 0 && stream_test_same_wiring(&gi->ports, &z.ports);
}

static void compare_work(const char *tag, const StreamWiring *w, const StreamWork *work)
{
    int i, rc;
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

    /* Every row expands, follows its grid's derived sizes, and is a configuration the library accepts. */
    for (ri = 0; ri < ROW_COUNT; ++ri) {
        const GraphIoRow *r = &ROWS[ri];
        StreamWiring w;
        AiaecConfig rcfg;
        StreamMemReq rreq;
        const unsigned bins = (unsigned)r->fft / 2u + 1u, nf = (unsigned)r->frames;
        const unsigned d = (unsigned)((r->sample_rate + r->fft - 1) / r->fft);   /* ceil(0.5 s * sr / hop) */
        int grc = graph_io_expand(r, &w);

        CHECK(grc == GRAPH_IO_OK, "row %d: expand rc %d", ri, grc);
        if (grc != GRAPH_IO_OK) continue;
#if IS_ALIGN
        {   /* error_mag, far_mag, error_cos, error_sin [1, 1, N, bins], frame_reset [1, 1, 1, N] last at N > 1, output
             * [1, 2, N, bins], key / value history [1, 32, D, (bins + 9) / 10], logit history [1, 32, W, D] */
            int k, ok = w.signal_in_count == (nf > 1u ? 5 : 4) && w.head_out_count == 1 && w.input_count - w.signal_in_count == 4;
            for (k = 0; ok && k < 4; ++k)
                ok = w.inputs[k].b == 1u && w.inputs[k].c == 1u && w.inputs[k].h == nf && w.inputs[k].w == bins;
            ok = ok && (nf == 1u || (w.inputs[4].elements == nf && w.inputs[4].w == nf));
            ok = ok && w.outputs[0].c == 2u && w.outputs[0].h == nf && w.outputs[0].w == bins;
            k = w.signal_in_count;
            ok = ok && w.inputs[k].h == d && w.inputs[k].w == (bins + 9u) / 10u && w.inputs[k + 1].h == d &&
                 w.inputs[k + 1].w == (bins + 9u) / 10u && w.inputs[k + 2].w == d;
            CHECK(ok, "row %d (sr %d fft %d N %d): ports do not follow bins %u, D %u", ri, r->sample_rate, r->fft,
                  r->frames, bins, d);
        }
#else
        /* mic, far [1, 2, N, bins], output [1, N, bins, 18], the library's 16 states, align rings [1, C, D, ...] and
         * the score history [1, C, W, D] */
        CHECK(w.signal_in_count == 2 && w.head_out_count == 1 && w.input_count - w.signal_in_count == DEEPVQE_STATE_COUNT &&
              w.inputs[0].c == 2u && w.inputs[0].h == nf && w.inputs[0].w == bins && w.inputs[1].h == nf &&
              w.inputs[1].w == bins && w.outputs[0].c == nf && w.outputs[0].h == bins && w.outputs[0].w == 18u &&
              w.inputs[2].h == d && w.inputs[3].h == d && w.inputs[4].w == d,
              "row %d (sr %d fft %d N %d): ports do not follow bins %u, D %u", ri, r->sample_rate, r->fft, r->frames,
              bins, d);
#endif
        rcfg.sr = r->sample_rate; rcfg.fft = r->fft; rcfg.hop_in = r->frames * (r->fft / 2);
        rcfg.model_id = AIAEC_TEST_MODEL_ID;
        CHECK(aiaec_get_mem_size(&rcfg, &rreq) == AIAEC_OK, "row %d: the library refuses its configuration", ri);
    }

    for (si = 0; si < 2; ++si) for (fi = 0; fi < 4; ++fi) for (n = 1; n <= 8; ++n) {
        AiaecConfig cfg;
        AiaecGraphInfo gi;
        StreamWiring gw;
        const GraphIoRow *row;
        StreamMemReq req;
        int lib_rc, info_rc, lib_ok, row_ok;

        cfg.sr = srs[si]; cfg.fft = ffts[fi]; cfg.hop_in = n * (ffts[fi] / 2); cfg.model_id = AIAEC_TEST_MODEL_ID;
        lib_rc = aiaec_get_mem_size(&cfg, &req);
        lib_ok = lib_rc == AIAEC_OK;
        row = graph_io_find(ROWS, ROW_COUNT, cfg.sr, cfg.fft, n);
        row_ok = row != NULL && graph_io_expand(row, &gw) == GRAPH_IO_OK;
        memset(&gi, 0x5a, sizeof gi);
        info_rc = aiaec_get_graph_info(&cfg, &gi);
        accepted += lib_ok; rows_hit += row_ok;
        CHECK(row_ok == lib_ok, "sr %d fft %d N %d: graph row %d, get_mem_size rc %d", cfg.sr, cfg.fft, n, row_ok, lib_rc);
        if (row_ok) {
            CHECK(info_rc == AIAEC_OK && gi.frames == n && gi.model_id == AIAEC_TEST_MODEL_ID && gi.input_kind == INPUT_KIND &&
                  stream_test_same_wiring(&gi.ports, &gw),
                  "sr %d fft %d N %d: graph info rc %d is not the row", cfg.sr, cfg.fft, n, info_rc);
        } else {
            CHECK(info_rc == lib_rc && info_zeroed(&gi), "sr %d fft %d N %d: graph info rc %d, get_mem_size %d", cfg.sr,
                  cfg.fft, n, info_rc, lib_rc);
            no_row += lib_rc == AIAEC_ERR_NO_GRAPH;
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
                    CHECK(stream_check_work(&gw, &work) == STREAM_PORT_ERR_WORK,
                          "%s the boundary check must reject an empty BYPASS work", tag);
                    ++compared;
                    continue;
                }
                compare_work(tag, &gw, &work);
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
    CHECK(no_row > 0, "the sweep found no NO_GRAPH refusal");
    if (g_fail) return 1;
    printf("test_aiaec_graph_io[%s]: PASS (library-accepted configs %d, rows hit %d of %d, NO_GRAPH refusals %d, pre calls compared %d, frame_reset patterns %d)\n",
           IS_ALIGN ? "align_ulcnet" : "deepvqe_s", accepted, rows_hit, ROW_COUNT, no_row, compared, g_patterns);
    return 0;
}
