/* graph_io.h over small synthetic rows spelled here (no model tables, no SDK): row expansion with the state peers,
 * row and grid lookup, and an expanded row accepted by stream_check's checks (exact device descriptors, a matching
 * work). Each CHECK counts one assertion; the exit status is non-zero on any failure. */

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "graph_io.h"
#include "stream_check.h"
#include "stream_test_work.h"

static int g_fail, g_checks;
#define CHECK(c, ...) do { ++g_checks; if (!(c)) { ++g_fail; printf("FAIL (line %d): ", __LINE__); \
    printf(__VA_ARGS__); printf("\n"); } } while (0)

static void put(unsigned int s[4], unsigned int b, unsigned int c, unsigned int h, unsigned int w)
{
    s[0] = b; s[1] = c; s[2] = h; s[3] = w;
}

/* ns signals [1, 1, i + 1, 2], nh heads [1, 1, i + 1, 3] and nk states [1, 1, k + 1, 4], each state written at both
 * ends; counts beyond the port arrays are kept but only the entries that fit are written. */
static GraphIoRow row_counts(int sr, int fft, int frames, int ns, int nh, int nk)
{
    GraphIoRow r;
    int i;

    memset(&r, 0, sizeof r);
    r.sample_rate = sr; r.fft = fft; r.frames = frames;
    r.input_count = ns + nk; r.output_count = nh + nk; r.state_count = nk;
    for (i = 0; i < ns && i < STREAM_MAX_IN_PORTS; ++i) put(r.input[i], 1, 1, (unsigned)i + 1, 2);
    for (i = 0; i < nh && i < STREAM_MAX_OUT_PORTS; ++i) put(r.output[i], 1, 1, (unsigned)i + 1, 3);
    for (i = 0; i < nk; ++i) {
        if (ns + i < STREAM_MAX_IN_PORTS) put(r.input[ns + i], 1, 1, (unsigned)i + 1, 4);
        if (nh + i < STREAM_MAX_OUT_PORTS) put(r.output[nh + i], 1, 1, (unsigned)i + 1, 4);
    }
    return r;
}

/* A: 2 signals, 3 heads, 3 states, every axis distinct so a swap or a mix-up is visible; the counts differ
 * (2 vs 3) so a signal-first and a head-first base cannot be confused. */
static GraphIoRow row_a(void)
{
    GraphIoRow r;
    memset(&r, 0, sizeof r);
    r.sample_rate = 16000; r.fft = 256; r.frames = 1;
    r.input_count = 5; r.output_count = 6; r.state_count = 3;
    put(r.input[0], 2, 3, 4, 5); put(r.input[1], 1, 1, 1, 9);
    put(r.output[0], 1, 2, 3, 4); put(r.output[1], 1, 1, 1, 6); put(r.output[2], 1, 1, 2, 7);
    put(r.input[2], 1, 2, 3, 5); put(r.input[3], 1, 1, 4, 6); put(r.input[4], 1, 3, 1, 2);
    put(r.output[3], 1, 2, 3, 5); put(r.output[4], 1, 1, 4, 6); put(r.output[5], 1, 3, 1, 2);
    return r;
}

/* B: 3 signals, 1 head, 1 state. */
static GraphIoRow row_b(void)
{
    GraphIoRow r;
    memset(&r, 0, sizeof r);
    r.sample_rate = 48000; r.fft = 1024; r.frames = 8;
    r.input_count = 4; r.output_count = 2; r.state_count = 1;
    put(r.input[0], 1, 1, 8, 33); put(r.input[1], 1, 2, 8, 3); put(r.input[2], 1, 1, 1, 8);
    put(r.output[0], 1, 1, 8, 17);
    put(r.input[3], 1, 1, 5, 2); put(r.output[1], 1, 1, 5, 2);
    return r;
}

/* C: no state at all. */
static GraphIoRow row_c(void)
{
    return row_counts(16000, 512, 1, 1, 1, 0);
}

/* D: the work limits, 5 signals, 3 heads, 12 states. */
static GraphIoRow row_d(void)
{
    return row_counts(16000, 256, 8, STREAM_WORK_MAX_INPUTS, STREAM_WORK_MAX_OUTPUTS, 12);
}

static int same_shape(const StreamPortShape *a, const StreamPortShape *b)
{
    return a->b == b->b && a->c == b->c && a->h == b->h && a->w == b->w && a->elements == b->elements;
}

static int is_zeroed(const StreamWiring *w)
{
    StreamWiring z;
    memset(&z, 0, sizeof z);
    return memcmp(w, &z, sizeof z) == 0;
}

/* Pinned, and clear of the -1xx port codes and the -2xx front codes. */
static void test_error_codes(void)
{
    CHECK(GRAPH_IO_ERR_NULL == -301 && GRAPH_IO_ERR_ROW == -303, "GRAPH_IO_ERR_* values");
    CHECK(GRAPH_IO_OK == 0, "GRAPH_IO_OK is 0");
    CHECK(GRAPH_IO_ERR_NULL < STREAM_PORT_ERR_WORK && GRAPH_IO_ERR_NULL < -299, "below the -1xx and -2xx ranges");
}

static void test_expand(void)
{
    GraphIoRow ra = row_a(), rb = row_b(), rc_ = row_c(), rd = row_d(), r;
    StreamWiring w;
    int k, i;

    CHECK(graph_io_expand(&ra, &w) == GRAPH_IO_OK, "row A expands");
    CHECK(w.signal_in_count == 2 && w.head_out_count == 3 && w.input_count == 5 && w.output_count == 6,
          "row A counts %d/%d/%d/%d", w.signal_in_count, w.head_out_count, w.input_count, w.output_count);
    for (i = 0; i < ra.input_count; ++i) {
        StreamPortShape want = graph_io_port(ra.input[i], -1);
        CHECK(same_shape(&w.inputs[i], &want), "input %d in order", i);
    }
    for (i = 0; i < ra.output_count; ++i) {
        StreamPortShape want = graph_io_port(ra.output[i], -1);
        CHECK(same_shape(&w.outputs[i], &want), "output %d in order", i);
    }
    for (i = 0; i < 2; ++i) CHECK(w.inputs[i].peer == -1, "signal %d has no peer", i);
    for (i = 0; i < 3; ++i) CHECK(w.outputs[i].peer == -1, "head %d has no peer", i);
    for (k = 0; k < ra.state_count; ++k) {
        CHECK(w.inputs[2 + k].peer == 3 + k && w.outputs[3 + k].peer == 2 + k, "state %d ends name each other", k);
        CHECK(same_shape(&w.inputs[2 + k], &w.outputs[3 + k]), "state %d mirrored", k);
    }
    CHECK(w.inputs[0].elements == 120 && w.inputs[1].elements == 9 && w.outputs[2].elements == 14 &&
          w.inputs[2].elements == 30, "element counts");

    CHECK(graph_io_expand(&rb, &w) == GRAPH_IO_OK && w.signal_in_count == 3 && w.head_out_count == 1 &&
          w.input_count == 4 && w.output_count == 2 && same_shape(&w.inputs[3], &w.outputs[1]) &&
          w.inputs[3].h == 5 && w.inputs[3].w == 2 && w.inputs[3].peer == 1 && w.outputs[1].peer == 3, "row B");
    CHECK(graph_io_expand(&rc_, &w) == GRAPH_IO_OK && w.input_count == 1 && w.output_count == 1 &&
          w.inputs[0].peer == -1 && w.outputs[0].peer == -1, "row C without state");
    CHECK(graph_io_expand(&rd, &w) == GRAPH_IO_OK && w.input_count == 17 && w.output_count == 15 &&
          same_shape(&w.inputs[5 + 11], &w.outputs[3 + 11]) && w.inputs[16].h == 12 &&
          w.inputs[16].peer == 14 && w.outputs[14].peer == 16, "row D at the work limits");

    /* failure zeroes the wiring, whatever it held */
    memset(&w, 0x5a, sizeof w);
    r = ra; r.input[1][2] = 0;
    CHECK(graph_io_expand(&r, &w) == GRAPH_IO_ERR_ROW && is_zeroed(&w), "zero signal axis: ERR_ROW, wiring zeroed");

    /* a zero in any of the four axes of any used entry */
    for (i = 0; i < 4; ++i) {
        r = ra; r.input[0][i] = 0;
        CHECK(graph_io_expand(&r, &w) == GRAPH_IO_ERR_ROW && is_zeroed(&w), "signal axis %d zero", i);
        r = ra; r.output[2][i] = 0;
        CHECK(graph_io_expand(&r, &w) == GRAPH_IO_ERR_ROW && is_zeroed(&w), "head axis %d zero", i);
        r = ra; r.input[4][i] = 0; r.output[5][i] = 0;
        CHECK(graph_io_expand(&r, &w) == GRAPH_IO_ERR_ROW && is_zeroed(&w), "last state axis %d zero", i);
    }
    /* entries past the counts are not read */
    r = ra; r.input_count = 4; r.output_count = 5; r.state_count = 2; r.input[4][0] = 0; r.output[5][0] = 0;
    CHECK(graph_io_expand(&r, &w) == GRAPH_IO_OK && w.input_count == 4, "unused state entries ignored");

    /* the two ends of a state must agree */
    for (i = 0; i < 4; ++i) {
        r = ra; r.output[4][i] += 1u;
        CHECK(graph_io_expand(&r, &w) == GRAPH_IO_ERR_ROW && is_zeroed(&w), "state 1 output axis %d differs", i);
        r = ra; r.input[2][i] += 1u;
        CHECK(graph_io_expand(&r, &w) == GRAPH_IO_ERR_ROW && is_zeroed(&w), "state 0 input axis %d differs", i);
    }
    r = ra; put(r.output[3], 1, 1, 4, 6); put(r.output[4], 1, 2, 3, 5);
    CHECK(graph_io_expand(&r, &w) == GRAPH_IO_ERR_ROW, "states in another order at the outputs");

    /* count limits */
    r = row_counts(16000, 256, 1, STREAM_WORK_MAX_INPUTS + 1, 1, 0);
    CHECK(graph_io_expand(&r, &w) == GRAPH_IO_ERR_ROW && is_zeroed(&w), "6 signals");
    r = row_counts(16000, 256, 1, 0, 1, 2);
    CHECK(graph_io_expand(&r, &w) == GRAPH_IO_ERR_ROW, "0 signals");
    r = row_counts(16000, 256, 1, 1, STREAM_WORK_MAX_OUTPUTS + 1, 0);
    CHECK(graph_io_expand(&r, &w) == GRAPH_IO_ERR_ROW, "4 heads");
    r = row_counts(16000, 256, 1, 1, 0, 2);
    CHECK(graph_io_expand(&r, &w) == GRAPH_IO_ERR_ROW, "0 heads");
    r = ra; r.state_count = -1;
    CHECK(graph_io_expand(&r, &w) == GRAPH_IO_ERR_ROW, "negative states");
    r = row_counts(16000, 256, 1, 1, 1, 16);
    CHECK(graph_io_expand(&r, &w) == GRAPH_IO_OK && w.input_count == 17 && w.output_count == 17,
          "1 + 16 states fills 17 ports");
    r = row_counts(16000, 256, 1, 5, 3, 14);   /* 19 inputs */
    CHECK(graph_io_expand(&r, &w) == GRAPH_IO_ERR_ROW, "inputs past STREAM_MAX_IN_PORTS");
    r = row_counts(16000, 256, 1, 5, 3, 13);   /* 18 inputs, 16 outputs */
    CHECK(graph_io_expand(&r, &w) == GRAPH_IO_OK && w.input_count == STREAM_MAX_IN_PORTS,
          "exactly STREAM_MAX_IN_PORTS inputs");
    r = row_counts(16000, 256, 1, 1, 3, 15);   /* 18 outputs */
    CHECK(graph_io_expand(&r, &w) == GRAPH_IO_ERR_ROW, "outputs past STREAM_MAX_OUT_PORTS");
    r = row_counts(16000, 256, 1, 1, 3, 14);   /* 17 outputs */
    CHECK(graph_io_expand(&r, &w) == GRAPH_IO_OK && w.output_count == STREAM_MAX_OUT_PORTS,
          "exactly STREAM_MAX_OUT_PORTS outputs");

    CHECK(graph_io_expand(NULL, &w) == GRAPH_IO_ERR_NULL && graph_io_expand(&ra, NULL) == GRAPH_IO_ERR_NULL,
          "expand NULL");
    memset(&r, 0, sizeof r);
    CHECK(graph_io_expand(&r, &w) == GRAPH_IO_ERR_ROW, "all-zero row");
}

static void test_find(void)
{
    GraphIoRow rows[4];

    rows[0] = row_a(); rows[1] = row_b(); rows[2] = row_c(); rows[3] = row_d();

    CHECK(graph_io_find(rows, 4, 16000, 256, 1) == &rows[0], "find A");
    CHECK(graph_io_find(rows, 4, 48000, 1024, 8) == &rows[1], "find B");
    CHECK(graph_io_find(rows, 4, 16000, 512, 1) == &rows[2], "find C");
    CHECK(graph_io_find(rows, 4, 16000, 256, 8) == &rows[3], "find D (same rate and fft as A, other N)");

    /* each key field alone misses */
    CHECK(!graph_io_find(rows, 4, 48000, 256, 1), "wrong sample rate");
    CHECK(!graph_io_find(rows, 4, 16000, 1024, 1), "wrong fft");
    CHECK(!graph_io_find(rows, 4, 16000, 256, 2), "wrong N");
    CHECK(!graph_io_find(rows, 4, 16000, 256, 0), "N = 0 (bad hop_in) is never derived");
    CHECK(!graph_io_find(rows, 4, 48000, 1024, 1), "B only at N = 8");
    CHECK(!graph_io_find(rows, 0, 16000, 256, 1), "empty table");
    CHECK(!graph_io_find(rows, -1, 16000, 256, 1), "negative count");
    CHECK(!graph_io_find(rows, 1, 48000, 1024, 8), "rows past row_count are not searched");
    CHECK(!graph_io_find(NULL, 4, 16000, 256, 1), "find NULL");
}

static void test_has_grid(void)
{
    GraphIoRow rows[4];

    rows[0] = row_a(); rows[1] = row_b(); rows[2] = row_c(); rows[3] = row_d();

    CHECK(graph_io_has_grid(rows, 4, 16000, 256), "grid of A");
    CHECK(graph_io_has_grid(rows, 4, 48000, 1024), "grid of B");
    CHECK(graph_io_has_grid(rows, 4, 16000, 512), "grid of C");
    CHECK(graph_io_has_grid(rows, 1, 16000, 256), "first row alone");

    /* each key field alone misses; N is not a key */
    CHECK(!graph_io_has_grid(rows, 4, 48000, 256), "wrong sample rate");
    CHECK(!graph_io_has_grid(rows, 4, 16000, 1024), "wrong fft");
    CHECK(!graph_io_has_grid(rows, 4, 48000, 512), "both fields from different rows");
    CHECK(!graph_io_has_grid(rows, 1, 48000, 1024), "rows past row_count are not searched");
    CHECK(!graph_io_has_grid(rows, 0, 16000, 256), "empty table");
    CHECK(!graph_io_has_grid(rows, -1, 16000, 256), "negative count");
    CHECK(!graph_io_has_grid(NULL, 4, 16000, 256), "has_grid NULL");
}

/* Device descriptors that describe a shape list exactly: float32, contiguous, capacity = tensor. */
static void descs_of(const StreamPortShape *p, int n, StreamDeviceDesc *d)
{
    int i;
    memset(d, 0, sizeof(*d) * (size_t)n);
    for (i = 0; i < n; ++i) {
        d[i].w = p[i].w; d[i].h = p[i].h; d[i].c = p[i].c; d[i].b = p[i].b;
        d[i].elem_bits = 32; d[i].is_float = 1;
        d[i].line_ofs = (uint64_t)p[i].w * 4u;
        d[i].channel_ofs = d[i].line_ofs * p[i].h;
        d[i].batch_ofs = d[i].channel_ofs * p[i].c;
        d[i].capacity_bytes = (uint64_t)p[i].elements * 4u;
    }
}

/* Every synthetic row, expanded, is a wiring stream_check accepts: its exact ports pass stream_check_ports() and a work
 * of its signals and heads passes stream_check_work(). */
static void test_checker_accepts(void)
{
    static float buf[1];
    GraphIoRow rows[4];
    StreamDeviceDesc din[STREAM_MAX_IN_PORTS], dout[STREAM_MAX_OUT_PORTS];
    char msg[160];
    int r;

    rows[0] = row_a(); rows[1] = row_b(); rows[2] = row_c(); rows[3] = row_d();
    for (r = 0; r < 4; ++r) {
        StreamWiring w;
        StreamWork work;
        CHECK(graph_io_expand(&rows[r], &w) == GRAPH_IO_OK, "row %d expands", r);
        descs_of(w.inputs, w.input_count, din);
        descs_of(w.outputs, w.output_count, dout);
        CHECK(stream_check_ports(&w, din, w.input_count, dout, w.output_count, msg, sizeof msg) == STREAM_PORT_OK,
              "row %d: exact ports: %s", r, msg);
        stream_test_fill_work(&w, buf, buf, &work);
        CHECK(stream_check_work(&w, &work) == STREAM_PORT_OK, "row %d: matching work", r);
    }
}

int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    test_error_codes();
    test_expand();
    test_find();
    test_has_grid();
    test_checker_accepts();
    printf("test_graph_io: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
