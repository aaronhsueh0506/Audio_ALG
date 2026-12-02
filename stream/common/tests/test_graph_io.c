/* graph_io.h over small synthetic rows spelled here (no model tables, no SDK): row expansion with the state peers,
 * row lookup, and an expanded row accepted by stream_check's checks (exact device descriptors, a matching work). Each
 * CHECK counts one assertion; the exit status is non-zero on any failure. */

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "graph_io.h"
#include "stream_check.h"
#include "stream_test_work.h"

static int g_fail, g_checks;
#define CHECK(c, ...) do { ++g_checks; if (!(c)) { ++g_fail; printf("FAIL (line %d): ", __LINE__); \
    printf(__VA_ARGS__); printf("\n"); } } while (0)

enum { M_A = 1, M_B = 2, M_C = 3, M_D = 4 };

/* A: 2 signals, 3 heads, 3 states, every axis distinct so a swap or a mix-up is visible; the counts differ
 * (2 vs 3) so a signal-first and a head-first base cannot be confused. */
static GraphIoRow row_a(void)
{
    GraphIoRow r;
    memset(&r, 0, sizeof r);
    r.file = "a_16k_fft256_n1.bin"; r.model = M_A; r.sample_rate = 16000; r.fft = 256; r.n = 1; r.layout_version = 11;
    r.signal_count = 2; r.head_count = 3; r.state_count = 3;
    r.signal[0][0] = 2; r.signal[0][1] = 3; r.signal[0][2] = 4; r.signal[0][3] = 5;
    r.signal[1][0] = 1; r.signal[1][1] = 1; r.signal[1][2] = 1; r.signal[1][3] = 9;
    r.head[0][0] = 1; r.head[0][1] = 2; r.head[0][2] = 3; r.head[0][3] = 4;
    r.head[1][0] = 1; r.head[1][1] = 1; r.head[1][2] = 1; r.head[1][3] = 6;
    r.head[2][0] = 1; r.head[2][1] = 1; r.head[2][2] = 2; r.head[2][3] = 7;
    r.state[0][0] = 1; r.state[0][1] = 2; r.state[0][2] = 3; r.state[0][3] = 5;
    r.state[1][0] = 1; r.state[1][1] = 1; r.state[1][2] = 4; r.state[1][3] = 6;
    r.state[2][0] = 1; r.state[2][1] = 3; r.state[2][2] = 1; r.state[2][3] = 2;
    return r;
}

/* B: 3 signals, 1 head, 1 state. */
static GraphIoRow row_b(void)
{
    GraphIoRow r;
    memset(&r, 0, sizeof r);
    r.file = "b_48k_fft1024_n8.bin"; r.model = M_B; r.sample_rate = 48000; r.fft = 1024; r.n = 8; r.layout_version = 12;
    r.signal_count = 3; r.head_count = 1; r.state_count = 1;
    r.signal[0][0] = 1; r.signal[0][1] = 1; r.signal[0][2] = 8; r.signal[0][3] = 33;
    r.signal[1][0] = 1; r.signal[1][1] = 2; r.signal[1][2] = 8; r.signal[1][3] = 3;
    r.signal[2][0] = 1; r.signal[2][1] = 1; r.signal[2][2] = 1; r.signal[2][3] = 8;
    r.head[0][0] = 1; r.head[0][1] = 1; r.head[0][2] = 8; r.head[0][3] = 17;
    r.state[0][0] = 1; r.state[0][1] = 1; r.state[0][2] = 5; r.state[0][3] = 2;
    return r;
}

/* C: no state at all. */
static GraphIoRow row_c(void)
{
    GraphIoRow r;
    memset(&r, 0, sizeof r);
    r.file = "c_16k_fft512_n1.bin"; r.model = M_C; r.sample_rate = 16000; r.fft = 512; r.n = 1; r.layout_version = 13;
    r.signal_count = 1; r.head_count = 1; r.state_count = 0;
    r.signal[0][0] = 1; r.signal[0][1] = 2; r.signal[0][2] = 3; r.signal[0][3] = 4;
    r.head[0][0] = 1; r.head[0][1] = 2; r.head[0][2] = 3; r.head[0][3] = 4;
    return r;
}

/* D: the table limits, 5 signals, 3 heads, 12 states. */
static GraphIoRow row_d(void)
{
    GraphIoRow r;
    int i;
    memset(&r, 0, sizeof r);
    r.file = "d_16k_fft256_n8.bin"; r.model = M_D; r.sample_rate = 16000; r.fft = 256; r.n = 8; r.layout_version = 14;
    r.signal_count = GRAPH_IO_MAX_SIGNALS; r.head_count = GRAPH_IO_MAX_HEADS; r.state_count = 12;
    for (i = 0; i < r.signal_count; ++i) { r.signal[i][0] = 1; r.signal[i][1] = 1; r.signal[i][2] = (unsigned)i + 1; r.signal[i][3] = 2; }
    for (i = 0; i < r.head_count; ++i) { r.head[i][0] = 1; r.head[i][1] = 1; r.head[i][2] = (unsigned)i + 1; r.head[i][3] = 3; }
    for (i = 0; i < r.state_count; ++i) { r.state[i][0] = 1; r.state[i][1] = 1; r.state[i][2] = (unsigned)i + 1; r.state[i][3] = 4; }
    return r;
}

static int same_shape(const StreamPortShape *a, const StreamPortShape *b)
{
    return a->b == b->b && a->c == b->c && a->h == b->h && a->w == b->w && a->elements == b->elements;
}

static int is_zeroed(const GraphIoConfig *c)
{
    GraphIoConfig z;
    memset(&z, 0, sizeof z);
    return memcmp(c, &z, sizeof z) == 0;
}

/* Pinned, and clear of the -1xx port codes and the -2xx front codes. */
static void test_error_codes(void)
{
    CHECK(GRAPH_IO_ERR_NULL == -301 && GRAPH_IO_ERR_NO_ROW == -302 && GRAPH_IO_ERR_ROW == -303 &&
          GRAPH_IO_ERR_INDEX == -306, "GRAPH_IO_ERR_* values");
    CHECK(GRAPH_IO_OK == 0, "GRAPH_IO_OK is 0");
    CHECK(GRAPH_IO_ERR_NULL < STREAM_PORT_ERR_WORK && GRAPH_IO_ERR_INDEX < -299, "below the -1xx and -2xx ranges");
}

static void test_expand(void)
{
    GraphIoRow ra = row_a(), rb = row_b(), rc_ = row_c(), rd = row_d(), r;
    GraphIoConfig c;
    const StreamWiring *w = &c.wiring;
    int k, i;

    CHECK(graph_io_expand(&ra, &c) == GRAPH_IO_OK, "row A expands");
    CHECK(c.model == M_A && c.sample_rate == 16000 && c.fft == 256 && c.n == 1 && c.layout_version == 11,
          "row A configuration copied");
    CHECK(w->signal_in_count == 2 && w->head_out_count == 3 && w->input_count == 5 && w->output_count == 6,
          "row A counts %d/%d/%d/%d", w->signal_in_count, w->head_out_count, w->input_count, w->output_count);
    for (i = 0; i < ra.signal_count; ++i) {
        StreamPortShape want = graph_io_port(ra.signal[i], -1);
        CHECK(same_shape(&w->inputs[i], &want) && w->inputs[i].peer == -1, "signal %d is input %d, no peer", i, i);
    }
    for (i = 0; i < ra.head_count; ++i) {
        StreamPortShape want = graph_io_port(ra.head[i], -1);
        CHECK(same_shape(&w->outputs[i], &want) && w->outputs[i].peer == -1, "head %d is output %d, no peer", i, i);
    }
    for (k = 0; k < ra.state_count; ++k) {
        StreamPortShape want = graph_io_port(ra.state[k], -1);
        CHECK(same_shape(&w->inputs[ra.signal_count + k], &want), "state %d input at signal_count + k", k);
        CHECK(w->inputs[ra.signal_count + k].peer == ra.head_count + k &&
              w->outputs[ra.head_count + k].peer == ra.signal_count + k, "state %d ends name each other", k);
        CHECK(same_shape(&w->outputs[ra.head_count + k], &want), "state %d output at head_count + k, same shape", k);
        CHECK(same_shape(&w->inputs[ra.signal_count + k], &w->outputs[ra.head_count + k]), "state %d mirrored", k);
    }
    CHECK(w->inputs[0].elements == 120 && w->inputs[1].elements == 9 && w->outputs[2].elements == 14 &&
          w->inputs[2].elements == 30, "element counts");

    CHECK(graph_io_expand(&rb, &c) == GRAPH_IO_OK && w->signal_in_count == 3 && w->head_out_count == 1 &&
          w->input_count == 4 && w->output_count == 2 && same_shape(&w->inputs[3], &w->outputs[1]) &&
          w->inputs[3].h == 5 && w->inputs[3].w == 2, "row B");
    CHECK(graph_io_expand(&rc_, &c) == GRAPH_IO_OK && w->input_count == 1 && w->output_count == 1 &&
          w->inputs[0].peer == -1 && w->outputs[0].peer == -1, "row C without state");
    CHECK(graph_io_expand(&rd, &c) == GRAPH_IO_OK && w->input_count == 17 && w->output_count == 15 &&
          same_shape(&w->inputs[5 + 11], &w->outputs[3 + 11]) && w->inputs[16].h == 12 &&
          w->inputs[16].peer == 14 && w->outputs[14].peer == 16, "row D at the table limits");

    /* failure zeroes cfg, whatever it held */
    memset(&c, 0x5a, sizeof c);
    r = ra; r.signal[1][2] = 0;
    CHECK(graph_io_expand(&r, &c) == GRAPH_IO_ERR_ROW && is_zeroed(&c), "zero signal axis: ERR_ROW, cfg zeroed");

    /* a zero in any of the four axes of any used entry */
    for (i = 0; i < 4; ++i) {
        r = ra; r.signal[0][i] = 0;
        CHECK(graph_io_expand(&r, &c) == GRAPH_IO_ERR_ROW && is_zeroed(&c), "signal axis %d zero", i);
        r = ra; r.head[2][i] = 0;
        CHECK(graph_io_expand(&r, &c) == GRAPH_IO_ERR_ROW && is_zeroed(&c), "head axis %d zero", i);
        r = ra; r.state[2][i] = 0;
        CHECK(graph_io_expand(&r, &c) == GRAPH_IO_ERR_ROW && is_zeroed(&c), "last state axis %d zero", i);
    }
    /* entries past the counts are not read */
    r = ra; r.state_count = 2; r.state[2][0] = 0;
    CHECK(graph_io_expand(&r, &c) == GRAPH_IO_OK && c.wiring.input_count == 4, "unused state entry ignored");
    r = ra; r.signal_count = 1; r.signal[1][0] = 0;
    CHECK(graph_io_expand(&r, &c) == GRAPH_IO_OK && c.wiring.input_count == 4, "unused signal entry ignored");
    r = ra; r.head_count = 1; r.head[2][0] = 0;
    CHECK(graph_io_expand(&r, &c) == GRAPH_IO_OK && c.wiring.output_count == 4, "unused head entry ignored");

    /* count limits */
    r = rd; r.signal_count = GRAPH_IO_MAX_SIGNALS + 1;
    CHECK(graph_io_expand(&r, &c) == GRAPH_IO_ERR_ROW && is_zeroed(&c), "6 signals");
    r = rd; r.signal_count = 0;
    CHECK(graph_io_expand(&r, &c) == GRAPH_IO_ERR_ROW, "0 signals");
    r = rd; r.head_count = GRAPH_IO_MAX_HEADS + 1;
    CHECK(graph_io_expand(&r, &c) == GRAPH_IO_ERR_ROW, "4 heads");
    r = rd; r.head_count = 0;
    CHECK(graph_io_expand(&r, &c) == GRAPH_IO_ERR_ROW, "0 heads");
    r = rd; r.state_count = -1;
    CHECK(graph_io_expand(&r, &c) == GRAPH_IO_ERR_ROW, "negative states");
    r = row_c(); r.state_count = GRAPH_IO_MAX_STATES;
    for (i = 0; i < r.state_count; ++i) { r.state[i][0] = r.state[i][1] = r.state[i][2] = 1; r.state[i][3] = 2; }
    CHECK(graph_io_expand(&r, &c) == GRAPH_IO_OK && c.wiring.input_count == 17 && c.wiring.output_count == 17,
          "1 + 16 states fills 17 ports");
    r.state_count = GRAPH_IO_MAX_STATES + 1;
    CHECK(graph_io_expand(&r, &c) == GRAPH_IO_ERR_ROW, "17 states");
    r = rd; for (i = 12; i < GRAPH_IO_MAX_STATES; ++i) { r.state[i][0] = r.state[i][1] = r.state[i][2] = 1; r.state[i][3] = 2; }
    r.signal_count = 5; r.state_count = 14;       /* 19 inputs */
    CHECK(graph_io_expand(&r, &c) == GRAPH_IO_ERR_ROW, "inputs past STREAM_MAX_IN_PORTS");
    r = rd; for (i = 12; i < GRAPH_IO_MAX_STATES; ++i) { r.state[i][0] = r.state[i][1] = r.state[i][2] = 1; r.state[i][3] = 2; }
    r.signal_count = 5; r.state_count = 13;       /* 18 inputs, 16 outputs */
    CHECK(graph_io_expand(&r, &c) == GRAPH_IO_OK && c.wiring.input_count == STREAM_MAX_IN_PORTS,
          "exactly STREAM_MAX_IN_PORTS inputs");
    r = rd; for (i = 12; i < GRAPH_IO_MAX_STATES; ++i) { r.state[i][0] = r.state[i][1] = r.state[i][2] = 1; r.state[i][3] = 2; }
    r.signal_count = 1; r.head_count = 3; r.state_count = 15;   /* 18 outputs */
    CHECK(graph_io_expand(&r, &c) == GRAPH_IO_ERR_ROW, "outputs past STREAM_MAX_OUT_PORTS");
    r.state_count = 14;   /* 17 outputs */
    CHECK(graph_io_expand(&r, &c) == GRAPH_IO_OK && c.wiring.output_count == STREAM_MAX_OUT_PORTS,
          "exactly STREAM_MAX_OUT_PORTS outputs");

    CHECK(graph_io_expand(NULL, &c) == GRAPH_IO_ERR_NULL && graph_io_expand(&ra, NULL) == GRAPH_IO_ERR_NULL,
          "expand NULL");
    r = ra; r.file = NULL;
    CHECK(graph_io_expand(&r, &c) == GRAPH_IO_ERR_ROW && is_zeroed(&c), "NULL file: ERR_ROW, cfg zeroed");
    r = ra; r.file = "";
    CHECK(graph_io_expand(&r, &c) == GRAPH_IO_ERR_ROW && is_zeroed(&c), "empty file: ERR_ROW, cfg zeroed");
    r = ra;
    CHECK(graph_io_expand(&r, &c) == GRAPH_IO_OK && strcmp(c.file, "a_16k_fft256_n1.bin") == 0, "a named row keeps its file");
    memset(&r, 0, sizeof r);
    CHECK(graph_io_expand(&r, &c) == GRAPH_IO_ERR_ROW, "all-zero row");
}

static void test_find_row(void)
{
    GraphIoRow rows[4];
    GraphIoConfig c;
    GraphIoRow bad;

    rows[0] = row_a(); rows[1] = row_b(); rows[2] = row_c(); rows[3] = row_d();

    CHECK(graph_io_find_row(rows, 4, M_A, 16000, 256, 1, &c) == GRAPH_IO_OK && c.model == M_A &&
          c.layout_version == 11 && c.wiring.input_count == 5, "find A");
    CHECK(graph_io_find_row(rows, 4, M_B, 48000, 1024, 8, &c) == GRAPH_IO_OK && c.layout_version == 12 &&
          c.wiring.input_count == 4, "find B");
    CHECK(graph_io_find_row(rows, 4, M_C, 16000, 512, 1, &c) == GRAPH_IO_OK && c.layout_version == 13, "find C");
    CHECK(graph_io_find_row(rows, 4, M_D, 16000, 256, 8, &c) == GRAPH_IO_OK && c.layout_version == 14 &&
          c.wiring.input_count == 17, "find D (same rate and fft as A, other model and N)");

    /* each key field alone refuses, and cfg is zeroed */
#define NO_ROW(m, s, f, n_, what) do { memset(&c, 0x5a, sizeof c); \
    CHECK(graph_io_find_row(rows, 4, (m), (s), (f), (n_), &c) == GRAPH_IO_ERR_NO_ROW && is_zeroed(&c), what); } while (0)
    NO_ROW(M_A + 10, 16000, 256, 1, "wrong model");
    NO_ROW(M_A, 48000, 256, 1, "wrong sample rate");
    NO_ROW(M_A, 16000, 512, 1, "wrong fft");
    NO_ROW(M_A, 16000, 256, 2, "wrong N");
    NO_ROW(M_A, 16000, 256, 0, "N = 0 (bad hop_in) is never derived");
    NO_ROW(M_B, 48000, 1024, 1, "B only at N = 8");
    NO_ROW(M_D, 16000, 256, 1, "D only at N = 8");
#undef NO_ROW
    CHECK(graph_io_find_row(rows, 0, M_A, 16000, 256, 1, &c) == GRAPH_IO_ERR_NO_ROW && is_zeroed(&c), "empty table");
    CHECK(graph_io_find_row(rows, -1, M_A, 16000, 256, 1, &c) == GRAPH_IO_ERR_NO_ROW, "negative count");
    CHECK(graph_io_find_row(rows, 1, M_B, 48000, 1024, 8, &c) == GRAPH_IO_ERR_NO_ROW,
          "rows past row_count are not searched");

    CHECK(graph_io_find_row(NULL, 4, M_A, 16000, 256, 1, &c) == GRAPH_IO_ERR_NULL &&
          graph_io_find_row(rows, 4, M_A, 16000, 256, 1, NULL) == GRAPH_IO_ERR_NULL, "find NULL");

    bad = row_a(); bad.head[0][2] = 0;
    CHECK(graph_io_find_row(&bad, 1, M_A, 16000, 256, 1, &c) == GRAPH_IO_ERR_ROW && is_zeroed(&c),
          "a matched but malformed row is ERR_ROW, cfg zeroed");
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
        GraphIoConfig c;
        StreamWork work;
        const StreamWiring *w = &c.wiring;
        CHECK(graph_io_expand(&rows[r], &c) == GRAPH_IO_OK, "row %d expands", r);
        descs_of(w->inputs, w->input_count, din);
        descs_of(w->outputs, w->output_count, dout);
        CHECK(stream_check_ports(w, din, w->input_count, dout, w->output_count, msg, sizeof msg) == STREAM_PORT_OK,
              "row %d: exact ports: %s", r, msg);
        stream_test_fill_work(w, buf, buf, &work);
        CHECK(stream_check_work(w, &work) == STREAM_PORT_OK, "row %d: matching work", r);
    }
}

int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    test_error_codes();
    test_expand();
    test_find_row();
    test_checker_accepts();
    printf("test_graph_io: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
