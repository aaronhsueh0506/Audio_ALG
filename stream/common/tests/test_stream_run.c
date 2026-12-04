/* stream_run.h: constants, struct layout and constness of the run contract (no model tables, no SDK). Each CHECK
 * counts one assertion; the exit status is non-zero on any failure. Built as C99 -Wpedantic; stream_run.h comes first
 * and twice, so it includes what it needs and its guard holds. */

#include "stream_run.h"
#include "stream_run.h"

#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include "graph_io.h"

static int g_fail, g_checks;
#define CHECK(c, ...) do { ++g_checks; if (!(c)) { ++g_fail; printf("FAIL (line %d): ", __LINE__); \
    printf(__VA_ARGS__); printf("\n"); } } while (0)

static void test_constants(void)
{
    const int not_started = STREAM_RUN_NOT_STARTED;
    static const int plausible[] = { 0, 1, -1, 7, -2, 2, 255, -100, 0x4E52, 0x4E54 };
    size_t i;

    CHECK(STREAM_WORK_BYPASS == 0 && STREAM_WORK_SUBMIT == 1, "action values %d / %d", (int)STREAM_WORK_BYPASS,
          (int)STREAM_WORK_SUBMIT);
    CHECK(STREAM_RUN_OK == 0 && STREAM_RUN_FAILED == -1, "status values %d / %d", (int)STREAM_RUN_OK,
          (int)STREAM_RUN_FAILED);
    CHECK(not_started == 0x4E53 && not_started > 0, "NOT_STARTED is the positive 0x4E53 (got %d)", not_started);
    for (i = 0; i < sizeof plausible / sizeof plausible[0]; ++i)
        CHECK(not_started != plausible[i], "NOT_STARTED collides with %d", plausible[i]);
    CHECK(not_started != GRAPH_IO_ERR_NULL && not_started != GRAPH_IO_ERR_ROW &&
          STREAM_RUN_FAILED != GRAPH_IO_ERR_NULL, "status values clear of GRAPH_IO_ERR_*");
    CHECK(STREAM_WORK_MAX_INPUTS == 5 && STREAM_WORK_MAX_OUTPUTS == 3, "work capacities %d / %d",
          STREAM_WORK_MAX_INPUTS, STREAM_WORK_MAX_OUTPUTS);
}

static void test_layout(void)
{
    StreamWork w;

    CHECK(offsetof(StreamTensorIn, data) == 0 && offsetof(StreamTensorOut, data) == 0, "data first");
    CHECK(offsetof(StreamTensorIn, elements) == offsetof(StreamTensorOut, elements), "elements offset differs");
    CHECK(offsetof(StreamTensorIn, w) == offsetof(StreamTensorOut, w) && offsetof(StreamTensorIn, h) == offsetof(StreamTensorOut, h) &&
          offsetof(StreamTensorIn, c) == offsetof(StreamTensorOut, c) && offsetof(StreamTensorIn, b) == offsetof(StreamTensorOut, b),
          "shape offsets differ");
    CHECK(offsetof(StreamTensorIn, elements) > offsetof(StreamTensorIn, data) &&
          offsetof(StreamTensorIn, w) > offsetof(StreamTensorIn, elements) &&
          offsetof(StreamTensorIn, h) == offsetof(StreamTensorIn, w) + sizeof(unsigned int) &&
          offsetof(StreamTensorIn, c) == offsetof(StreamTensorIn, h) + sizeof(unsigned int) &&
          offsetof(StreamTensorIn, b) == offsetof(StreamTensorIn, c) + sizeof(unsigned int),
          "member order is data, elements, w, h, c, b");
    CHECK(sizeof(StreamTensorIn) == sizeof(StreamTensorOut), "tensor sizes %zu / %zu", sizeof(StreamTensorIn),
          sizeof(StreamTensorOut));
    CHECK(offsetof(StreamWork, action) == 0 && offsetof(StreamWork, inputs) > offsetof(StreamWork, action) &&
          offsetof(StreamWork, input_count) >= offsetof(StreamWork, inputs) + STREAM_WORK_MAX_INPUTS * sizeof(StreamTensorIn) &&
          offsetof(StreamWork, outputs) > offsetof(StreamWork, input_count) &&
          offsetof(StreamWork, output_count) >= offsetof(StreamWork, outputs) + STREAM_WORK_MAX_OUTPUTS * sizeof(StreamTensorOut) &&
          offsetof(StreamWork, state_generation) > offsetof(StreamWork, output_count),
          "StreamWork member order");
    CHECK(sizeof(w.inputs) == STREAM_WORK_MAX_INPUTS * sizeof(StreamTensorIn) &&
          sizeof(w.outputs) == STREAM_WORK_MAX_OUTPUTS * sizeof(StreamTensorOut), "array lengths");
    CHECK(sizeof(StreamWork) - (offsetof(StreamWork, state_generation) + sizeof(unsigned int)) < sizeof(void *),
          "StreamWork has a member after state_generation (size %zu)", sizeof(StreamWork));
    printf("stream_run: sizeof StreamTensorIn %zu, StreamWork %zu\n", sizeof(StreamTensorIn), sizeof(StreamWork));

    memset(&w, 0, sizeof w);
    CHECK(w.action == STREAM_WORK_BYPASS && w.input_count == 0 && w.output_count == 0 && w.state_generation == 0u,
          "an all-zero work is an empty BYPASS block");

    /* the input view is read-only, the output view is written by the accelerator: a pointer to each member of exactly
     * this type compiles without a diagnostic only while the member has that type (-Werror in the Makefile) */
    {
        const float **in_data = &w.inputs[0].data;
        float **out_data = &w.outputs[0].data;
        size_t *in_elements = &w.inputs[0].elements, *out_elements = &w.outputs[0].elements;
        unsigned int *shape[] = { &w.inputs[0].w, &w.inputs[0].h, &w.inputs[0].c, &w.inputs[0].b,
                                  &w.outputs[0].w, &w.outputs[0].h, &w.outputs[0].c, &w.outputs[0].b,
                                  &w.state_generation };
        int *counts[] = { &w.input_count, &w.output_count };

        CHECK(in_data == &w.inputs[0].data && out_data == &w.outputs[0].data, "data members");
        CHECK(in_elements == &w.inputs[0].elements && out_elements == &w.outputs[0].elements, "elements members");
        CHECK(shape[0] == &w.inputs[0].w && counts[1] == &w.output_count, "shape, generation and count members");
    }
}

/* The members a stream user touches, at their last index, through the header alone (the C99 build is the check). */
static void test_member_use(void)
{
    static StreamWork w;
    static StreamWiring g;
    StreamMemReq req;
    const float in[1] = { 0.0f };
    float out[1] = { 0.0f };

    w.action = STREAM_WORK_SUBMIT;
    w.inputs[STREAM_WORK_MAX_INPUTS - 1].data = in;
    w.outputs[STREAM_WORK_MAX_OUTPUTS - 1].data = out;
    w.input_count = w.output_count = 1;
    w.state_generation = 0u;
    g.inputs[STREAM_MAX_IN_PORTS - 1].elements = 3u;
    g.outputs[0].peer = 7;
    req.bytes = 5u;
    req.alignment = 16u;
    CHECK(w.inputs[STREAM_WORK_MAX_INPUTS - 1].data == in && w.outputs[STREAM_WORK_MAX_OUTPUTS - 1].data == out &&
          w.input_count == 1 && w.output_count == 1, "work members");
    CHECK((unsigned long long)g.inputs[STREAM_MAX_IN_PORTS - 1].elements + (unsigned long long)g.outputs[0].peer +
          req.bytes + req.alignment == 31ull, "wiring and request members");
}

int main(void)
{
    test_constants();
    test_layout();
    test_member_use();
    if (g_fail) { printf("test_stream_run: %d of %d checks FAILED\n", g_fail, g_checks); return 1; }
    printf("test_stream_run: PASS (%d checks)\n", g_checks);
    return 0;
}
