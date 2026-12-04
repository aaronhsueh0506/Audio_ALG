/* Test helpers over a StreamWiring: a SUBMIT block shaped like its signals and heads, a fill of its heads, and port-by-port
 * equality. */

#ifndef STREAM_TEST_WORK_H
#define STREAM_TEST_WORK_H

#include <string.h>

#include "stream_run.h"

/* A SUBMIT block with w's signal and head shapes, inputs over in and outputs over out. */
static inline void stream_test_fill_work(const StreamWiring *w, const float *in, float *out, StreamWork *work)
{
    int i;
    memset(work, 0, sizeof *work);
    work->action = STREAM_WORK_SUBMIT;
    work->input_count = w->signal_in_count;
    work->output_count = w->head_out_count;
    for (i = 0; i < w->signal_in_count; ++i) {
        const StreamPortShape *p = &w->inputs[i];
        work->inputs[i].data = in; work->inputs[i].elements = p->elements;
        work->inputs[i].b = p->b; work->inputs[i].c = p->c; work->inputs[i].h = p->h; work->inputs[i].w = p->w;
    }
    for (i = 0; i < w->head_out_count; ++i) {
        const StreamPortShape *p = &w->outputs[i];
        work->outputs[i].data = out; work->outputs[i].elements = p->elements;
        work->outputs[i].b = p->b; work->outputs[i].c = p->c; work->outputs[i].h = p->h; work->outputs[i].w = p->w;
    }
}

/* Every head output of work filled with `other`, output 0 (the mask) with `mask`. */
static inline void stream_test_fill_heads(StreamWork *work, float mask, float other)
{
    int o;
    size_t k;
    for (o = 0; o < work->output_count; ++o)
        for (k = 0; k < work->outputs[o].elements; ++k) work->outputs[o].data[k] = o == 0 ? mask : other;
}

static inline int stream_test_same_port(const StreamPortShape *a, const StreamPortShape *b)
{
    return a->b == b->b && a->c == b->c && a->h == b->h && a->w == b->w && a->elements == b->elements &&
           a->peer == b->peer;
}

/* 1 when the counts and every port slot (with its peer), past the counts too, are equal. */
static inline int stream_test_same_wiring(const StreamWiring *a, const StreamWiring *b)
{
    int i;
    if (a->signal_in_count != b->signal_in_count || a->head_out_count != b->head_out_count ||
        a->input_count != b->input_count || a->output_count != b->output_count)
        return 0;
    for (i = 0; i < STREAM_MAX_IN_PORTS; ++i) if (!stream_test_same_port(&a->inputs[i], &b->inputs[i])) return 0;
    for (i = 0; i < STREAM_MAX_OUT_PORTS; ++i) if (!stream_test_same_port(&a->outputs[i], &b->outputs[i])) return 0;
    return 1;
}

#endif /* STREAM_TEST_WORK_H */
