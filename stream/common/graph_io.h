/* Graph table machinery of the AI products: one GraphIoRow per exported graph (the per-model tables are
 * graph_io_<model>.h), the row and grid lookups and the expansion to the StreamWiring a product reports. Header-only,
 * SDK-free; included by ainr.c / aiaec.c and their tests, not a customer header. */

#ifndef GRAPH_IO_H
#define GRAPH_IO_H

#include <stddef.h>
#include <string.h>

#include "stream_run.h"

/* Distinct from the STREAM_PORT_ERR_* codes and from each library's own codes. */
enum {
    GRAPH_IO_OK = 0,
    GRAPH_IO_ERR_NULL = -301,   /* NULL argument */
    GRAPH_IO_ERR_ROW = -303     /* row malformed */
};

/* One exported graph at (sample_rate, fft, frames per call): its input and output ports in graph order, shapes
 * [b, c, h, w] (lower rank: leading axes 1). The last state_count ports of each list are the states, in the same order
 * and shape at both ends. Unused entries are zero. */
typedef struct GraphIoRow {
    int          sample_rate, fft, frames;
    int          input_count, output_count, state_count;
    unsigned int input[STREAM_MAX_IN_PORTS][4];
    unsigned int output[STREAM_MAX_OUT_PORTS][4];
} GraphIoRow;

#define GRAPH_IO_ROW_COUNT(rows) ((int)(sizeof(rows) / sizeof((rows)[0])))

/* 1 when all four axes of a shape are nonzero. */
static inline int graph_io_shape_ok(const unsigned int s[4])
{
    return s[0] && s[1] && s[2] && s[3];
}

/* Port of shape s ([b, c, h, w]) with the given peer (-1 for a signal or a head). */
static inline StreamPortShape graph_io_port(const unsigned int s[4], int peer)
{
    StreamPortShape p;
    p.b = s[0]; p.c = s[1]; p.h = s[2]; p.w = s[3];
    p.elements = (size_t)s[0] * s[1] * s[2] * s[3];
    p.peer = peer;
    return p;
}

/* The row of (sample_rate, fft, frames) in rows[row_count], or NULL: a configuration without a row has no graph. */
static inline const GraphIoRow *graph_io_find(const GraphIoRow *rows, int row_count, int sample_rate, int fft,
                                              int frames)
{
    int i;
    for (i = 0; rows && i < row_count; ++i)
        if (rows[i].sample_rate == sample_rate && rows[i].fft == fft && rows[i].frames == frames) return &rows[i];
    return (const GraphIoRow *)0;
}

/* 1 when some row of rows[row_count] is at (sample_rate, fft), whatever its frames. */
static inline int graph_io_has_grid(const GraphIoRow *rows, int row_count, int sample_rate, int fft)
{
    int i;
    for (i = 0; rows && i < row_count; ++i)
        if (rows[i].sample_rate == sample_rate && rows[i].fft == fft) return 1;
    return 0;
}

/* A row to its StreamWiring, each state port naming its other end. OK, or ERR_NULL / ERR_ROW (signals outside
 * 1..STREAM_WORK_MAX_INPUTS, heads outside 1..STREAM_WORK_MAX_OUTPUTS, a list beyond its array, a zero axis, a state
 * whose two ends differ); *w is zeroed first and stays zero on failure. */
static inline int graph_io_expand(const GraphIoRow *row, StreamWiring *w)
{
    int i, k, signals, heads;

    if (!row || !w) return GRAPH_IO_ERR_NULL;
    memset(w, 0, sizeof *w);
    signals = row->input_count - row->state_count;
    heads = row->output_count - row->state_count;
    if (row->state_count < 0 || signals < 1 || signals > STREAM_WORK_MAX_INPUTS ||
        heads < 1 || heads > STREAM_WORK_MAX_OUTPUTS ||
        row->input_count > STREAM_MAX_IN_PORTS || row->output_count > STREAM_MAX_OUT_PORTS)
        return GRAPH_IO_ERR_ROW;
    for (i = 0; i < row->input_count; ++i)
        if (!graph_io_shape_ok(row->input[i])) return GRAPH_IO_ERR_ROW;
    for (i = 0; i < row->output_count; ++i)
        if (!graph_io_shape_ok(row->output[i])) return GRAPH_IO_ERR_ROW;
    for (k = 0; k < row->state_count; ++k)
        if (memcmp(row->input[signals + k], row->output[heads + k], sizeof row->input[0]) != 0)
            return GRAPH_IO_ERR_ROW;

    w->signal_in_count = signals;
    w->head_out_count = heads;
    w->input_count = row->input_count;
    w->output_count = row->output_count;
    for (i = 0; i < row->input_count; ++i)
        w->inputs[i] = graph_io_port(row->input[i], i < signals ? -1 : heads + (i - signals));
    for (i = 0; i < row->output_count; ++i)
        w->outputs[i] = graph_io_port(row->output[i], i < heads ? -1 : signals + (i - heads));
    return GRAPH_IO_OK;
}

#endif /* GRAPH_IO_H */
