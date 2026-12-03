/* Graph table machinery of the AI products: one GraphIoRow per exported graph (the per-model tables are
 * graph_io_<model>.h), its expansion to the StreamWiring a product reports and the row lookup. Header-only,
 * SDK-free; included by ainr.c / aiaec.c and their tests, not a customer header. */

#ifndef GRAPH_IO_H
#define GRAPH_IO_H

#include <stddef.h>
#include <string.h>

#include "stream_run.h"

#define GRAPH_IO_MAX_SIGNALS 5
#define GRAPH_IO_MAX_HEADS   3
#define GRAPH_IO_MAX_STATES  16

/* Row keys of this table (GraphIoRow.model), not the customer headers' AINR_/AIAEC_MODEL_ID_* values. */
enum {
    GRAPH_IO_DFN2_FULL = 1,
    GRAPH_IO_DFN2_LITE = 2,
    GRAPH_IO_DEEPVQES = 3,
    GRAPH_IO_ALIGNULCNET = 4
};

/* Distinct from the STREAM_PORT_ERR_* codes and from each library's own codes. */
enum {
    GRAPH_IO_OK = 0,
    GRAPH_IO_ERR_NULL = -301,      /* NULL argument */
    GRAPH_IO_ERR_NO_ROW = -302,    /* no row for the configuration: the graph is not registered */
    GRAPH_IO_ERR_ROW = -303,       /* row malformed */
    GRAPH_IO_ERR_INDEX = -306      /* row index out of range */
};

/* One graph as exported: shapes are [b, c, h, w] (lower rank: leading axes 1); a state has the same shape at its
 * input and its output. Unused entries are zero. */
typedef struct GraphIoRow {
    int          model, sample_rate, fft, n;   /* the selected graph's configuration; n = frames per call */
    int          layout_version;
    int          signal_count, head_count, state_count;
    unsigned int signal[GRAPH_IO_MAX_SIGNALS][4];
    unsigned int head[GRAPH_IO_MAX_HEADS][4];
    unsigned int state[GRAPH_IO_MAX_STATES][4];
    const char  *file;   /* graph file path relative to the sample's model directory */
} GraphIoRow;

/* A row expanded to its port lists. */
typedef struct GraphIoConfig {
    int          model, sample_rate, fft, n;
    int          layout_version;
    StreamWiring wiring;
    const char  *file;   /* the row's graph file name; the sample adds its model directory */
} GraphIoConfig;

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

/* Expands a row: signals then states as inputs, heads then states as outputs, each state port naming its other
 * end. OK, or ERR_NULL / ERR_ROW (no file name, counts outside the tables, a zero axis); cfg is zeroed on failure. */
static inline int graph_io_expand(const GraphIoRow *row, GraphIoConfig *cfg)
{
    int i, k;

    if (!row || !cfg) return GRAPH_IO_ERR_NULL;
    memset(cfg, 0, sizeof *cfg);
    if (!row->file || !row->file[0] ||
        row->signal_count < 1 || row->signal_count > GRAPH_IO_MAX_SIGNALS ||
        row->head_count < 1 || row->head_count > GRAPH_IO_MAX_HEADS ||
        row->state_count < 0 || row->state_count > GRAPH_IO_MAX_STATES ||
        row->signal_count + row->state_count > STREAM_MAX_IN_PORTS ||
        row->head_count + row->state_count > STREAM_MAX_OUT_PORTS)
        return GRAPH_IO_ERR_ROW;
    for (i = 0; i < row->signal_count; ++i)
        if (!graph_io_shape_ok(row->signal[i])) return GRAPH_IO_ERR_ROW;
    for (i = 0; i < row->head_count; ++i)
        if (!graph_io_shape_ok(row->head[i])) return GRAPH_IO_ERR_ROW;
    for (k = 0; k < row->state_count; ++k)
        if (!graph_io_shape_ok(row->state[k])) return GRAPH_IO_ERR_ROW;

    cfg->model = row->model; cfg->sample_rate = row->sample_rate; cfg->fft = row->fft; cfg->n = row->n;
    cfg->layout_version = row->layout_version;
    cfg->file = row->file;
    cfg->wiring.signal_in_count = row->signal_count;
    cfg->wiring.head_out_count = row->head_count;
    cfg->wiring.input_count = row->signal_count + row->state_count;
    cfg->wiring.output_count = row->head_count + row->state_count;
    for (i = 0; i < row->signal_count; ++i) cfg->wiring.inputs[i] = graph_io_port(row->signal[i], -1);
    for (i = 0; i < row->head_count; ++i) cfg->wiring.outputs[i] = graph_io_port(row->head[i], -1);
    for (k = 0; k < row->state_count; ++k) {
        cfg->wiring.inputs[row->signal_count + k] = graph_io_port(row->state[k], row->head_count + k);
        cfg->wiring.outputs[row->head_count + k] = graph_io_port(row->state[k], row->signal_count + k);
    }
    return GRAPH_IO_OK;
}

/* Row lookup shared by the model headers: the row of (model, sample_rate, fft, n) in rows[row_count], expanded
 * into cfg. OK, or ERR_NO_ROW (a configuration without a row is refused, never derived) / ERR_NULL / ERR_ROW;
 * cfg is zeroed on failure. */
static inline int graph_io_find_row(const GraphIoRow *rows, int row_count, int model, int sample_rate,
                                    int fft, int n, GraphIoConfig *cfg)
{
    int i;

    if (!rows || !cfg) return GRAPH_IO_ERR_NULL;
    memset(cfg, 0, sizeof *cfg);
    for (i = 0; i < row_count; ++i)
        if (rows[i].model == model && rows[i].sample_rate == sample_rate && rows[i].fft == fft && rows[i].n == n)
            return graph_io_expand(&rows[i], cfg);
    return GRAPH_IO_ERR_NO_ROW;
}

#endif /* GRAPH_IO_H */
