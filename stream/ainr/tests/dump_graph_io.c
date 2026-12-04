/* Prints every row of graph_io_dfn2.h, expanded, for AINR/tests/test_dfn2_port_order.py to compare with a fresh
 * export. Built by `make graph-io-dumper`.
 *   row <id> layout <v> counts <signals> <heads> <inputs> <outputs>
 *   in <i> <b> <c> <h> <w> <elements>      inputs in order: signals, then states
 *   out <i> <b> <c> <h> <w> <elements>     outputs in order: heads, then states
 * <id> is dfn2_<full|lite>_<sample_rate>_<fft>_n<N>; <v> is the library's layout version of that model
 * (dfn2_model_io.h), which the export must carry. */

#include <stdio.h>

#include "dfn2_model_io.h"
#include "graph_io.h"
#include "graph_io_dfn2.h"

static int dump(const char *model, const GraphIoRow *r, int layout)
{
    StreamWiring w;
    int i;
    const int rc = graph_io_expand(r, &w);

    if (rc != GRAPH_IO_OK) {
        fprintf(stderr, "dump_graph_io: row dfn2_%s_%d_%d_n%d does not expand (%d)\n", model, r->sample_rate, r->fft,
                r->frames, rc);
        return 1;
    }
    printf("row dfn2_%s_%d_%d_n%d layout %d counts %d %d %d %d\n", model, r->sample_rate, r->fft, r->frames, layout,
           w.signal_in_count, w.head_out_count, w.input_count, w.output_count);
    for (i = 0; i < w.input_count; ++i)
        printf("in %d %u %u %u %u %zu\n", i, w.inputs[i].b, w.inputs[i].c, w.inputs[i].h, w.inputs[i].w,
               w.inputs[i].elements);
    for (i = 0; i < w.output_count; ++i)
        printf("out %d %u %u %u %u %zu\n", i, w.outputs[i].b, w.outputs[i].c, w.outputs[i].h, w.outputs[i].w,
               w.outputs[i].elements);
    return 0;
}

int main(void)
{
    int i;

    for (i = 0; i < GRAPH_IO_ROW_COUNT(GRAPH_IO_DFN2_ROWS); ++i)
        if (dump("full", &GRAPH_IO_DFN2_ROWS[i], (int)DFN2_MODEL_IO_LAYOUT_VERSION_FULL)) return 1;
    for (i = 0; i < GRAPH_IO_ROW_COUNT(GRAPH_IO_DFN2_LITE_ROWS); ++i)
        if (dump("lite", &GRAPH_IO_DFN2_LITE_ROWS[i], (int)DFN2_MODEL_IO_LAYOUT_VERSION_MASK_ONLY)) return 1;
    return 0;
}
