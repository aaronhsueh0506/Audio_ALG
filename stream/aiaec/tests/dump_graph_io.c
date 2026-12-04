/* Prints every row of graph_io_deepvqe.h and graph_io_ulcnet.h, expanded, for
 * AIAEC/tests/test_aiaec_bind_info_pin.py to compare with a fresh export. Built by `make graph-io-dumper`.
 *   row <id> layout <v> counts <signals> <heads> <inputs> <outputs>
 *   in <i> <b> <c> <h> <w> <elements>      inputs in order: signals, then states
 *   out <i> <b> <c> <h> <w> <elements>     outputs in order: heads, then states
 * <id> is deepvqe_s_<sample_rate>_<fft>_n<N> or align_ulcnet_<sample_rate>_<fft>_n<N>; <v> is the model library's
 * layout version for that N (deepvqe_model_io.h, ulcnet_model_io.h), which the export must carry. */

#include <stdio.h>

#include "deepvqe_prepost.h"
#include "ulcnet_model_io.h"
#include "graph_io.h"
#include "graph_io_deepvqe.h"
#include "graph_io_ulcnet.h"

static int dump(const char *name, const GraphIoRow *r, int layout)
{
    StreamWiring w;
    int i;
    const int rc = graph_io_expand(r, &w);

    if (rc != GRAPH_IO_OK) {
        fprintf(stderr, "dump_graph_io: row %s_%d_%d_n%d does not expand (%d)\n", name, r->sample_rate, r->fft,
                r->frames, rc);
        return 1;
    }
    printf("row %s_%d_%d_n%d layout %d counts %d %d %d %d\n", name, r->sample_rate, r->fft, r->frames, layout,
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

    for (i = 0; i < GRAPH_IO_ROW_COUNT(GRAPH_IO_DEEPVQE_ROWS); ++i)
        if (dump("deepvqe_s", &GRAPH_IO_DEEPVQE_ROWS[i], (int)DEEPVQE_MODEL_IO_LAYOUT_VERSION)) return 1;
    for (i = 0; i < GRAPH_IO_ROW_COUNT(GRAPH_IO_ULCNET_ROWS); ++i) {
        const GraphIoRow *r = &GRAPH_IO_ULCNET_ROWS[i];
        if (dump("align_ulcnet", r, r->frames > 1 ? (int)ULCNET_MODEL_IO_PACKET_LAYOUT_VERSION
                                                  : (int)ULCNET_MODEL_IO_LAYOUT_VERSION)) return 1;
    }
    return 0;
}
