/* DFN2 graph rows for ainr.c, one per exported (grid, N), from AINR/DeepFilterNet2/export_onnx.py. Signal windows hold
 * N + 2 frames, heads N. The shapes do not depend on the lookahead pair, so both full models (mask_lookahead 1 and 0)
 * share GRAPH_IO_DFN2_ROWS; the mask-only model (DFN2Grid.mask_only) has GRAPH_IO_DFN2_LITE_ROWS. Library-internal, not
 * a customer header. */

#ifndef GRAPH_IO_DFN2_H
#define GRAPH_IO_DFN2_H

#include "graph_io.h"

/* h_gru [1, 5, 1, 256], df_convp_history [1, 64, 5, df_bins 96]. */
#define GRAPH_IO_DFN2_STATES {1, 5, 1, 256}, {1, 64, 5, 96}

/* Inputs: erb, spec, h_gru, df_convp_history; outputs: erb_mask, df_coefs, df_alpha, then the states as <name>_out. */
static const GraphIoRow GRAPH_IO_DFN2_ROWS[] = {
    /* 16 kHz / fft 256 (n_erb 24), N = 1 */
    { 16000, 256, 1, 4, 5, 2,
      { {1, 1, 3, 24}, {1, 2, 3, 96}, GRAPH_IO_DFN2_STATES },
      { {1, 1, 1, 24}, {1, 1, 96, 10}, {1, 1, 1, 1}, GRAPH_IO_DFN2_STATES } },
    /* 16 kHz / fft 256, N = 8 */
    { 16000, 256, 8, 4, 5, 2,
      { {1, 1, 10, 24}, {1, 2, 10, 96}, GRAPH_IO_DFN2_STATES },
      { {1, 1, 8, 24}, {1, 8, 96, 10}, {1, 1, 8, 1}, GRAPH_IO_DFN2_STATES } },
    /* 32 kHz / fft 512 (n_erb 28), N = 1 */
    { 32000, 512, 1, 4, 5, 2,
      { {1, 1, 3, 28}, {1, 2, 3, 96}, GRAPH_IO_DFN2_STATES },
      { {1, 1, 1, 28}, {1, 1, 96, 10}, {1, 1, 1, 1}, GRAPH_IO_DFN2_STATES } },
    /* 32 kHz / fft 512, N = 4 */
    { 32000, 512, 4, 4, 5, 2,
      { {1, 1, 6, 28}, {1, 2, 6, 96}, GRAPH_IO_DFN2_STATES },
      { {1, 1, 4, 28}, {1, 4, 96, 10}, {1, 1, 4, 1}, GRAPH_IO_DFN2_STATES } },
    /* 48 kHz / fft 1024 (n_erb 32), N = 1 */
    { 48000, 1024, 1, 4, 5, 2,
      { {1, 1, 3, 32}, {1, 2, 3, 96}, GRAPH_IO_DFN2_STATES },
      { {1, 1, 1, 32}, {1, 1, 96, 10}, {1, 1, 1, 1}, GRAPH_IO_DFN2_STATES } },
    /* 48 kHz / fft 1024, N = 2 */
    { 48000, 1024, 2, 4, 5, 2,
      { {1, 1, 4, 32}, {1, 2, 4, 96}, GRAPH_IO_DFN2_STATES },
      { {1, 1, 2, 32}, {1, 2, 96, 10}, {1, 1, 2, 1}, GRAPH_IO_DFN2_STATES } },
};

/* Inputs: erb, spec, h_gru [1, 3, 1, 256]; outputs: erb_mask, h_gru_out. */
static const GraphIoRow GRAPH_IO_DFN2_LITE_ROWS[] = {
    /* 48 kHz / fft 1024 (n_erb 32), N = 1 */
    { 48000, 1024, 1, 3, 2, 1,
      { {1, 1, 3, 32}, {1, 2, 3, 96}, {1, 3, 1, 256} },
      { {1, 1, 1, 32}, {1, 3, 1, 256} } },
};

#undef GRAPH_IO_DFN2_STATES

#endif /* GRAPH_IO_DFN2_H */
