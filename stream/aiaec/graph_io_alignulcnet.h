/* Align-ULCNet graph rows for aiaec.c, one per exported (grid, N), from AIAEC/Align_ULCNet/export_onnx.py; each grid
 * follows its AIAEC/Align_ULCNet/config_<grid>.ini. bins = fft / 2 + 1, the K/V width ta_bins = (bins + 9) / 10, the
 * delay depth D = ceil(0.5 s / hop) = ceil(sample_rate / fft) and the logit window W (SCORE_WINDOW_BY_GRID in
 * export_onnx.py). Library-internal, not a customer header. */

#ifndef GRAPH_IO_ALIGNULCNET_H
#define GRAPH_IO_ALIGNULCNET_H

#include "graph_io.h"

/* key_history, value_history [1, 32, D, ta_bins], logit_history [1, 32, W, D], h_gru [1, 4, 1, 128]. */
/* 16 kHz / fft 256: 129 bins, ta_bins 13, D 63, W 9. */
#define GRAPH_IO_ALIGNULCNET_STATES_16K_256 {1, 32, 63, 13}, {1, 32, 63, 13}, {1, 32, 9, 63}, {1, 4, 1, 128}
/* 16 kHz / fft 512: 257 bins, ta_bins 26, D 32, W 5. */
#define GRAPH_IO_ALIGNULCNET_STATES_16K_512 {1, 32, 32, 26}, {1, 32, 32, 26}, {1, 32, 5, 32}, {1, 4, 1, 128}
/* 48 kHz / fft 1024: 513 bins, ta_bins 52, D 47, W 5. */
#define GRAPH_IO_ALIGNULCNET_STATES_48K {1, 32, 47, 52}, {1, 32, 47, 52}, {1, 32, 5, 47}, {1, 4, 1, 128}

/* Inputs: error_mag, far_mag, error_cos, error_sin [1, 1, N, bins], frame_reset [1, 1, 1, N] last at N > 1, then the
 * states; outputs: output [1, 2, N, bins], then the states as <name>_out. */
static const GraphIoRow GRAPH_IO_ALIGNULCNET_ROWS[] = {
    /* 16 kHz / fft 256, N = 1 */
    { 16000, 256, 1, 8, 5, 4,
      { {1, 1, 1, 129}, {1, 1, 1, 129}, {1, 1, 1, 129}, {1, 1, 1, 129}, GRAPH_IO_ALIGNULCNET_STATES_16K_256 },
      { {1, 2, 1, 129}, GRAPH_IO_ALIGNULCNET_STATES_16K_256 } },
    /* 16 kHz / fft 512, N = 1 */
    { 16000, 512, 1, 8, 5, 4,
      { {1, 1, 1, 257}, {1, 1, 1, 257}, {1, 1, 1, 257}, {1, 1, 1, 257}, GRAPH_IO_ALIGNULCNET_STATES_16K_512 },
      { {1, 2, 1, 257}, GRAPH_IO_ALIGNULCNET_STATES_16K_512 } },
    /* 16 kHz / fft 512, N = 4 */
    { 16000, 512, 4, 9, 5, 4,
      { {1, 1, 4, 257}, {1, 1, 4, 257}, {1, 1, 4, 257}, {1, 1, 4, 257}, {1, 1, 1, 4},
        GRAPH_IO_ALIGNULCNET_STATES_16K_512 },
      { {1, 2, 4, 257}, GRAPH_IO_ALIGNULCNET_STATES_16K_512 } },
    /* 48 kHz / fft 1024, N = 1 */
    { 48000, 1024, 1, 8, 5, 4,
      { {1, 1, 1, 513}, {1, 1, 1, 513}, {1, 1, 1, 513}, {1, 1, 1, 513}, GRAPH_IO_ALIGNULCNET_STATES_48K },
      { {1, 2, 1, 513}, GRAPH_IO_ALIGNULCNET_STATES_48K } },
    /* 48 kHz / fft 1024, N = 2 */
    { 48000, 1024, 2, 9, 5, 4,
      { {1, 1, 2, 513}, {1, 1, 2, 513}, {1, 1, 2, 513}, {1, 1, 2, 513}, {1, 1, 1, 2},
        GRAPH_IO_ALIGNULCNET_STATES_48K },
      { {1, 2, 2, 513}, GRAPH_IO_ALIGNULCNET_STATES_48K } },
};

#undef GRAPH_IO_ALIGNULCNET_STATES_16K_256
#undef GRAPH_IO_ALIGNULCNET_STATES_16K_512
#undef GRAPH_IO_ALIGNULCNET_STATES_48K

#endif /* GRAPH_IO_ALIGNULCNET_H */
