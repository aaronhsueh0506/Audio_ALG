/* DeepVQE-S graph rows for aiaec.c, one per exported (grid, N), from AIAEC/_streaming_export.py (delay depth
 * D = ceil(0.5 s / hop)); each grid follows its AIAEC/DeepVQE_S/config_<grid>.ini. Library-internal, not a customer
 * header. */

#ifndef GRAPH_IO_DEEPVQES_H
#define GRAPH_IO_DEEPVQES_H

#include "graph_io.h"

/* The 16 states, in order (named state_<name> except h_gru): align_key_ring, align_value_ring, align_score_history,
 * ccm_up_history, far1_history, far2_history, h_gru, mic1_history .. mic4_history, res2_history, res3_history,
 * up1_history .. up3_history. */
/* 16 kHz / fft 256: 129 bins, D 63, 8 similarity channels, score window 9, GRU 256. */
#define GRAPH_IO_DEEPVQES_STATES_16K_256 \
    {1, 8, 63, 33}, {1, 24, 63, 33}, {1, 8, 9, 63}, {1, 32, 4, 65}, {1, 2, 4, 129}, {1, 8, 4, 65}, \
    {1, 1, 1, 256}, {1, 2, 4, 129}, {1, 16, 4, 65}, {1, 64, 4, 33}, {1, 56, 4, 17}, {1, 32, 4, 33}, \
    {1, 40, 4, 17}, {1, 32, 4, 33}, {1, 40, 4, 17}, {1, 24, 4, 9}
/* 16 kHz / fft 512: 257 bins, D 32, 4 similarity channels, score window 5, GRU 192. */
#define GRAPH_IO_DEEPVQES_STATES_16K_512 \
    {1, 4, 32, 65}, {1, 24, 32, 65}, {1, 4, 5, 32}, {1, 32, 4, 129}, {1, 2, 4, 257}, {1, 8, 4, 129}, \
    {1, 1, 1, 192}, {1, 2, 4, 257}, {1, 16, 4, 129}, {1, 64, 4, 65}, {1, 56, 4, 33}, {1, 32, 4, 65}, \
    {1, 40, 4, 33}, {1, 32, 4, 65}, {1, 40, 4, 33}, {1, 24, 4, 17}
/* 48 kHz / fft 1024: 513 bins, D 47, 4 similarity channels, score window 5, GRU 192. */
#define GRAPH_IO_DEEPVQES_STATES_48K \
    {1, 4, 47, 129}, {1, 24, 47, 129}, {1, 4, 5, 47}, {1, 32, 4, 257}, {1, 2, 4, 513}, {1, 8, 4, 257}, \
    {1, 1, 1, 192}, {1, 2, 4, 513}, {1, 16, 4, 257}, {1, 64, 4, 129}, {1, 56, 4, 65}, {1, 32, 4, 129}, \
    {1, 40, 4, 65}, {1, 32, 4, 129}, {1, 40, 4, 65}, {1, 24, 4, 33}

/* Inputs: mic, far [1, 2, N, bins], then the states; outputs: output [1, N, bins, 18], then the states as
 * <name>_out. */
static const GraphIoRow GRAPH_IO_DEEPVQES_ROWS[] = {
    /* 16 kHz / fft 256, N = 1 */
    { 16000, 256, 1, 18, 17, 16,
      { {1, 2, 1, 129}, {1, 2, 1, 129}, GRAPH_IO_DEEPVQES_STATES_16K_256 },
      { {1, 1, 129, 18}, GRAPH_IO_DEEPVQES_STATES_16K_256 } },
    /* 16 kHz / fft 512, N = 1 */
    { 16000, 512, 1, 18, 17, 16,
      { {1, 2, 1, 257}, {1, 2, 1, 257}, GRAPH_IO_DEEPVQES_STATES_16K_512 },
      { {1, 1, 257, 18}, GRAPH_IO_DEEPVQES_STATES_16K_512 } },
    /* 16 kHz / fft 512, N = 4 */
    { 16000, 512, 4, 18, 17, 16,
      { {1, 2, 4, 257}, {1, 2, 4, 257}, GRAPH_IO_DEEPVQES_STATES_16K_512 },
      { {1, 4, 257, 18}, GRAPH_IO_DEEPVQES_STATES_16K_512 } },
    /* 48 kHz / fft 1024, N = 1 */
    { 48000, 1024, 1, 18, 17, 16,
      { {1, 2, 1, 513}, {1, 2, 1, 513}, GRAPH_IO_DEEPVQES_STATES_48K },
      { {1, 1, 513, 18}, GRAPH_IO_DEEPVQES_STATES_48K } },
    /* 48 kHz / fft 1024, N = 2 */
    { 48000, 1024, 2, 18, 17, 16,
      { {1, 2, 2, 513}, {1, 2, 2, 513}, GRAPH_IO_DEEPVQES_STATES_48K },
      { {1, 2, 513, 18}, GRAPH_IO_DEEPVQES_STATES_48K } },
};

#undef GRAPH_IO_DEEPVQES_STATES_16K_256
#undef GRAPH_IO_DEEPVQES_STATES_16K_512
#undef GRAPH_IO_DEEPVQES_STATES_48K

#endif /* GRAPH_IO_DEEPVQES_H */
