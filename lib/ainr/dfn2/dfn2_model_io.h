#ifndef DFN2_MODEL_IO_H
#define DFN2_MODEL_IO_H

#include "dfn2_process.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Layout version of the graph's state tensors (h_gru and, for the full model, df_convp_history); it does
 * not change with the frames per call, and 4-7 are never reused. The mask-only model (DFN2Grid.mask_only) has no
 * df_convp_history and its own version, so a graph of the other kind is refused. */
#define DFN2_MODEL_IO_LAYOUT_VERSION_FULL        8
#define DFN2_MODEL_IO_LAYOUT_VERSION_MASK_ONLY   9

static inline unsigned int dfn2_model_io_layout_version(const DFN2Grid *grid) {
    return grid->mask_only ? DFN2_MODEL_IO_LAYOUT_VERSION_MASK_ONLY : DFN2_MODEL_IO_LAYOUT_VERSION_FULL;
}

/* Heads per call: N = frames_per_call, L = mask_lookahead. The graph reads the newest N + 2 frames t-N-1 .. t and returns heads
 * [t-N+1-L .. t-L] (head i from the three frames from slot i) plus the state; earlier frames read as zero. N == 1 has its first
 * call after L + 1 frames; N > 1 after every N frames from the first, its first L heads before the stream start. */

/* A graph's external contract, compared field by field. */
typedef struct DFN2ModelIoDescriptor {
    unsigned int layout_version;
    int sample_rate;
    int fft_size;
    int hop_size;
    int spectrum_bins;
    int erb_bands;
    int df_bins;
    int df_order;                  /* the grid's (0 when mask-only)          */
    int mask_lookahead;
    int df_lookahead;
    int input_frames;              /* N + 2 (metadata input_feature_frames)  */
    int state_tensor_count;        /* 2: h_gru, df_convp_history; 1 for the mask-only model */
} DFN2ModelIoDescriptor;

/* Fill the descriptor for `grid`; -1 on NULL or an invalid grid. */
int dfn2_model_io_descriptor_default(const DFN2Grid *grid,
                                     DFN2ModelIoDescriptor *descriptor);
/* 0 if every field equals the contract for `grid`, -1 otherwise (NULL, invalid grid). */
int dfn2_model_io_descriptor_validate(
    const DFN2Grid *grid, const DFN2ModelIoDescriptor *descriptor);

/* The registration rule of the recurrent state: the h_gru pair is set and, for the full model, the
 * df_convp_history pair too, or all values are NULL/0; for the mask-only model any df_convp_history value
 * is invalid. Returns 0 when valid, -1 otherwise (also for a count whose byte size overflows). */
int dfn2_registration_check(int mask_only, const float *h_gru, size_t h_gru_elements,
                            const float *df_convp_history, size_t df_convp_history_elements);

/* Feature windows (CPU-owned, read-only to the accelerator) carved by init, plus the optional registration of
 * the application's recurrent state: borrowed, never allocated here; each *_out output aliases its input (read
 * all state inputs before writing any state output). state_generation advances whenever the state is zeroed,
 * registered or not; a fixed-point runtime copy loads quantized zeros at start and on every change. */
typedef struct DFN2ModelIoState {
    float *erb;            /* [input_frames][n_erb] */
    float *spec;           /* [2][input_frames][df_bins] */
    float *h_gru;          /* registered recurrent state: NULL and 0 when nothing is registered */
    size_t h_gru_elements;
    float *df_convp_history;   /* NULL and 0 for the mask-only model */
    size_t df_convp_history_elements;
    void  *block;          /* the carved block, kept for dfn2_model_io_reset() */
    size_t block_bytes;
    unsigned long long feature_frames_seen;
    unsigned int state_generation;
    int n_erb;             /* this and the next four: from the grid given to init; 0 before it */
    int df_bins;
    int mask_lookahead;
    int frames_per_call;
    int input_frames;
} DFN2ModelIoState;

size_t dfn2_model_io_mem_size(const DFN2Grid *grid);   /* init's block bytes, a multiple of 16; 0 if invalid */

/* Carve the windows from `block` (16-byte aligned, `bytes` >= dfn2_model_io_mem_size(grid)), zero them and
 * register the recurrent state: borrowed (pointer, count) pairs for h_gru and df_convp_history, all set or
 * all NULL/0 (refused: a pointer with count 0, a count without a pointer, h_gru alone for the full model,
 * any df_convp_history for the mask-only model); the buffers are zeroed. Returns 0, or -1 on NULL, an invalid
 * grid or registration, or a short or misaligned block (header zeroed, no grid; block and buffers
 * untouched). */
int dfn2_model_io_init(DFN2ModelIoState *state, void *block, size_t bytes,
                       const DFN2Grid *grid, float *h_gru,
                       size_t h_gru_elements, float *df_convp_history,
                       size_t df_convp_history_elements);

/* Feature frames the first call needs: mask_lookahead + 1 for N == 1, frames_per_call for N > 1; 0 for NULL or no grid. */
unsigned int dfn2_model_io_ready_frames(const DFN2ModelIoState *state);

/* Push feature frame f: erb[n_erb], spec[2][df_bins] (re, then im). Returns 1 when the window of
 * heads[f-L-N+1 .. f-L] is complete (after ready_frames() pushes, then every N), 0 otherwise, -1 on NULL or no grid.
 * The newest head trails the pushed frame by L frames, the oldest of the N by L + N - 1. */
int dfn2_model_io_push_features(DFN2ModelIoState *state, const float *erb,
                                const float *spec);

/* Call after each invocation: 0 when every registered element is finite (or nothing is registered), -1 on NULL or a
 * non-finite element. Writes nothing: the caller zeroes with dfn2_model_io_zero_recurrent(). */
int dfn2_model_io_validate_state(const DFN2ModelIoState *state);

/* reset: back to the init values (windows, registered state, frame count), keeping header, registration and
 * pointers (restarts a state in use); zero_recurrent: the registered arrays only. Each advances the generation
 * once (1 after init, modulo 2^32; 0 for NULL); NULL is ignored. */
void dfn2_model_io_reset(DFN2ModelIoState *state);
void dfn2_model_io_zero_recurrent(DFN2ModelIoState *state);
unsigned int dfn2_model_io_state_generation(const DFN2ModelIoState *state);

#ifdef __cplusplus
}
#endif

#endif /* DFN2_MODEL_IO_H */
