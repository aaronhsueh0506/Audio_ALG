/* Run contract of the AI products; ainr.h and aiaec.h carry the block below verbatim (check-public-headers). */

#ifndef STREAM_COMMON_RUN_H
#define STREAM_COMMON_RUN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Largest counts of any graph: signals and heads of a block, then whole port lists (states included). */
#define STREAM_WORK_MAX_INPUTS  5
#define STREAM_WORK_MAX_OUTPUTS 3
#define STREAM_MAX_IN_PORTS     18
#define STREAM_MAX_OUT_PORTS    17

typedef struct StreamMemReq {
    uint64_t bytes;
    uint32_t alignment;
} StreamMemReq;

/* One graph port, [b][c][h][w] with leading 1s for a lower rank. peer: a state's index at the other end, else -1. */
typedef struct StreamPortShape {
    unsigned int b, c, h, w;
    size_t       elements;
    int          peer;
} StreamPortShape;

/* Inputs: signals, then states; outputs: heads, then states. State k is input signal_in_count + k and output
 * head_out_count + k, one shape at both ends. */
typedef struct StreamWiring {
    int             signal_in_count;
    int             head_out_count;
    int             input_count;
    int             output_count;
    StreamPortShape inputs[STREAM_MAX_IN_PORTS];
    StreamPortShape outputs[STREAM_MAX_OUT_PORTS];
} StreamWiring;

/* Row-major float32 view, [b][c][h][w], w innermost. */
typedef struct StreamTensorIn {
    const float *data;
    size_t elements;
    unsigned int w, h, c, b;
} StreamTensorIn;

/* Written by the accelerator. Preprocess NaN-fills it, so an unwritten element is caught as non-finite. */
typedef struct StreamTensorOut {
    float *data;
    size_t elements;
    unsigned int w, h, c, b;
} StreamTensorOut;

typedef enum StreamWorkAction {
    STREAM_WORK_BYPASS = 0,   /* no run; postprocess still follows */
    STREAM_WORK_SUBMIT = 1    /* run the graph once */
} StreamWorkAction;

/* One block: the graph's signals and heads in port order; the states stay in the accelerator. The views are valid
 * until the paired postprocess. state_generation is 0 on BYPASS. */
typedef struct StreamWork {
    StreamWorkAction action;
    StreamTensorIn   inputs[STREAM_WORK_MAX_INPUTS];
    int              input_count;
    StreamTensorOut  outputs[STREAM_WORK_MAX_OUTPUTS];
    int              output_count;
    unsigned int     state_generation;
} StreamWork;

/* Run status for postprocess, ignored on BYPASS: OK = every head written; NOT_STARTED = state untouched; else the state
 * may be dirty. Before a run, zero the accelerator state (all-zero bytes) when state_generation differs from its value
 * at the last zeroing. */
enum {
    STREAM_RUN_OK          = 0,
    STREAM_RUN_NOT_STARTED = 0x4E53,
    STREAM_RUN_FAILED      = -1
};

#ifdef __cplusplus
}
#endif

#endif /* STREAM_COMMON_RUN_H */
