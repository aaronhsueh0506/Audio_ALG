/* Run contract of the AI products: the pool request, the reported graph (StreamWiring), the block's work and the run
 * status. Library-internal: ainr.h and aiaec.h carry the guarded block below verbatim, pinned by `make -C stream/common
 * check-public-headers`. Edit here, then paste the block into both. */

#ifndef STREAM_COMMON_RUN_H
#define STREAM_COMMON_RUN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define STREAM_WORK_MAX_INPUTS  5   /* largest signal count of a registered graph */
#define STREAM_WORK_MAX_OUTPUTS 3   /* largest head count of a registered graph */
#define STREAM_MAX_IN_PORTS     18  /* largest port lists of a graph, states included */
#define STREAM_MAX_OUT_PORTS    17

/* Pool size and alignment a library needs for one config. */
typedef struct StreamMemReq {
    uint64_t bytes;
    uint32_t alignment;
} StreamMemReq;

/* ONNX logical shape of one graph port (lower rank: leading axes 1); elements = b * c * h * w. peer: for a state
 * port, the index of the same state on the other side (an input's output index, an output's input index); -1 for a
 * signal or a head. */
typedef struct StreamPortShape {
    unsigned int b, c, h, w;
    size_t       elements;
    int          peer;
} StreamPortShape;

/* A graph's ports in order: inputs are signal_in_count signals then the states, outputs head_out_count heads then
 * the states; state k is input signal_in_count + k and output head_out_count + k, with one shape at both ends. */
typedef struct StreamWiring {
    int             signal_in_count;
    int             head_out_count;
    int             input_count;
    int             output_count;
    StreamPortShape inputs[STREAM_MAX_IN_PORTS];
    StreamPortShape outputs[STREAM_MAX_OUT_PORTS];
} StreamWiring;

/* Row-major float32 view in the ONNX logical order [b][c][h][w], w innermost; elements == b * c * h * w. */
typedef struct StreamTensorIn {
    const float *data;
    size_t elements;
    unsigned int w, h, c, b;
} StreamTensorIn;

/* As StreamTensorIn, written by the accelerator; preprocess NaN-fills it, so an unwritten element is non-finite. */
typedef struct StreamTensorOut {
    float *data;
    size_t elements;
    unsigned int w, h, c, b;
} StreamTensorOut;

typedef enum StreamWorkAction {
    STREAM_WORK_BYPASS = 0,   /* no accelerator call for this block; postprocess is still called once */
    STREAM_WORK_SUBMIT = 1    /* run the graph once on inputs[], fill outputs[] */
} StreamWorkAction;

/* One block: inputs[] are the graph's signals in order, outputs[] its heads (the entries past the counts are zero);
 * the recurrent state stays in the accelerator. The views are valid until the paired postprocess; do not write the
 * inputs. Before a run, zero the accelerator's state when state_generation differs from its value at the last zeroing
 * (0 on a BYPASS block). */
typedef struct StreamWork {
    StreamWorkAction action;
    StreamTensorIn   inputs[STREAM_WORK_MAX_INPUTS];
    int              input_count;
    StreamTensorOut  outputs[STREAM_WORK_MAX_OUTPUTS];
    int              output_count;
    unsigned int     state_generation;
} StreamWork;

/* Status of a SUBMIT block, passed to postprocess (ignored on BYPASS): OK = every head written by a completed
 * run; NOT_STARTED = no run started, the accelerator state untouched; any other value = the state may be dirty.
 * The library advances the state generation whenever the device state may no longer be the one to continue from
 * (reset, refused commit, a dirty status, a model restart); before a run, zero the accelerator's state when the
 * generation differs from the value at the last zeroing. */
enum {
    STREAM_RUN_OK          = 0,
    STREAM_RUN_NOT_STARTED = 0x4E53,
    STREAM_RUN_FAILED      = -1
};

#ifdef __cplusplus
}
#endif

#endif /* STREAM_COMMON_RUN_H */
