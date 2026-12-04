/* SDK-free check of an opened graph and of a block's work against the StreamWiring a product reports
 * (ainr_get_graph_info / aiaec_get_graph_info). An optional debug aid (libstream_check.a), not linked by the release
 * board samples. No stdio: messages are assembled by hand (no printf-family reference). */

#ifndef STREAM_COMMON_CHECK_H
#define STREAM_COMMON_CHECK_H

#include <stddef.h>
#include <stdint.h>

#include "stream_run.h"

#ifdef __cplusplus
extern "C" {
#endif

/* What the SDK reports for one opened port; the sample fills one per port in SDK order. */
typedef struct StreamDeviceDesc {
    unsigned int w, h, c, b;      /* the SDK's axes, w innermost */
    unsigned int elem_bits;       /* 32, 16 or 8 */
    int          is_float;        /* 1: float32 (scale/zero_point ignored); 0: fixed point */
    float        scale_ratio;
    int          zero_point;
    uint64_t     line_ofs;        /* bytes between rows; must be w * bytes per element */
    uint64_t     channel_ofs;     /* bytes between channels; 0 (unreported) or line_ofs * h */
    uint64_t     batch_ofs;       /* bytes between batches; 0 (unreported) or channel_ofs * c */
    uint64_t     capacity_bytes;  /* usable bytes of the device buffer */
} StreamDeviceDesc;

/* Port check codes (distinct from each library's own error codes). */
enum {
    STREAM_PORT_OK = 0,
    STREAM_PORT_ERR_NULL = -101,        /* NULL or invalid argument / wiring (counts, peers, state shapes) */
    STREAM_PORT_ERR_IN_COUNT = -102,    /* wrong number of input ports */
    STREAM_PORT_ERR_OUT_COUNT = -103,   /* wrong number of output ports */
    STREAM_PORT_ERR_AXES = -104,        /* axes do not match the ONNX logical shape */
    STREAM_PORT_ERR_FORMAT = -105,      /* unsupported element format */
    STREAM_PORT_ERR_SCALE = -106,       /* fixed-point port with a zero or non-finite scale_ratio */
    STREAM_PORT_ERR_STRIDE = -107,      /* padded / non-contiguous layout */
    STREAM_PORT_ERR_CAPACITY = -108,    /* device buffer smaller than the tensor */
    STREAM_PORT_ERR_STATE_PAIR = -109,  /* a state input and its output disagree */
    STREAM_PORT_ERR_STATE_ZERO_POINT = -110,   /* a fixed-point state port (either end) has zero_point != 0 */
    STREAM_PORT_ERR_WORK = -111                /* a work's tensor count, shape or data differs from the graph */
};

/* Checks the opened graph (in[n_in], out[n_out]) against w before the first run: 0 or a STREAM_PORT_ERR_*, msg (may
 * be NULL) gets a one-line reason naming the port ("input 3 (state 0)"). The wiring first (counts, peers, state
 * shapes), then the port counts; per port: zero axis, format, scale, axes (size-1 ignored), contiguous stride,
 * capacity; per state pair: same at both ends, zero_point 0 if fixed. */
int stream_check_ports(const StreamWiring *w,
                       const StreamDeviceDesc in[], int n_in,
                       const StreamDeviceDesc out[], int n_out,
                       char *msg, size_t msg_len);

/* One block's work against the graph's signals and heads, before its run: 0, STREAM_PORT_ERR_NULL (NULL argument or
 * signal / head count outside the tables) or STREAM_PORT_ERR_WORK (a count, shape or element count differs, or a
 * tensor has no data). A BYPASS work with no tensors is 0. The wiring itself is checked once, by stream_check_ports(). */
int stream_check_work(const StreamWiring *w, const StreamWork *work);

#ifdef __cplusplus
}
#endif

#endif /* STREAM_COMMON_CHECK_H */
