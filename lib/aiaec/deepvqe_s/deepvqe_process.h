/* DeepVQE-S host post-processing after the graph: the ccm_up conv over the last heads gives a frame's complex taps,
 * which the CCM applies to a ring of the last DEEPVQE_TIME_ORDER raw microphone spectra; the spectra hold n_bins
 * values (the caller's grid). */
#ifndef DEEPVQE_PROCESS_H
#define DEEPVQE_PROCESS_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DEEPVQE_TIME_ORDER 3
#define DEEPVQE_FREQ_TAPS  3
/* Floats of one bin's taps: [time_order current-to-past][freq -1,0,+1][re,im]. */
#define DEEPVQE_CCM_TAP_FLOATS (DEEPVQE_TIME_ORDER * DEEPVQE_FREQ_TAPS * 2)

/* The graph's head is the input of ccm_up's conv: DEEPVQE_HEAD_CHANNELS channels of deepvqe_head_bins() columns per
 * frame. The conv reads the last DEEPVQE_CCM_UP_WINDOW frames, oldest first, with a (time, DEEPVQE_CCM_UP_FREQ_KERNEL)
 * kernel, one zero column at each frequency end and no bias, into DEEPVQE_CCM_UP_OUTPUTS channels: output channel
 * s * DEEPVQE_CCM_TAP_FLOATS + e at column w is tap float e of bin 2 * w + s (the three-vector map is folded into the
 * weights). Python twin: AIAEC/_streaming_export.py DeepVqeHostTail. */
#define DEEPVQE_HEAD_CHANNELS      32
#define DEEPVQE_CCM_UP_WINDOW      4
#define DEEPVQE_CCM_UP_FREQ_KERNEL 3
#define DEEPVQE_CCM_UP_OUTPUTS     (2 * DEEPVQE_CCM_TAP_FLOATS)
/* Weights, [output][head channel][time oldest first][frequency], as the exporter's ccm_up file holds them. */
#define DEEPVQE_CCM_UP_WEIGHTS \
    (DEEPVQE_CCM_UP_OUTPUTS * DEEPVQE_HEAD_CHANNELS * DEEPVQE_CCM_UP_WINDOW * DEEPVQE_CCM_UP_FREQ_KERNEL)

/* Columns of one head channel for n_bins spectrum bins. */
static inline int deepvqe_head_bins(int n_bins)
{
    return (n_bins + 1) / 2;
}

/* Floats of the conv's window and of its output scratch for n_bins. */
static inline size_t deepvqe_ccm_up_window_floats(int n_bins)
{
    return (size_t)DEEPVQE_CCM_UP_WINDOW * DEEPVQE_HEAD_CHANNELS * ((size_t)deepvqe_head_bins(n_bins) + 2u);
}

static inline size_t deepvqe_ccm_up_scratch_floats(int n_bins)
{
    return (size_t)DEEPVQE_CCM_UP_OUTPUTS * (size_t)deepvqe_head_bins(n_bins);
}

/* The conv's state: the window (frames oldest first, each DEEPVQE_HEAD_CHANNELS rows of head_bins + 2 columns, the
 * first and last zero) and the output scratch, both borrowed; the weights are borrowed too. */
typedef struct DeepVqeCcmUpState {
    int          n_bins;
    const float *weights;
    float       *window;
    float       *conv;
} DeepVqeCcmUpState;

/* 1 when `weights` is non-NULL and its DEEPVQE_CCM_UP_WEIGHTS values are finite, else 0. */
int deepvqe_ccm_up_weights_valid(const float *weights);

/* Bind and zero the window. Returns 0, or -1 on NULL or n_bins < 3. */
int deepvqe_ccm_up_init(DeepVqeCcmUpState *state, int n_bins, const float *weights,
                        float *window, float *conv);

/* Zero the window. NULL or an unbound state is ignored. */
void deepvqe_ccm_up_reset(DeepVqeCcmUpState *state);

/* Push one head frame (channel c's head_bins floats at head + c * channel_stride) into the window and write the
 * frame's taps (n_bins * DEEPVQE_CCM_TAP_FLOATS floats, the layout deepvqe_ccm_process reads; not aliasing the head).
 * A NULL argument or an unbound state is ignored. */
void deepvqe_ccm_up_process(DeepVqeCcmUpState *state, const float *head, size_t channel_stride,
                            float *taps);

/* The two rings are borrowed (they must outlive the state), DEEPVQE_TIME_ORDER * n_bins floats
 * each (real, imaginary), newest spectrum first. */
typedef struct DeepVqeCcmState {
    int    n_bins;
    float *spectrum_re;
    float *spectrum_im;
} DeepVqeCcmState;

/* Bind the rings and zero them. Returns 0, or -1 on NULL or n_bins < 3. */
int deepvqe_ccm_init(DeepVqeCcmState *state, int n_bins,
                     float *spectrum_re, float *spectrum_im);

/* Zero both rings; n_bins and the pointers stay. NULL or an unbound state is ignored. */
void deepvqe_ccm_reset(DeepVqeCcmState *state);

/* Push the input spectrum into the ring and write the convolved spectrum. `taps` is
 * [bin][time_order current-to-past][freq -1,0,+1][re,im], flat; the outputs must not alias
 * the ring, the input or the taps. A NULL argument or an unbound state is ignored. */
void deepvqe_ccm_process(DeepVqeCcmState *state,
                         const float *input_re, const float *input_im,
                         const float *taps,
                         float *output_re, float *output_im);

#ifdef __cplusplus
}
#endif

#endif
