/* Align-ULCNet signal math on spectra: the compression exponent and signed power every compressed-domain tensor uses,
 * the feature front end of one frame and the mask back end. No pool, no object. */

#ifndef ULCNET_PROCESS_H
#define ULCNET_PROCESS_H

#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Power-law compression exponent (model.py compression_exponent); every tool on compressed-domain tensors uses it. */
#define ULCNET_COMPRESSION_EXP 0.3f

static inline float ulcnet_signed_pow(float value, float exponent) {
    return copysignf(powf(fabsf(value), exponent), value);
}

/* Features of one frame of `n_bins` bins: signed-power compression of the error and far spectra, the magnitudes and the
 * compressed-domain phase direction (cos / sin of atan2; a zero vector gives cos 1, sin 0), the compressed error
 * interleaved (re, im) into error_ri. The NEON build stages the compressed far planes in far_stage (2 * n_bins floats, any
 * scratch that is not an output of this call); the scalar build ignores it. Python reference: export_onnx.stream_features. */
void ulcnet_front_end(int n_bins, const float *error_re, const float *error_im, const float *far_re,
                      const float *far_im, float *error_mag, float *far_mag, float *error_cos,
                      float *error_sin, float *error_ri, float *far_stage);

/* Back end of one frame: the compressed error (interleaved, error_ri) times the planar complex mask, then inverse
 * signed power, into enhanced_re / enhanced_im. Products stay unfused (-ffp-contract=off). Python reference:
 * export_onnx.apply_mask_ri. */
void ulcnet_back_end(int n_bins, const float *error_ri, const float *mask_re, const float *mask_im,
                     float *enhanced_re, float *enhanced_im);

#ifdef __cplusplus
}
#endif

#endif /* ULCNET_PROCESS_H */
