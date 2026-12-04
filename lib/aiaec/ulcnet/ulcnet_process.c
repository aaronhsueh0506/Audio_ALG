#include "ulcnet_process.h"

#include "utility/simd_kernel_nn.h"

#include <math.h>

/* Scalar twin of a NEON kernel; it is the whole kernel in a SIMD=0 build. */
#define ULCNET_TWIN static inline __attribute__((unused))

/* Front end: signed-power compression, magnitudes and compressed-domain phase direction (cos/sin of atan2); hypotf
 * avoids underflow, a zero vector gives cos 1, sin 0. */
ULCNET_TWIN void front_end_scalar(int n_bins, const float *error_re, const float *error_im,
                                  const float *far_re, const float *far_im, float *error_mag,
                                  float *far_mag, float *error_cos, float *error_sin, float *error_ri) {
    int bin;

    for (bin = 0; bin < n_bins; ++bin) {
        float c_re = ulcnet_signed_pow(error_re[bin], ULCNET_COMPRESSION_EXP);
        float c_im = ulcnet_signed_pow(error_im[bin], ULCNET_COMPRESSION_EXP);
        float f_re = ulcnet_signed_pow(far_re[bin], ULCNET_COMPRESSION_EXP);
        float f_im = ulcnet_signed_pow(far_im[bin], ULCNET_COMPRESSION_EXP);
        float norm = hypotf(c_re, c_im);
        error_mag[bin] = sqrtf(c_re * c_re + c_im * c_im + 1e-12f);
        far_mag[bin] = sqrtf(f_re * f_re + f_im * f_im + 1e-12f);
        error_cos[bin] = norm > 0.0f ? c_re / norm : 1.0f;
        error_sin[bin] = norm > 0.0f ? c_im / norm : 0.0f;
        error_ri[2 * bin] = c_re;
        error_ri[2 * bin + 1] = c_im;
    }
}

#if SK_HAVE_NEON
/* Two-pass front end: libm calls run per bin into planes the frame owns, then
 * sqrt, divide and direction run four bins at a time. */
static inline void front_end_tail_one(int n_bins, const float *far_stage, float *error_mag, float *far_mag,
                                      float *error_cos, float *error_sin, const float *error_ri, int bin) {
    const float c_re = error_ri[2 * bin];
    const float c_im = error_ri[2 * bin + 1];
    const float f_re = far_stage[bin];
    const float f_im = far_stage[n_bins + bin];
    const float norm = error_cos[bin];
    error_mag[bin] = sqrtf(c_re * c_re + c_im * c_im + 1e-12f);
    far_mag[bin] = sqrtf(f_re * f_re + f_im * f_im + 1e-12f);
    error_cos[bin] = norm > 0.0f ? c_re / norm : 1.0f;
    error_sin[bin] = norm > 0.0f ? c_im / norm : 0.0f;
}

static inline void front_end_neon(int n_bins, const float *error_re, const float *error_im,
                                  const float *far_re, const float *far_im, float *error_mag,
                                  float *far_mag, float *error_cos, float *error_sin, float *error_ri,
                                  float *far_stage) {
    float *far_plane_re = far_stage;
    float *far_plane_im = far_stage + n_bins;
    const float32x4_t eps = vdupq_n_f32(1e-12f);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    int bin;

    for (bin = 0; bin < n_bins; ++bin) {
        float c_re = ulcnet_signed_pow(error_re[bin], ULCNET_COMPRESSION_EXP);
        float c_im = ulcnet_signed_pow(error_im[bin], ULCNET_COMPRESSION_EXP);
        far_plane_re[bin] = ulcnet_signed_pow(far_re[bin], ULCNET_COMPRESSION_EXP);
        far_plane_im[bin] = ulcnet_signed_pow(far_im[bin], ULCNET_COMPRESSION_EXP);
        error_cos[bin] = hypotf(c_re, c_im);
        error_ri[2 * bin] = c_re;
        error_ri[2 * bin + 1] = c_im;
    }
    for (bin = 0; bin + 4 <= n_bins; bin += 4) {
        const float32x4x2_t c = vld2q_f32(error_ri + 2 * bin);
        const float32x4_t f_re = vld1q_f32(far_plane_re + bin);
        const float32x4_t f_im = vld1q_f32(far_plane_im + bin);
        const float32x4_t norm = vld1q_f32(error_cos + bin);
        const uint32x4_t positive = vcgtq_f32(norm, zero);
        vst1q_f32(error_mag + bin, vsqrtq_f32(vaddq_f32(
            vaddq_f32(vmulq_f32(c.val[0], c.val[0]),
                      vmulq_f32(c.val[1], c.val[1])), eps)));
        vst1q_f32(far_mag + bin, vsqrtq_f32(vaddq_f32(
            vaddq_f32(vmulq_f32(f_re, f_re), vmulq_f32(f_im, f_im)), eps)));
        vst1q_f32(error_cos + bin,
                  vbslq_f32(positive, vdivq_f32(c.val[0], norm), one));
        vst1q_f32(error_sin + bin,
                  vbslq_f32(positive, vdivq_f32(c.val[1], norm), zero));
    }
    for (; bin < n_bins; ++bin)
        front_end_tail_one(n_bins, far_stage, error_mag, far_mag, error_cos, error_sin, error_ri, bin);
}
#endif

void ulcnet_front_end(int n_bins, const float *error_re, const float *error_im, const float *far_re,
                      const float *far_im, float *error_mag, float *far_mag, float *error_cos,
                      float *error_sin, float *error_ri, float *far_stage) {
#if SK_HAVE_NEON
    front_end_neon(n_bins, error_re, error_im, far_re, far_im, error_mag, far_mag, error_cos, error_sin,
                   error_ri, far_stage);
#else
    (void)far_stage;
    front_end_scalar(n_bins, error_re, error_im, far_re, far_im, error_mag, far_mag, error_cos, error_sin,
                     error_ri);
#endif
}

ULCNET_TWIN void back_end_scalar(int n_bins, const float *error_ri, const float *mask_re,
                                 const float *mask_im, float *enhanced_re, float *enhanced_im) {
    const float inverse_exponent = 1.0f / ULCNET_COMPRESSION_EXP;
    int bin;

    for (bin = 0; bin < n_bins; ++bin) {
        const float err_re = error_ri[2 * bin];
        const float err_im = error_ri[2 * bin + 1];
        enhanced_re[bin] = ulcnet_signed_pow(
            err_re * mask_re[bin] - err_im * mask_im[bin], inverse_exponent);
        enhanced_im[bin] = ulcnet_signed_pow(
            err_re * mask_im[bin] + err_im * mask_re[bin], inverse_exponent);
    }
}

#if SK_HAVE_NEON
/* Complex products four bins at a time, then the libm pass in place. */
static inline void back_end_neon(int n_bins, const float *error_ri, const float *mask_re,
                                 const float *mask_im, float *enhanced_re, float *enhanced_im) {
    const float inverse_exponent = 1.0f / ULCNET_COMPRESSION_EXP;
    int bin;

    for (bin = 0; bin + 4 <= n_bins; bin += 4) {
        const float32x4x2_t err = vld2q_f32(error_ri + 2 * bin);
        const float32x4_t m_re = vld1q_f32(mask_re + bin);
        const float32x4_t m_im = vld1q_f32(mask_im + bin);
        vst1q_f32(enhanced_re + bin,
                  vsubq_f32(vmulq_f32(err.val[0], m_re),
                            vmulq_f32(err.val[1], m_im)));
        vst1q_f32(enhanced_im + bin,
                  vaddq_f32(vmulq_f32(err.val[0], m_im),
                            vmulq_f32(err.val[1], m_re)));
    }
    for (; bin < n_bins; ++bin) {
        const float err_re = error_ri[2 * bin];
        const float err_im = error_ri[2 * bin + 1];
        enhanced_re[bin] = err_re * mask_re[bin] - err_im * mask_im[bin];
        enhanced_im[bin] = err_re * mask_im[bin] + err_im * mask_re[bin];
    }
    for (bin = 0; bin < n_bins; ++bin) {
        enhanced_re[bin] = ulcnet_signed_pow(enhanced_re[bin], inverse_exponent);
        enhanced_im[bin] = ulcnet_signed_pow(enhanced_im[bin], inverse_exponent);
    }
}
#endif

void ulcnet_back_end(int n_bins, const float *error_ri, const float *mask_re, const float *mask_im,
                     float *enhanced_re, float *enhanced_im) {
#if SK_HAVE_NEON
    back_end_neon(n_bins, error_ri, mask_re, mask_im, enhanced_re, enhanced_im);
#else
    back_end_scalar(n_bins, error_ri, mask_re, mask_im, enhanced_re, enhanced_im);
#endif
}
