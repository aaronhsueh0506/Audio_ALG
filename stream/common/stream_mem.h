/* Library-internal helpers of the stream/ modules: the 16-byte-aligned pool carve, the FNV-1a-32 fold for each
 * module's build_flags_hash, the float-to-int16 PCM saturate, the input range check, the pool descriptor and the
 * tensor-view setters shared by the model streams and products. Header-only; StreamMemReq is in stream_run.h.
 * Not a customer header. */

#ifndef STREAM_COMMON_MEM_H
#define STREAM_COMMON_MEM_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "fft_wrapper.h"
#include "stream_run.h"
#include "utility/mem_align.h"
#include "utility/simd_kernel_nn.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Status of a stream pre/post call: a contract violation (NULL, wrong state, refused pool) and an out-of-range input. */
enum {
    STREAM_ERR_CONTRACT = -1,
    STREAM_ERR_RANGE = -2
};

/* Reserves `bytes` at *cursor, 16-byte aligned; base NULL only sizes (out stays NULL). -1 on size
 * overflow, with *cursor and *out untouched. */
static inline int stream_carve(unsigned char *base, size_t *cursor, size_t bytes, void **out) {
    if (ck_carve(base, cursor, bytes, 1u, out) != 0) return -1;
    if (out && !base) *out = NULL;
    return 0;
}

/* One FNV-1a-32 fold of `v`'s four bytes into `h`: once per field, seeded with AC_FNV1A_SEED. */
static inline uint32_t stream_fnv1a_u32(uint32_t h, uint32_t v) {
    return ac_fnv1a_u32(h, v);
}

/* float PCM (full scale 1.0f) -> int16: scale by 32768, clip to the asymmetric int16 range, round half away from zero
 * exactly (truncate, then compare the exact remainder with 0.5; no float add of 0.5, which would carry the float just
 * below 0.5 LSB up to 1). Same rule as audiolib wav_io.h's writer. NaN is 0, since the cast would be undefined; +-Inf clip. */
static inline int16_t stream_saturate_s16(float v) {
    int32_t t;
    float d;
    v *= 32768.0f;
    if (isnan(v)) return 0;   /* only NaN is UB here; +-Inf clip below */
    if (v > 32767.0f) v = 32767.0f;
    if (v < -32768.0f) v = -32768.0f;
    t = (int32_t)v;           /* toward zero; v - t is exact for |v| < 2^23 */
    d = v - (float)t;
    return (int16_t)(t + (d >= 0.5f) - (d <= -0.5f));
}

/* dst[k] = src[k] / 32768 for k < n: int16 PCM to float, full scale 1.0f. */
static inline void stream_s16_to_f32(float *dst, const int16_t *src, size_t n) {
    size_t k;
    for (k = 0; k < n; ++k) dst[k] = (float)src[k] / 32768.0f;
}

/* 1 when every |x[k]| <= the float whose IEEE bits are limit_bits; NaN and Inf are above any finite limit. */
static inline int stream_plane_within(const float *x, size_t n, uint32_t limit_bits)
{
    float limit;
    memcpy(&limit, &limit_bits, sizeof limit);
    return skn_all_within_f32(x, n, limit);
}

/* stream_plane_within over four planes of n elements. */
static inline int stream_planes_within(const float *a, const float *b, const float *c, const float *d, size_t n,
                                       uint32_t limit_bits)
{
    return stream_plane_within(a, n, limit_bits) && stream_plane_within(b, n, limit_bits) &&
           stream_plane_within(c, n, limit_bits) && stream_plane_within(d, n, limit_bits);
}

/* Size of an STFT or ISTFT that borrows the stream's FFT handle: own_size less the aligned FFT table field of an
 * n_fft FFT; 0 when own_size is not larger than that field. */
static inline size_t stream_borrowed_fft_size(size_t own_size, int n_fft)
{
    const size_t fft_field = ck_align16_size(fft_get_mem_size(n_fft));
    return own_size > fft_field ? own_size - fft_field : 0u;
}

/* Fill a tensor view over `data`; elements = b * c * h * w. */
static inline void stream_set_in(StreamTensorIn *t, const float *data, unsigned int b, unsigned int c, unsigned int h,
                                 unsigned int w)
{
    t->data = data;
    t->elements = (size_t)b * c * h * w;
    t->b = b; t->c = c; t->h = h; t->w = w;
}

static inline void stream_set_out(StreamTensorOut *t, float *data, unsigned int b, unsigned int c, unsigned int h,
                                  unsigned int w)
{
    t->data = data;
    t->elements = (size_t)b * c * h * w;
    t->b = b; t->c = c; t->h = h; t->w = w;
}

/* The pool a stream needs, as get_mem_size reports it and init compares it whole: layout version, hash of the build
 * flags that shape the pool, alignment, bytes. reserved0 and reserved1 are 0. 32 bytes. */
#define STREAM_POOL_DESC_VERSION 1u

typedef struct StreamPoolDesc {
    uint32_t descriptor_version;
    uint32_t layout_version;
    uint32_t reserved0;
    uint32_t build_flags_hash;
    uint32_t alignment;
    uint32_t reserved1;
    uint64_t bytes;
} StreamPoolDesc;

/* 1 when all seven fields are equal; 0 when either is NULL. */
static inline int stream_pool_desc_equal(const StreamPoolDesc *a, const StreamPoolDesc *b)
{
    if (!a || !b) return 0;
    return a->descriptor_version == b->descriptor_version && a->layout_version == b->layout_version &&
           a->reserved0 == b->reserved0 && a->build_flags_hash == b->build_flags_hash &&
           a->alignment == b->alignment && a->reserved1 == b->reserved1 && a->bytes == b->bytes;
}

/* 0 when `pool` of pool_bytes can hold desc; -1 for a NULL pool or desc, pool_bytes < desc->bytes, an alignment of 0
 * or not a power of two, or a pool not aligned to desc->alignment. */
static inline int stream_pool_check(const void *pool, size_t pool_bytes, const StreamPoolDesc *desc)
{
    if (!pool || !desc) return -1;
    if ((uint64_t)pool_bytes < desc->bytes) return -1;
    if (desc->alignment == 0u || (desc->alignment & (desc->alignment - 1u)) != 0u) return -1;
    if (((uintptr_t)pool & (uintptr_t)(desc->alignment - 1u)) != 0u) return -1;
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* STREAM_COMMON_MEM_H */
