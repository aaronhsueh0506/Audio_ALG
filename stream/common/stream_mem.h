/* Library-internal helpers of the stream/ modules: the pre/post status codes, the aligned pool carve, the
 * int16-to-float conversion, the input range check, the borrowed-FFT size, the STFT / ISTFT region sizes, the
 * tensor-view setters and the pool descriptor, shared by the model streams and products. Header-only; StreamMemReq
 * is in stream_run.h. Not a customer header. */

#ifndef STREAM_COMMON_MEM_H
#define STREAM_COMMON_MEM_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "audio_stft.h"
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

/* Reserves count * elem bytes at *cursor rounded up to a multiple of 16 (*out = base + that offset); base NULL only
 * sizes (out stays NULL). 0, or -1 on size overflow (count and elem saturate) with *cursor and *out untouched. */
static inline int stream_carve_n(unsigned char *base, size_t *cursor, size_t count, size_t elem, void **out) {
    if (ck_carve(base, cursor, count, elem, out) != 0) return -1;
    if (out && !base) *out = NULL;
    return 0;
}

/* stream_carve_n of `bytes` single bytes. */
static inline int stream_carve(unsigned char *base, size_t *cursor, size_t bytes, void **out) {
    return stream_carve_n(base, cursor, bytes, 1u, out);
}

/* dst[k] = src[k] / 32768 for k < n: int16 PCM to float, full scale 1.0f. */
static inline void stream_s16_to_f32(float *dst, const int16_t *src, size_t n) {
    size_t k;
    for (k = 0; k < n; ++k) dst[k] = (float)src[k] / 32768.0f;
}

/* Largest accepted |bin| of a spectrum entry that has no model-scale bound, as IEEE bits (FLT_MAX): a NaN, an Inf or
 * anything beyond is refused. */
#define STREAM_FINITE_BIN_LIMIT_BITS 0x7F7FFFFFu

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

/* The STFT and ISTFT region sizes of a framing that borrows the stream's FFT handle, from `unborrowed` (the config with
 * fft NULL). 0, or -1 when either size is 0. */
static inline int stream_framing_sizes(const AcStftConfig *unborrowed, int n_fft, size_t *stft_bytes,
                                       size_t *istft_bytes)
{
    *stft_bytes = stream_borrowed_fft_size(ac_stft_get_mem_size(unborrowed), n_fft);
    *istft_bytes = stream_borrowed_fft_size(ac_istft_get_mem_size(unborrowed), n_fft);
    return (*stft_bytes == 0u || *istft_bytes == 0u) ? -1 : 0;
}

/* 1 when `borrowed` (the config with the stream's FFT handle) sizes an STFT and an ISTFT at exactly the carved bytes. */
static inline int stream_framing_matches(const AcStftConfig *borrowed, size_t stft_bytes, size_t istft_bytes)
{
    return ac_stft_get_mem_size(borrowed) == stft_bytes && ac_istft_get_mem_size(borrowed) == istft_bytes;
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

/* StreamPoolDesc.descriptor_version. */
#define STREAM_POOL_DESC_VERSION 1u

/* The pool a stream needs, as get_mem_size reports it and init compares it whole: layout version, hash of the build
 * flags that shape the pool, alignment, bytes. reserved0 and reserved1 are 0. 32 bytes. */
typedef struct StreamPoolDesc {
    uint32_t descriptor_version;
    uint32_t layout_version;
    uint32_t reserved0;
    uint32_t build_flags_hash;
    uint32_t alignment;
    uint32_t reserved1;
    uint64_t bytes;
} StreamPoolDesc;

/* Sets every field of *d: the current descriptor version, reserved0 and reserved1 0. */
static inline void stream_pool_desc_fill(StreamPoolDesc *d, uint32_t layout_version, uint32_t build_flags_hash,
                                         uint32_t alignment, uint64_t bytes)
{
    memset(d, 0, sizeof *d);
    d->descriptor_version = STREAM_POOL_DESC_VERSION;
    d->layout_version = layout_version;
    d->build_flags_hash = build_flags_hash;
    d->alignment = alignment;
    d->bytes = bytes;
}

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

/* The init gate: 0 when `given` equals `own` and the pool can hold it (stream_pool_check), after zeroing own->bytes of
 * the pool; -1 otherwise, with the pool untouched. */
static inline int stream_pool_accept(const StreamPoolDesc *given, const StreamPoolDesc *own, void *pool,
                                     size_t pool_bytes)
{
    if (!stream_pool_desc_equal(given, own) || stream_pool_check(pool, pool_bytes, own) != 0) return -1;
    memset(pool, 0, (size_t)own->bytes);
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* STREAM_COMMON_MEM_H */
