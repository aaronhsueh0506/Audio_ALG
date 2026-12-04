/* stream_mem.h unit test: StreamMemReq layout, stream_carve, stream_carve_n, stream_plane_within,
 * stream_planes_within, stream_s16_to_f32, stream_borrowed_fft_size, stream_framing_sizes / stream_framing_matches,
 * stream_set_in / stream_set_out, StreamPoolDesc, stream_pool_desc_fill, stream_pool_desc_equal, stream_pool_check,
 * stream_pool_accept, the streams' float -> int16 output rule (sk_clip_scale_to_s16_arr) and the stream_test.h helpers
 * they use. */
#include "stream_mem.h"
#include "utility/simd_kernels.h"
#include "stream_test.h"

/* The PCM output kernel of the three streams on one value, through its vector width: every lane must agree. */
static int16_t clip_s16(float v) {
    const float in[4] = { v, v, v, v };
    int16_t out[4];
    sk_clip_scale_to_s16_arr(out, in, 4);
    return out[0] == out[1] && out[0] == out[2] && out[0] == out[3] ? out[0] : (int16_t)12345;
}

/* stream_plane_within against the bit-pattern reference |x| <= limit over the limits the three streams use, lengths around
 * the vector widths and every special value at every position; a limit one ulp lower must change an answer. */
static int ref_within(const float *x, size_t n, uint32_t lim) {
    size_t k;
    for (k = 0; k < n; ++k) {
        uint32_t b;
        memcpy(&b, &x[k], 4);
        if ((b & 0x7FFFFFFFu) > lim) return 0;
    }
    return 1;
}

static float f_of(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }

static void test_plane_within(void) {
    const uint32_t lims[] = {0x5F000000u, 0x7F7FFFFFu, 0x77800000u};
    const size_t lens[] = {0, 1, 3, 4, 5, 15, 16, 17, 63, 64, 65, 127, 128, 129, 1025};
    long mutated_diff = 0;
    size_t li, ni, pos, s, k;

    for (li = 0; li < sizeof lims / sizeof lims[0]; ++li) {
        const uint32_t L = lims[li];
        const float specials[] = {0.0f, -0.0f, 1.0f, -1.0f, f_of(L), -f_of(L), f_of(L + 1u), -f_of(L + 1u), f_of(L - 1u),
                                  nanf(""), -nanf(""), INFINITY, -INFINITY, f_of(0x00000001u), f_of(0x7FC00001u),
                                  f_of(0xFFFFFFFFu), 3.0e38f, f_of(0x7F800001u)};
        for (ni = 0; ni < sizeof lens / sizeof lens[0]; ++ni) {
            const size_t n = lens[ni];
            float *x = (float *)calloc(n + 1u, sizeof(float));
            if (x == NULL) { CHECK(0, "out of memory"); return; }
            for (k = 0; k < n; ++k) x[k] = 0.25f * (float)(k % 7);
            for (s = 0; s < sizeof specials / sizeof specials[0]; ++s) {
                for (pos = 0; pos < (n ? n : 1u); ++pos) {
                    int got, want;
                    if (n) x[pos] = specials[s];
                    got = stream_plane_within(x, n, L);
                    want = ref_within(x, n, L);
                    CHECK(got == want, "lim=%08x n=%zu pos=%zu special=%zu got=%d want=%d", (unsigned)L, n, pos, s, got, want);
                    mutated_diff += (stream_plane_within(x, n, L - 1u) != want);
                    if (n) x[pos] = 0.25f * (float)(pos % 7);
                }
            }
            free(x);
        }
    }
    CHECK(mutated_diff > 0, "a limit one ulp lower changed no answer: the comparison cannot fail");
}

/* ---- pool descriptor ---- */

typedef char stream_pool_desc_is_32_bytes[(sizeof(StreamPoolDesc) == 32u) ? 1 : -1];

static StreamPoolDesc desc_sample(void) {
    StreamPoolDesc d;
    memset(&d, 0, sizeof d);
    d.descriptor_version = STREAM_POOL_DESC_VERSION; d.layout_version = 7u; d.build_flags_hash = 0xA5A5A5A5u;
    d.alignment = 16u; d.bytes = 4096u;
    return d;
}

static void test_pool_desc(void) {
    StreamPoolDesc a = desc_sample(), b = desc_sample();
    int f;

    CHECK(sizeof(StreamPoolDesc) == 32u, "StreamPoolDesc is %zu bytes", sizeof(StreamPoolDesc));
    CHECK(offsetof(StreamPoolDesc, descriptor_version) == 0u && offsetof(StreamPoolDesc, layout_version) == 4u &&
          offsetof(StreamPoolDesc, reserved0) == 8u && offsetof(StreamPoolDesc, build_flags_hash) == 12u &&
          offsetof(StreamPoolDesc, alignment) == 16u && offsetof(StreamPoolDesc, reserved1) == 20u &&
          offsetof(StreamPoolDesc, bytes) == 24u, "StreamPoolDesc layout");
    CHECK(STREAM_POOL_DESC_VERSION == 1u, "descriptor version");
    CHECK(stream_pool_desc_equal(&a, &b) == 1 && stream_pool_desc_equal(&a, &a) == 1, "equal descriptors");
    CHECK(stream_pool_desc_equal(NULL, &b) == 0 && stream_pool_desc_equal(&a, NULL) == 0 &&
          stream_pool_desc_equal(NULL, NULL) == 0, "NULL descriptor");
    for (f = 0; f < 7; ++f) {   /* each field alone differs: seven refusals, none shadowed by another field */
        StreamPoolDesc c = desc_sample();
        switch (f) {
        case 0: c.descriptor_version += 1u; break;
        case 1: c.layout_version += 1u; break;
        case 2: c.reserved0 = 1u; break;
        case 3: c.build_flags_hash ^= 1u; break;
        case 4: c.alignment = 32u; break;
        case 5: c.reserved1 = 1u; break;
        default: c.bytes += 1u; break;
        }
        CHECK(stream_pool_desc_equal(&a, &c) == 0 && stream_pool_desc_equal(&c, &a) == 0, "field %d differs", f);
    }
    {   /* the high half of bytes is compared too */
        StreamPoolDesc c = desc_sample();
        c.bytes |= (uint64_t)1 << 40;
        CHECK(stream_pool_desc_equal(&a, &c) == 0, "bytes above 32 bits");
    }
}

static void test_pool_check(void) {
    StreamPoolDesc d = desc_sample();
    unsigned char *raw = NULL, *pool = stream_test_guarded_pool(256u, &raw);
    unsigned char *big = (unsigned char *)stream_test_alloc(8192u, 4096u, 0);

    d.bytes = 64u; d.alignment = 16u;
    CHECK(((uintptr_t)pool & 15u) == 0u, "guarded pool is 16-byte aligned");
    CHECK(stream_pool_check(pool, 64u, &d) == 0, "exact size");
    CHECK(stream_pool_check(pool, 256u, &d) == 0, "larger pool");
    CHECK(stream_pool_check(pool, 63u, &d) == -1, "one byte short");
    CHECK(stream_pool_check(pool, 0u, &d) == -1, "empty pool");
    CHECK(stream_pool_check(NULL, 256u, &d) == -1, "NULL pool");
    CHECK(stream_pool_check(pool, 256u, NULL) == -1, "NULL descriptor");
    d.bytes = (uint64_t)1 << 40;
    CHECK(stream_pool_check(pool, 256u, &d) == -1, "descriptor larger than 32 bits");
    d.bytes = 0u;
    CHECK(stream_pool_check(pool, 0u, &d) == 0, "zero bytes");
    d.bytes = 64u;
    d.alignment = 0u;
    CHECK(stream_pool_check(pool, 256u, &d) == -1, "alignment 0");
    d.alignment = 24u;
    CHECK(stream_pool_check(pool, 256u, &d) == -1, "alignment not a power of two");
    d.alignment = 3u;
    CHECK(stream_pool_check(pool, 256u, &d) == -1, "alignment 3");
    d.alignment = 1u;
    CHECK(stream_pool_check(pool + 1, 255u, &d) == 0, "alignment 1 takes any address");
    d.alignment = 16u;
    CHECK(stream_pool_check(pool + 8, 248u, &d) == -1, "pool 8 bytes off a 16-byte alignment");
    CHECK(stream_pool_check(pool + 16, 240u, &d) == 0, "pool 16 bytes on");
    d.alignment = 64u;
    CHECK(stream_pool_check(big, 8192u, &d) == 0, "4096-aligned pool, alignment 64");
    CHECK(stream_pool_check(big + 16, 8176u, &d) == -1, "pool 16 off a 64-byte alignment");
    d.alignment = 4096u;
    CHECK(stream_pool_check(big, 8192u, &d) == 0 && stream_pool_check(big + 64, 8128u, &d) == -1, "alignment 4096");
    d.alignment = 0x80000000u;
    CHECK(stream_pool_check(big, 8192u, &d) == -1 || ((uintptr_t)big & 0x7FFFFFFFu) == 0u, "alignment 2^31");
    CHECK(stream_test_guards_intact(raw, 256u), "stream_pool_check wrote into the pool");
    pool[-1] = 0u;
    CHECK(!stream_test_guards_intact(raw, 256u), "a write below the pool is seen");
    pool[-1] = STREAM_TEST_CANARY; pool[256] = 0u;
    CHECK(!stream_test_guards_intact(raw, 256u), "a write above the pool is seen");
    free(raw);
    free(big);
}

/* ---- conversions, range, views, sizes ---- */

static void test_s16_to_f32(void) {
    static int16_t src[65536 + 4];
    static float got[65536 + 4], want[65536 + 4];
    size_t k;
    int x;

    for (x = -32768; x <= 32767; ++x) src[x + 32768] = (int16_t)x;
    for (k = 0; k < 65536u; ++k) want[k] = (float)src[k] / 32768.0f;   /* the expression the streams use */
    memset(got, 0x5A, sizeof got);
    stream_s16_to_f32(got, src, 65536u);
    CHECK(stream_test_same_floats(got, want, 65536u), "s16 -> f32 differs from (float)x / 32768.0f");
    CHECK(stream_test_all_finite(got, 65536u), "converted values are finite");
    CHECK(got[0] == -1.0f && got[65535] == 32767.0f / 32768.0f && got[32768] == 0.0f, "ends and zero");
    {   /* nothing past n is written; n == 0 writes nothing */
        unsigned char pat[sizeof(float)];
        memset(pat, 0x5A, sizeof pat);
        CHECK(memcmp(&got[65536], pat, sizeof pat) == 0, "wrote past n");
        memset(got, 0x5A, sizeof got);
        stream_s16_to_f32(got, src, 0u);
        CHECK(memcmp(&got[0], pat, sizeof pat) == 0, "n == 0 wrote");
    }
    {   /* the comparison can fail: one float step off in one element is seen */
        float off[8], ref[8];
        for (k = 0; k < 8; ++k) off[k] = ref[k] = (float)src[k] / 32768.0f;
        off[5] = nextafterf(off[5], 1.0f);
        CHECK(!stream_test_same_floats(off, ref, 8u), "same_floats missed a one-ulp difference");
        off[5] = ref[5]; ref[2] = -0.0f; off[2] = 0.0f;
        CHECK(!stream_test_same_floats(off, ref, 8u), "same_floats treats the sign of zero as equal");
    }
}

static void test_planes_within(void) {
    const uint32_t lims[] = {0x5F000000u, 0x7F7FFFFFu, 0x77800000u};
    const size_t lens[] = {0, 1, 3, 16, 17, 64, 65, 1025};
    float *pl[4];
    size_t li, ni, p, s, k;
    const float bad[] = {NAN, -NAN, INFINITY, -INFINITY};

    for (li = 0; li < sizeof lims / sizeof lims[0]; ++li) {
        const uint32_t L = lims[li];
        float over = f_of(L + 1u);
        for (ni = 0; ni < sizeof lens / sizeof lens[0]; ++ni) {
            const size_t n = lens[ni];
            for (p = 0; p < 4; ++p) pl[p] = (float *)stream_test_alloc((n + 1u) * sizeof(float), 16u, 0);
            for (p = 0; p < 4; ++p)
                for (k = 0; k < n; ++k) pl[p][k] = 0.25f * (float)((k + p) % 7);
            CHECK(stream_planes_within(pl[0], pl[1], pl[2], pl[3], n, L) == 1, "clean planes, lim=%08x n=%zu", (unsigned)L, n);
            for (p = 0; p < 4 && n; ++p) {
                for (s = 0; s < sizeof bad / sizeof bad[0]; ++s) {   /* a NaN or Inf in plane p, first / last element */
                    pl[p][0] = bad[s];
                    CHECK(stream_planes_within(pl[0], pl[1], pl[2], pl[3], n, L) == 0, "special %zu in plane %zu[0]", s, p);
                    pl[p][0] = 0.0f; pl[p][n - 1u] = bad[s];
                    CHECK(stream_planes_within(pl[0], pl[1], pl[2], pl[3], n, L) == 0, "special %zu in plane %zu[n-1]", s, p);
                    pl[p][n - 1u] = 0.0f;
                }
                pl[p][n - 1u] = over;
                CHECK(stream_planes_within(pl[0], pl[1], pl[2], pl[3], n, L) == 0, "over the limit in plane %zu", p);
                pl[p][n - 1u] = -f_of(L);
                CHECK(stream_planes_within(pl[0], pl[1], pl[2], pl[3], n, L) == 1, "-limit is within, plane %zu", p);
                pl[p][n - 1u] = 0.0f;
            }
            for (p = 0; p < 4; ++p) free(pl[p]);
        }
    }
    {   /* a non-finite value outside the first n elements is not read */
        float a[4] = {0, 0, 0, 0}, b[4] = {0, 0, 0, 0}, c[4] = {0, 0, 0, NAN}, d[4] = {0, 0, 0, 0};
        CHECK(stream_planes_within(a, b, c, d, 3u, 0x7F7FFFFFu) == 1, "elements past n are not read");
        CHECK(stream_planes_within(a, b, c, d, 4u, 0x7F7FFFFFu) == 0, "the last element of n is read");
    }
}

static void test_set_in_out(void) {
    StreamTensorIn ti;
    StreamTensorOut to;
    float in[4] = {0}, out[4] = {0};

    memset(&ti, 0xFF, sizeof ti);
    stream_set_in(&ti, in, 2u, 3u, 4u, 5u);
    CHECK(ti.data == in && ti.elements == 120u && ti.b == 2u && ti.c == 3u && ti.h == 4u && ti.w == 5u, "stream_set_in");
    memset(&to, 0xFF, sizeof to);
    stream_set_out(&to, out, 1u, 2u, 3u, 7u);
    CHECK(to.data == out && to.elements == 42u && to.b == 1u && to.c == 2u && to.h == 3u && to.w == 7u, "stream_set_out");
    stream_set_in(&ti, NULL, 0u, 3u, 4u, 5u);
    CHECK(ti.data == NULL && ti.elements == 0u && ti.b == 0u, "stream_set_in with a zero axis and NULL data");
    if (sizeof(size_t) >= 8u) {   /* the product is formed in size_t */
        stream_set_out(&to, out, 1u, 65536u, 65536u, 2u);
        CHECK(to.elements == (size_t)1 << 33, "elements past 32 bits (got %zu)", to.elements);
    }
    {   /* the two views agree member for member */
        stream_set_in(&ti, in, 1u, 2u, 3u, 4u);
        stream_set_out(&to, out, 1u, 2u, 3u, 4u);
        CHECK(ti.elements == to.elements && ti.w == to.w && ti.h == to.h && ti.c == to.c && ti.b == to.b, "in and out views");
    }
}

/* The reference: the borrowed_fft_size of dfn2_stream.c. */
static size_t ref_borrowed(size_t own_fft_size, int n_fft) {
    size_t fft_field = ck_align16_size(fft_get_mem_size(n_fft));
    return own_fft_size > fft_field ? own_fft_size - fft_field : 0u;
}

static void test_borrowed_fft_size(void) {
    const int ffts[] = {16, 256, 512, 1024, 2048, 8192, 0, 100, 16384, -1};
    size_t i, j;

    for (i = 0; i < sizeof ffts / sizeof ffts[0]; ++i) {
        const int n = ffts[i];
        const size_t field = ck_align16_size(fft_get_mem_size(n));
        const size_t owns[] = {0u, 1u, field ? field - 1u : 0u, field, field + 1u, field + 16u, field + 4096u,
                               (size_t)1 << 30, (size_t)-1};
        const int valid = n >= 16 && n <= 8192 && (n & (n - 1)) == 0;
        CHECK(valid ? field > 0u : field == 0u, "n_fft %d: field %zu", n, field);
        for (j = 0; j < sizeof owns / sizeof owns[0]; ++j)
            CHECK(stream_borrowed_fft_size(owns[j], n) == ref_borrowed(owns[j], n), "n_fft %d own %zu: got %zu, want %zu", n,
                  owns[j], stream_borrowed_fft_size(owns[j], n), ref_borrowed(owns[j], n));
        if (valid) {
            CHECK(stream_borrowed_fft_size(field, n) == 0u && stream_borrowed_fft_size(field + 1u, n) == 1u &&
                  stream_borrowed_fft_size(field + 4096u, n) == 4096u && stream_borrowed_fft_size(0u, n) == 0u,
                  "n_fft %d: boundary values", n);
        }
    }
}

/* stream_pool_desc_fill sets all seven fields whatever the destination held; stream_pool_accept zeroes exactly own->bytes
 * of an accepted pool and touches nothing on a refusal. */
static void test_pool_fill_accept(void) {
    StreamPoolDesc d, own;
    unsigned char *raw = NULL, *pool = stream_test_guarded_pool(256u, &raw);
    size_t k;

    memset(&d, 0xFF, sizeof d);
    stream_pool_desc_fill(&d, 7u, 0xA5A5A5A5u, 16u, 4096u);
    own = desc_sample();
    CHECK(stream_pool_desc_equal(&d, &own) == 1 && d.reserved0 == 0u && d.reserved1 == 0u &&
          d.descriptor_version == STREAM_POOL_DESC_VERSION, "fill: every field set, reserved words 0");
    stream_pool_desc_fill(&d, 1u, 2u, 3u, (uint64_t)1 << 40);
    CHECK(d.layout_version == 1u && d.build_flags_hash == 2u && d.alignment == 3u && d.bytes == ((uint64_t)1 << 40),
          "fill: the arguments land in their own fields");

    stream_pool_desc_fill(&own, 7u, 0xA5A5A5A5u, 16u, 100u);
    d = own;
    CHECK(stream_pool_accept(&d, &own, pool, 256u) == 0, "accept: equal descriptor, pool large enough");
    for (k = 0; k < 256u; ++k)
        if (pool[k] != (k < 100u ? 0u : (unsigned)STREAM_TEST_CANARY)) { CHECK(0, "accept: byte %zu is %u", k, pool[k]); break; }
    CHECK(stream_test_guards_intact(raw, 256u), "accept wrote outside the pool");

    memset(pool, STREAM_TEST_CANARY, 256u);
    d.build_flags_hash ^= 1u;
    CHECK(stream_pool_accept(&d, &own, pool, 256u) == -1 && stream_pool_accept(NULL, &own, pool, 256u) == -1 &&
          stream_pool_accept(&own, NULL, pool, 256u) == -1, "accept: a differing or NULL descriptor is refused");
    CHECK(stream_pool_accept(&own, &own, pool, 99u) == -1 && stream_pool_accept(&own, &own, NULL, 256u) == -1 &&
          stream_pool_accept(&own, &own, pool + 8, 248u) == -1, "accept: a short, NULL or misaligned pool is refused");
    for (k = 0; k < 256u; ++k)
        if (pool[k] != STREAM_TEST_CANARY) { CHECK(0, "a refusal wrote byte %zu", k); break; }
    free(raw);
}

/* stream_framing_sizes gives the borrowed sizes of an unborrowed config and refuses a size of 0; stream_framing_matches
 * is true for the config that borrows a handle only at exactly those sizes. */
static void test_framing(void) {
    const int ffts[] = {256, 512, 1024};
    size_t i, a, b;
    AcStftConfig cfg;

    for (i = 0; i < sizeof ffts / sizeof ffts[0]; ++i) {
        const int n = ffts[i];
        ac_stft_config_default(&cfg, n);
        cfg.ola = AC_OLA_ACCUMULATE;
        CHECK(stream_framing_sizes(&cfg, n, &a, &b) == 0 &&
              a == stream_borrowed_fft_size(ac_stft_get_mem_size(&cfg), n) &&
              b == stream_borrowed_fft_size(ac_istft_get_mem_size(&cfg), n) && a > 0u && b > 0u, "n_fft %d: sizes", n);
        {
            void *fft_mem = stream_test_alloc(fft_get_mem_size(n), 16u, 0);
            FftHandle *fft = fft_init(fft_mem, fft_get_mem_size(n), n);
            AcStftConfig bor = cfg;
            bor.fft = fft;
            CHECK(fft != NULL && stream_framing_matches(&bor, a, b) == 1, "n_fft %d: the borrowing config matches", n);
            CHECK(stream_framing_matches(&bor, a + 1u, b) == 0 && stream_framing_matches(&bor, a, b - 1u) == 0,
                  "n_fft %d: either size off by one is a mismatch", n);
            free(fft_mem);
        }
    }
    ac_stft_config_default(&cfg, 1000);   /* not a supported FFT length: both own sizes are 0 */
    a = b = 1u;
    CHECK(stream_framing_sizes(&cfg, 1000, &a, &b) == -1 && (a == 0u || b == 0u), "an unsupported n_fft is refused");
}

static void test_helpers(void) {
    uint32_t s = 0u, t = 12345u;
    uint32_t want;
    unsigned char *p;
    const size_t aligns[] = {1u, 16u, 64u, 4096u};
    size_t a, k;

    CHECK(STREAM_ERR_CONTRACT == -1 && STREAM_ERR_RANGE == -2, "status values %d / %d", (int)STREAM_ERR_CONTRACT,
          (int)STREAM_ERR_RANGE);
    CHECK(stream_test_lcg_next(&s) == 1013904223u && s == 1013904223u, "lcg first value");
    want = (uint32_t)((uint64_t)t * 1664525u + 1013904223u);
    CHECK(stream_test_lcg_next(&t) == want, "lcg is x * 1664525 + 1013904223 mod 2^32");
    {   /* the unit float is the top 23 bits of the next word, scaled to [-1, 1) */
        uint32_t u = 7u, v = 7u;
        int bad = 0;
        for (k = 0; k < 1000u; ++k) {
            const float f = stream_test_lcg_unit(&u);
            bad |= !(f >= -1.0f && f < 1.0f && f == (float)(stream_test_lcg_next(&v) >> 9) / 4194304.0f - 1.0f && u == v);
        }
        CHECK(!bad, "lcg unit float");
    }
    for (a = 0; a < sizeof aligns / sizeof aligns[0]; ++a) {
        p = (unsigned char *)stream_test_alloc(1000u, aligns[a], 0xA5);
        CHECK(((uintptr_t)p % (aligns[a] < sizeof(void *) ? sizeof(void *) : aligns[a])) == 0u, "alignment %zu", aligns[a]);
        for (k = 0; k < 1000u; ++k)
            if (p[k] != 0xA5) { CHECK(0, "poison missing at %zu", k); break; }
        free(p);
    }
    p = (unsigned char *)stream_test_alloc(0u, 16u, -1);
    CHECK(p != NULL, "a zero-byte allocation");
    free(p);
    {
        float v[3] = {1.0f, NAN, 2.0f};
        CHECK(!stream_test_all_finite(v, 3u) && stream_test_all_finite(v, 1u) && stream_test_all_finite(v, 0u), "all_finite");
        v[1] = -INFINITY;
        CHECK(!stream_test_all_finite(v, 3u), "all_finite sees -Inf");
        CHECK(stream_test_same_floats(v, v, 0u), "same_floats of nothing");
    }
}

int main(void) {
    StreamMemReq r;
    size_t cur = 0;
    void *p = NULL, *q = NULL;
    unsigned char base[256];

    r.bytes = (uint64_t)1 << 40; r.alignment = 16u;
    CHECK(r.bytes == ((uint64_t)1 << 40) && r.alignment == 16u, "StreamMemReq fields");
    CHECK(offsetof(StreamMemReq, bytes) == 0u && offsetof(StreamMemReq, alignment) == sizeof(uint64_t) &&
          sizeof(StreamMemReq) <= 2u * sizeof(uint64_t), "StreamMemReq layout");

    CHECK(stream_carve(NULL, &cur, 10, &p) == 0 && p == NULL && cur == 10, "size-only carve");
    CHECK(stream_carve(base, &cur, 8, &q) == 0 && q == (void *)(base + 16) && cur == 24, "aligned carve");
    cur = 24;
    CHECK(stream_carve(NULL, &cur, (size_t)-1, &p) == -1 && cur == 24, "overflow leaves cursor");
    cur = 5;
    CHECK(stream_carve_n(NULL, &cur, 3u, sizeof(float), &p) == 0 && p == NULL && cur == 28u, "counted size-only carve");
    CHECK(stream_carve_n(base, &cur, 2u, sizeof(float), &q) == 0 && q == (void *)(base + 32) && cur == 40u,
          "counted aligned carve");
    cur = 7;
    q = base;
    CHECK(stream_carve_n(NULL, &cur, (size_t)-1, sizeof(float), &q) == -1 && stream_carve_n(NULL, &cur, 2u, (size_t)-1, &q) == -1 &&
          stream_carve_n(NULL, &cur, 1u, 0u, NULL) == 0 && cur == 16u && q == base, "a saturating count or element size is refused");

    CHECK(clip_s16(0.5f) == 16384 && clip_s16(2.0f) == 32767 &&
          clip_s16(-2.0f) == -32768 && clip_s16(NAN) == 0 &&
          clip_s16(INFINITY) == 32767 && clip_s16(-INFINITY) == -32768, "saturate");
    {   /* round half away from zero, in LSB: not truncation (0.6), not ties to even (2.5), not floor(v + 0.5) (-0.5) */
        static const float lsb[][2] = {
            { 0.4f, 0 }, { 0.5f, 1 }, { 0.6f, 1 }, { 1.5f, 2 }, { 2.5f, 3 }, { -0.4f, 0 }, { -0.5f, -1 }, { -0.6f, -1 },
            { -1.5f, -2 }, { -2.5f, -3 }, { 32766.4f, 32766 }, { 32766.5f, 32767 }, { 32767.4f, 32767 }, { 32767.6f, 32767 },
            { -32767.4f, -32767 }, { -32767.5f, -32768 }, { -32768.6f, -32768 },
        };
        size_t i;
        int x, bad = 0;
        for (i = 0; i < sizeof lsb / sizeof lsb[0]; ++i)
            CHECK(clip_s16(lsb[i][0] / 32768.0f) == (int16_t)lsb[i][1], "saturate(%g LSB) = %d, want %d",
                  (double)lsb[i][0], clip_s16(lsb[i][0] / 32768.0f), (int)lsb[i][1]);
        /* int16 -> float -> int16 is exact, also one float step either side of the exact value */
        for (x = -32768; x <= 32767; ++x) {
            const float f = (float)x / 32768.0f;
            bad += clip_s16(f) != x || clip_s16(nextafterf(f, 0.0f)) != x ||
                   clip_s16(nextafterf(f, x < 0 ? -1.0f : 1.0f)) != x;
        }
        CHECK(bad == 0, "int16 round trip: %d of 65536 values not restored", bad);
        /* every tie k +- 0.5 LSB and one float step either side, against an exact double reference; the float just below
         * 0.5 LSB is 0, not 1 */
        bad = 0;
        for (x = -32768; x <= 32767; ++x) {
            int side;
            for (side = -1; side <= 1; side += 2) {
                const float f = ((float)x + 0.5f * (float)side) / 32768.0f;
                const float c[3] = { f, nextafterf(f, -INFINITY), nextafterf(f, INFINITY) };
                int j;
                for (j = 0; j < 3; ++j) {
                    double s = (double)c[j] * 32768.0, r;
                    if (s > 32767.0) s = 32767.0;
                    if (s < -32768.0) s = -32768.0;
                    r = floor(fabs(s) + 0.5);
                    bad += clip_s16(c[j]) != (int)(s < 0.0 ? -r : r);
                }
            }
        }
        CHECK(bad == 0, "round half away from zero: %d tie rows differ from the exact result", bad);
        CHECK(clip_s16(nextafterf(0.5f / 32768.0f, 0.0f)) == 0 && clip_s16(0.5f / 32768.0f) == 1 &&
              clip_s16(nextafterf(-0.5f / 32768.0f, 0.0f)) == 0 && clip_s16(-0.5f / 32768.0f) == -1,
              "the float just below 0.5 LSB is 0, the tie is +-1");
    }

    test_plane_within();
    test_planes_within();
    test_s16_to_f32();
    test_set_in_out();
    test_borrowed_fft_size();
    test_framing();
    test_pool_desc();
    test_pool_check();
    test_pool_fill_accept();
    test_helpers();
    {
        char detail[32];
        snprintf(detail, sizeof detail, "%d checks", g_checks);
        return stream_test_summary("test_stream_mem", NULL, detail);
    }
}
