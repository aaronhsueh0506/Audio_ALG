/* stream_mem.h unit test: StreamMemReq layout, stream_carve, stream_fnv1a_u32, stream_saturate_s16,
 * stream_plane_within. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "stream_mem.h"

static int g_fail, g_checks;
#define CHECK(c, ...) do { ++g_checks; if (!(c)) { ++g_fail; printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

/* stream_plane_within against the bit-pattern reference |x| <= limit over the limits the three streams use,
 * lengths around the vector widths and every special value at every position; a limit one ulp lower must change
 * an answer, so the comparison is able to fail. */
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
            for (s = 0; s < sizeof specials / sizeof specials[0]; ++s) {
                for (pos = 0; pos < (n ? n : 1u); ++pos) {
                    int got, want;
                    for (k = 0; k < n; ++k) x[k] = 0.25f * (float)(k % 7);
                    if (n) x[pos] = specials[s];
                    got = stream_plane_within(x, n, L);
                    want = ref_within(x, n, L);
                    CHECK(got == want, "lim=%08x n=%zu pos=%zu special=%zu got=%d want=%d", (unsigned)L, n, pos, s, got, want);
                    mutated_diff += (stream_plane_within(x, n, L - 1u) != want);
                }
            }
            free(x);
        }
    }
    CHECK(mutated_diff > 0, "a limit one ulp lower changed no answer: the comparison cannot fail");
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

    CHECK(stream_fnv1a_u32(AC_FNV1A_SEED, 0u) == 0x4b95f515u, "fnv1a of 0 (got %08x)", stream_fnv1a_u32(AC_FNV1A_SEED, 0u));
    CHECK(stream_saturate_s16(0.5f) == 16384 && stream_saturate_s16(2.0f) == 32767 &&
          stream_saturate_s16(-2.0f) == -32768 && stream_saturate_s16(NAN) == 0 &&
          stream_saturate_s16(INFINITY) == 32767 && stream_saturate_s16(-INFINITY) == -32768, "saturate");
    {   /* round half away from zero, in LSB: not truncation (0.6), not ties to even (2.5), not floor(v + 0.5) (-0.5) */
        static const float lsb[][2] = {
            { 0.4f, 0 }, { 0.5f, 1 }, { 0.6f, 1 }, { 1.5f, 2 }, { 2.5f, 3 }, { -0.4f, 0 }, { -0.5f, -1 }, { -0.6f, -1 },
            { -1.5f, -2 }, { -2.5f, -3 }, { 32766.4f, 32766 }, { 32766.5f, 32767 }, { 32767.4f, 32767 }, { 32767.6f, 32767 },
            { -32767.4f, -32767 }, { -32767.5f, -32768 }, { -32768.6f, -32768 },
        };
        size_t i;
        int x, bad = 0;
        for (i = 0; i < sizeof lsb / sizeof lsb[0]; ++i)
            CHECK(stream_saturate_s16(lsb[i][0] / 32768.0f) == (int16_t)lsb[i][1], "saturate(%g LSB) = %d, want %d",
                  (double)lsb[i][0], stream_saturate_s16(lsb[i][0] / 32768.0f), (int)lsb[i][1]);
        /* int16 -> float -> int16 is exact, also one float step either side of the exact value */
        for (x = -32768; x <= 32767; ++x) {
            const float f = (float)x / 32768.0f;
            bad += stream_saturate_s16(f) != x || stream_saturate_s16(nextafterf(f, 0.0f)) != x ||
                   stream_saturate_s16(nextafterf(f, x < 0 ? -1.0f : 1.0f)) != x;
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
                    bad += stream_saturate_s16(c[j]) != (int)(s < 0.0 ? -r : r);
                }
            }
        }
        CHECK(bad == 0, "round half away from zero: %d tie rows differ from the exact result", bad);
        CHECK(stream_saturate_s16(nextafterf(0.5f / 32768.0f, 0.0f)) == 0 && stream_saturate_s16(0.5f / 32768.0f) == 1 &&
              stream_saturate_s16(nextafterf(-0.5f / 32768.0f, 0.0f)) == 0 && stream_saturate_s16(-0.5f / 32768.0f) == -1,
              "the float just below 0.5 LSB is 0, the tie is +-1");
    }

    test_plane_within();
    if (g_fail) { printf("test_stream_mem: %d of %d check(s) FAILED\n", g_fail, g_checks); return 1; }
    printf("test_stream_mem: PASS (%d checks)\n", g_checks);
    return 0;
}
