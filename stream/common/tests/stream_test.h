/* Shared helpers of the stream/ test programs: the CHECK / REQUIRE macros and the PASS / FAIL summary line, aligned
 * allocation, a canary-guarded pool, a fixed LCG, bitwise float comparison, a finite scan. C99, static inline only, no library. */

#ifndef STREAM_TEST_H
#define STREAM_TEST_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Failures and checks of this program. */
static int g_fail, g_checks;

#define CHECK(c, ...) do { ++g_checks; if (!(c)) { fprintf(stderr, "FAIL (line %d): ", __LINE__); \
                                                    fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); ++g_fail; } } while (0)

/* CHECK, then `return 1` from the enclosing function when c is false. */
#define REQUIRE(c, ...) do { const int stream_test_ok_ = (c) ? 1 : 0; CHECK(stream_test_ok_, __VA_ARGS__); \
                             if (!stream_test_ok_) return 1; } while (0)

/* Prints "<name>[<tag>]: PASS (<detail>)" or "<name>[<tag>]: FAIL (<n> failure(s))" (no brackets for a NULL or empty
 * tag, no parentheses on a PASS with a NULL or empty detail) and returns the exit code, 0 or 1. */
static inline int stream_test_summary(const char *name, const char *tag, const char *detail)
{
    printf("%s", name);
    if (tag && tag[0]) printf("[%s]", tag);
    if (g_fail) {
        printf(": FAIL (%d failure(s))\n", g_fail);
        return 1;
    }
    if (detail && detail[0]) printf(": PASS (%s)\n", detail);
    else printf(": PASS\n");
    return 0;
}

/* posix_memalign of `bytes` at `alignment` (a power of two); poison >= 0 fills every byte with it. Exits 2 on failure. */
static inline void *stream_test_alloc(size_t bytes, size_t alignment, int poison)
{
    void *p = NULL;
    if (alignment < sizeof(void *)) alignment = sizeof(void *);
    if (posix_memalign(&p, alignment, bytes ? bytes : 1u) != 0) exit(2);
    if (poison >= 0) memset(p, poison, bytes);
    return p;
}

#define STREAM_TEST_GUARD  4096u
#define STREAM_TEST_CANARY 0xC3

/* A pool of `bytes` with STREAM_TEST_GUARD canary bytes on each side; *raw is what to free. */
static inline unsigned char *stream_test_guarded_pool(size_t bytes, unsigned char **raw)
{
    void *p = NULL;
    if (posix_memalign(&p, 16, bytes + 2u * STREAM_TEST_GUARD) != 0) exit(2);
    memset(p, STREAM_TEST_CANARY, bytes + 2u * STREAM_TEST_GUARD);
    *raw = (unsigned char *)p;
    return *raw + STREAM_TEST_GUARD;
}

/* 1 when both canary zones of a guarded pool of `bytes` are untouched. */
static inline int stream_test_guards_intact(const unsigned char *raw, size_t bytes)
{
    size_t k;
    for (k = 0; k < STREAM_TEST_GUARD; ++k)
        if (raw[k] != STREAM_TEST_CANARY || raw[STREAM_TEST_GUARD + bytes + k] != STREAM_TEST_CANARY) return 0;
    return 1;
}

static inline uint32_t stream_test_lcg_next(uint32_t *s)
{
    *s = *s * 1664525u + 1013904223u;
    return *s;
}

/* The next LCG word as a float in [-1, 1). */
static inline float stream_test_lcg_unit(uint32_t *s)
{
    return (float)(stream_test_lcg_next(s) >> 9) / 4194304.0f - 1.0f;
}

/* 1 when the n floats are bit for bit equal (NaN payloads and the sign of zero count). */
static inline int stream_test_same_floats(const float *a, const float *b, size_t n)
{
    return n == 0u || memcmp(a, b, n * sizeof(float)) == 0;
}

/* 1 when every one of the n floats is finite. */
static inline int stream_test_all_finite(const float *p, size_t n)
{
    size_t k;
    for (k = 0; k < n; ++k)
        if (!isfinite(p[k])) return 0;
    return 1;
}

#endif /* STREAM_TEST_H */
